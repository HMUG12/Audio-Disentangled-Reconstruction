"""音色档案导入导出 (M10 批次47): .adrvoice zip 容器, 跨机迁移声音档案。

容器结构:
    manifest.json   格式/版本/档案名/权重清单/sha256 完整性
    ref.wav         参考音频 (3~10s, 与档案库一致)
    meta.json       可移植副本 (权重字段置 null — 真实路径由导入方按本机布局重写)
    weights/        原始权重文件 (保留原文件名)

权重路径解析口径 (与引擎/既有档案一致):
- t2s/vits: 绝对路径 / 仓库根相对 / GSV 根相对 (doctor 用 Path(w).exists() 口径)
- rvc_weights: weight_root (third_party/rvc/assets/weights) 下的纯文件名
- rvc_index: 任意可解析路径 (既有档案为绝对路径)

导入落位 (重写为本机绝对路径, 与既有档案写法一致):
- t2s  → third_party/gpt_sovits/GPT_weights_v2/
- vits → third_party/gpt_sovits/SoVITS_weights_v2/
- rvc  → third_party/rvc/assets/weights/ (meta 存纯文件名, 同既有惯例)
- rvc_index → third_party/rvc/logs/<档案名>/
落盘后 t2s/vits 过 validate_weights_file (批次43 两段式放行资产)。
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Callable, Optional

from adr.core.naming import is_safe_name
from adr.models import voice_library

REPO_ROOT = voice_library.REPO_ROOT
GSV_DIR = REPO_ROOT / "third_party" / "gpt_sovits"
RVC_DIR = REPO_ROOT / "third_party" / "rvc"

FORMAT = "adr-voice-profile"
VERSION = 1
_MANIFEST = "manifest.json"
_META = "meta.json"
_REF = "ref.wav"
_WPREFIX = "weights/"
_CHUNK = 1 << 20

# 批次66: zip-bomb 防护 — 按 ZipInfo.file_size (解压后声明大小) 在解压前拦截。
# zipfile 读成员时不会吐出超过 file_size 的字节 (超出即 CRC/长度报错), 声明值可作上界。
# 正常包: 权重合计 < 1GB, manifest/meta 仅 KB 级; 默认值远高于正常用量。
_MAX_TOTAL_BYTES = int(os.getenv("ADR_IMPORT_MAX_TOTAL_MB", "4096")) << 20
# manifest/meta 会整块读进内存, 单独限小
_MAX_INMEM_BYTES = int(os.getenv("ADR_IMPORT_MAX_INMEM_MB", "16")) << 20

_IMPORT_LOCK = threading.Lock()   # 批次66: 进程内串行导入 (见 import_voice)

Progress = Optional[Callable[[str], None]]

# kind → meta 字段名
_FIELDS = {"t2s": "t2s_weights", "vits": "vits_weights",
           "rvc": "rvc_weights", "rvc_index": "rvc_index"}

# ---- 分发式模型 (.adrmodel): 锁定 + 加密 + 署名 --------------------------------
# 可训练源模型仍走 .adrvoice v1 (格式不变, 老包照常导入); 分发式模型是新格式:
#   manifest.format = "adr-model-dist"  (文件后缀 .adrmodel, 导入按包内 format 识别,
#   改后缀不影响识别)
#   - 权重逐文件 AES-256-CTR 加密 + HMAC-SHA256 完整性; 清单 Ed25519 签名防改;
#   - 导入后档案写 locked/model_kind/author/license_notice → 禁止续训/换权/再导出,
#     允许正常合成与删除。
# 说明: 离线软件的密钥必须随程序分发, 这里做到的是"提高门槛"级防护
# (加密权重 + 签名验真 + 篡改即拒), 不是密码学意义上的绝对不可破解。
DIST_FORMAT = "adr-model-dist"
DIST_VERSION = 1
DIST_EXT = ".adrmodel"
DIST_NOTICE = ("本模型为署名分发作品, 仅限本人合成使用; "
               "未经作者授权禁止二次分发、转售、再训练或二次导出。")
# 分发式导入后写进 meta 的锁定标记 (换权/续训/导出一律看 locked)
LOCKED_FLAGS = ("locked", "model_kind", "license_notice", "distribution_id")

# Ed25519 签名密钥对 (清单完整性 / 署名防篡改; 公钥用于导入验签)
_SIGN_PRIV_HEX = "c919e65fab22ec7d04abf69862907af84409b25e229a664dce4541dc85f9cafa"
_SIGN_PUB_HEX = "b1d8a937e4bf7e7c5fb7d6a05807245a8a1a10140477ed77b855129dbdc214e1"

# 权重加密主密钥材料 (分割存放, 仅提高静态提取门槛)
_ENC_SECRET_PARTS = ("adr-model-dist", "v1", "7f3a9c2e5b1d4086", "c4e8a1f60b2d7e93")
_ENC_NONCE_LEN = 16
_ENC_SALT_LEN = 16


def _enc_keys(salt: bytes) -> tuple[bytes, bytes]:
    """由内置密钥材料 + 每包随机 salt 派生 (AES 加密键, HMAC 校验键)。"""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    secret = "|".join(_ENC_SECRET_PARTS).encode("utf-8")
    enc = HKDF(algorithm=hashes.SHA256(), length=32, salt=salt,
               info=b"adr-model-dist-v1-enc").derive(secret)
    mac = HKDF(algorithm=hashes.SHA256(), length=32, salt=salt,
               info=b"adr-model-dist-v1-mac").derive(secret)
    return enc, mac


def _sign_payload(manifest: dict) -> bytes:
    """署名签名覆盖的规范字节串 (author/notice/权重清单/哈希/随机数)。"""
    weights = manifest.get("weights") or {}
    integrity = manifest.get("integrity") or {}
    nonce = manifest.get("weight_nonce") or {}
    wmac = manifest.get("weight_mac") or {}
    lines = [
        "adr-model-dist-v1",
        str(manifest.get("name") or ""),
        str(manifest.get("author") or ""),
        str(manifest.get("notice") or ""),
        str(manifest.get("distribution_id") or ""),
        str(manifest.get("created_at") or ""),
        str(manifest.get("exported_at") or ""),
        str(manifest.get("salt") or ""),
    ]
    for kind in sorted(weights):
        rel = str(weights[kind])
        lines.append("|".join([
            kind, rel, str(integrity.get(rel, "")),
            str(nonce.get(kind, "")), str(wmac.get(kind, "")),
        ]))
    return "\n".join(lines).encode("utf-8")


def _sign_manifest(manifest: dict) -> str:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(_SIGN_PRIV_HEX))
    return key.sign(_sign_payload(manifest)).hex()


def _verify_manifest(manifest: dict) -> bool:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    try:
        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(_SIGN_PUB_HEX))
        pub.verify(bytes.fromhex(str(manifest.get("signature") or "")),
                   _sign_payload(manifest))
        return True
    except Exception:  # noqa: BLE001 - 任何验签异常都按失败处理
        return False


def _encrypt_file_to_zip(src: Path, zf: zipfile.ZipFile, rel: str,
                         enc_key: bytes, mac_key: bytes,
                         nonce: bytes) -> tuple[str, str]:
    """把 src 明文流式加密写入 zf 的 rel (密文成员)。

    返回 (密文 sha256, 密文 HMAC-SHA256)。边读边算, 不整块进内存。
    """
    import hmac as _hmac

    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

    enc = Cipher(algorithms.AES(enc_key), modes.CTR(nonce)).encryptor()
    mac = _hmac.new(mac_key, nonce, hashlib.sha256)
    hsha = hashlib.sha256()
    with open(src, "rb") as fin, zf.open(rel, "w") as out:
        while True:
            chunk = fin.read(_CHUNK)
            if not chunk:
                break
            ct = enc.update(chunk)
            mac.update(ct)
            hsha.update(ct)
            out.write(ct)
        tail = enc.finalize()
        if tail:
            mac.update(tail)
            hsha.update(tail)
            out.write(tail)
    return hsha.hexdigest(), mac.hexdigest()


def _decrypt_member(zf: zipfile.ZipFile, rel: str, dst: Path, enc_key: bytes,
                    mac_key: bytes, nonce: bytes, want_mac: str) -> None:
    """先校验密文 HMAC 再 AES-CTR 解密成员到 dst; 篡改/损坏抛 ValueError。"""
    import hmac as _hmac

    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

    mac = _hmac.new(mac_key, nonce, hashlib.sha256)
    with zf.open(rel) as fin:
        for chunk in iter(lambda: fin.read(_CHUNK), b""):
            mac.update(chunk)
    if not _hmac.compare_digest(mac.hexdigest(), str(want_mac or "")):
        raise ValueError("分发式模型完整性校验失败 (权重被篡改或损坏)")
    dec = Cipher(algorithms.AES(enc_key), modes.CTR(nonce)).decryptor()
    with zf.open(rel) as fin, open(dst, "wb") as out:
        for chunk in iter(lambda: fin.read(_CHUNK), b""):
            out.write(dec.update(chunk))
        out.write(dec.finalize())


def _log(p: Progress, msg: str) -> None:
    if p:
        p(msg)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_member(zf: zipfile.ZipFile, rel: str) -> str:
    h = hashlib.sha256()
    with zf.open(rel) as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_member(zf: zipfile.ZipFile, rel: str, dst: Path) -> None:
    with zf.open(rel) as f, open(dst, "wb") as out:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            out.write(chunk)


# ---------------------------------------------------------------- 解析

def _resolve_t2s_vits(w: str) -> Path:
    cands = [Path(w), REPO_ROOT / w, GSV_DIR / w]
    for c in cands:
        if c.exists():
            return c
    raise ValueError(f"权重文件不存在: {w} (可运行 adr doctor 检查档案完整性)")


def _resolve_rvc(w: str) -> Path:
    cands = [RVC_DIR / "assets" / "weights" / w, Path(w), REPO_ROOT / w]
    for c in cands:
        if c.exists():
            return c
    raise ValueError(f"RVC 权重不存在: {w} (weight_root 下未找到)")


def _resolve_index(w: str) -> Path:
    cands = [Path(w), REPO_ROOT / w, RVC_DIR / w]
    for c in cands:
        if c.exists():
            return c
    raise ValueError(f"RVC 索引不存在: {w}")


_RESOLVERS = {"t2s": _resolve_t2s_vits, "vits": _resolve_t2s_vits,
              "rvc": _resolve_rvc, "rvc_index": _resolve_index}


def _profiles_using(path: Path, exclude: str) -> list[str]:
    """返回 meta 权重字段指向 path 的其它档案名 (批次88 / SEC-05)。

    换权会影响所有引用同一权重文件的档案, 覆盖前按本机解析口径逐个比对。
    """
    target = path.resolve()
    users: list[str] = []
    for n in voice_library.list_voices():
        if n == exclude:
            continue
        try:
            meta = voice_library.load_voice(n)
        except (OSError, ValueError):
            continue
        for kind, field in _FIELDS.items():
            w = meta.get(field)
            if not w:
                continue
            try:
                if _RESOLVERS[kind](str(w)).resolve() == target:
                    users.append(n)
                    break
            except (ValueError, OSError):
                continue
    return users


def _dst_dir(kind: str, profile_name: str) -> Path:
    if kind == "t2s":
        return GSV_DIR / "GPT_weights_v2"
    if kind == "vits":
        return GSV_DIR / "SoVITS_weights_v2"
    if kind == "rvc":
        return RVC_DIR / "assets" / "weights"
    return RVC_DIR / "logs" / profile_name


# ---------------------------------------------------------------- 导出

def export_voice(name: str, out_path: Optional[str] = None,
                 progress: Progress = None, kind: str = "source",
                 author: str = "") -> Path:
    """导出档案为包, 返回包路径。权重文件缺失直接报错。

    kind="source"       → .adrvoice (可训练源模型, v1 格式不变; 换机恢复/续训)
    kind="distribution" → .adrmodel (分发式模型: 权重加密 + 署名签名 + 不可训练)
    分发式 (locked) 档案禁止再导出 (任何类型)。
    """
    if kind not in ("source", "distribution"):
        raise ValueError(f"未知导出类型: {kind!r} (支持 source / distribution)")
    if not is_safe_name(name):
        raise ValueError(f"音色档案名非法: {name!r}")
    if name not in voice_library.list_voices():
        raise ValueError(f"档案不存在: {name} (现有: {voice_library.list_voices()})")
    meta = voice_library.load_voice(name)
    if meta.get("locked"):
        raise ValueError("分发式模型已锁定: 禁止再导出 (仅可合成与删除)")
    vdir = voice_library.VOICES_DIR / name

    srcs: dict[str, Path] = {}
    for k, field in _FIELDS.items():
        w = meta.get(field)
        if w:
            srcs[k] = _RESOLVERS[k](str(w))
            _log(progress, f"权重 {k}: {srcs[k].name}")
    author = (author or meta.get("author") or "").strip()[:64]

    if kind == "distribution":
        return _export_distribution(name, meta, vdir, srcs, out_path,
                                    progress, author)

    out = Path(out_path) if out_path else Path(f"{name}.adrvoice")
    out.parent.mkdir(parents=True, exist_ok=True)

    zip_names: dict[str, str] = {}
    integrity: dict[str, str] = {_REF: _sha256_file(vdir / _REF)}
    used: set[str] = set()
    for k, src in srcs.items():
        rel = _WPREFIX + src.name
        if rel in used:   # 两种权重同名的极端情况: 加 kind 前缀消歧
            rel = _WPREFIX + f"{k}_{src.name}"
        used.add(rel)
        zip_names[k] = rel
        integrity[rel] = _sha256_file(src)

    portable = {k2: v for k2, v in meta.items() if k2 != "ref_audio"}
    for field in _FIELDS.values():
        portable[field] = None
    for flag in LOCKED_FLAGS:
        portable.pop(flag, None)
    if author:
        portable["author"] = author
    manifest = {
        "format": FORMAT, "version": VERSION,
        "name": meta.get("name") or name,
        "model_kind": "source",
        "author": author,
        "created_at": meta.get("created_at"),
        "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "exported_by": f"adr voice_package v{VERSION}",
        "weights": zip_names or None,
        "integrity": integrity,
    }

    _log(progress, f"写入 {out.name} (权重 {len(srcs)} 个)...")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED,
                         compresslevel=1) as zf:   # pth 压缩率极低, 取速度
        zf.writestr(_MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2))
        zf.writestr(_META, json.dumps(portable, ensure_ascii=False, indent=2))
        zf.write(str(vdir / _REF), _REF)
        for k, src in srcs.items():
            zf.write(str(src), zip_names[k])
    _log(progress, f"导出完成: {out} ({out.stat().st_size / (1 << 20):.0f} MB)")
    return out


def _export_distribution(name: str, meta: dict, vdir: Path,
                         srcs: dict[str, Path], out_path: Optional[str],
                         progress: Progress, author: str) -> Path:
    """导出分发式锁定模型 (.adrmodel): 权重加密 + HMAC + 署名签名。"""
    if not srcs:
        raise ValueError("该档案没有可导出的权重文件 (仅有参考音频), 无法生成分发式模型")
    if not author:
        raise ValueError("分发式模型必须有作者署名: 请在设置里填写, 或导出时填写")
    out = Path(out_path) if out_path else Path(f"{name}{DIST_EXT}")
    out.parent.mkdir(parents=True, exist_ok=True)

    salt = os.urandom(_ENC_SALT_LEN)
    enc_key, mac_key = _enc_keys(salt)
    zip_names: dict[str, str] = {}
    used: set[str] = set()
    for k, src in srcs.items():
        rel = _WPREFIX + src.name + ".enc"
        if rel in used:
            rel = _WPREFIX + f"{k}_{src.name}.enc"
        used.add(rel)
        zip_names[k] = rel
    nonces = {k: os.urandom(_ENC_NONCE_LEN) for k in srcs}
    dist_id = uuid.uuid4().hex

    portable = {k2: v for k2, v in meta.items() if k2 != "ref_audio"}
    for field in _FIELDS.values():
        portable[field] = None
    for k2 in ("weights_history", "last_sim", "degraded", "weights_bound_at"):
        portable.pop(k2, None)
    portable.update({
        "name": meta.get("name") or name,
        "locked": True,
        "model_kind": "distribution",
        "author": author,
        "license_notice": DIST_NOTICE,
        "distribution_id": dist_id,
    })

    integrity: dict[str, str] = {_REF: _sha256_file(vdir / _REF)}
    weight_mac: dict[str, str] = {}
    manifest = {
        "format": DIST_FORMAT, "version": DIST_VERSION,
        "model_kind": "distribution", "locked": True,
        "name": meta.get("name") or name,
        "created_at": meta.get("created_at"),
        "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "exported_by": f"adr voice_package dist v{DIST_VERSION}",
        "author": author,
        "notice": DIST_NOTICE,
        "distribution_id": dist_id,
        "cipher": "AES-256-CTR+HMAC-SHA256",
        "salt": salt.hex(),
        "weight_nonce": {k: nonces[k].hex() for k in srcs},
        "weight_mac": weight_mac,
        "weights": zip_names,
        "integrity": integrity,
    }

    _log(progress, f"写入分发式模型 {out.name} (加密权重 {len(srcs)} 个, 已签名)...")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED,
                         compresslevel=1) as zf:
        zf.writestr(_META, json.dumps(portable, ensure_ascii=False, indent=2))
        zf.write(str(vdir / _REF), _REF)
        for k, src in srcs.items():
            h, mh = _encrypt_file_to_zip(src, zf, zip_names[k], enc_key,
                                         mac_key, nonces[k])
            integrity[zip_names[k]] = h
            weight_mac[k] = mh
        manifest["weight_mac"] = weight_mac
        manifest["integrity"] = integrity
        manifest["signature"] = _sign_manifest(manifest)
        zf.writestr(_MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2))
    _log(progress, f"导出完成: {out} ({out.stat().st_size / (1 << 20):.0f} MB, 已锁定)")
    return out


# ---------------------------------------------------------------- 导入

def import_voice(pkg_path: str, name: Optional[str] = None,
                 overwrite: bool = False, progress: Progress = None,
                 force: bool = False) -> dict:
    """导入 .adrvoice 包, 返回 {name, weights, ref}。冲突默认拒绝。

    批次88 (SEC-05): 覆盖同名但内容不同的权重时, 先统计还有哪些档案引用
    该文件 (``force=False`` 且有其它使用者则报错并列出"影响 N 个档案");
    ``force=True`` 才允许连带换掉别人正在用的权重。
    """
    pkg = Path(pkg_path)
    if not pkg.exists():
        raise ValueError(f"包不存在: {pkg}")
    # 批次66: 锁包住整个导入含失败回滚, 修冲突检查与落位间的 TOCTOU。
    # _IMPORT_LOCK 串行全部导入 (权重目录/暂存名跨档案共享, 同名权重会互相覆盖);
    # held 内再挂 profile_lock(目标名), 与 save/bind/rollback 等同名写者互斥。
    with _IMPORT_LOCK, contextlib.ExitStack() as held:
        # 分发式 .adrmodel 按包内 manifest.format 分派 (不看后缀, 改名也能识别);
        # 旧 .adrvoice (adr-voice-profile) 照走原路径导出成可训练源模型。
        try:
            with zipfile.ZipFile(pkg) as _zf:
                # 读前先看声明大小 (zip-bomb 防护): 超限的清单不在预判阶段读入内存,
                # 交给下面的正式路径按统一文案拒绝。
                if _zf.getinfo(_MANIFEST).file_size > _MAX_INMEM_BYTES:
                    _m0 = None
                else:
                    _m0 = json.loads(_zf.read(_MANIFEST))
        except Exception:  # noqa: BLE001 - 坏包交给原路径报统一错误
            _m0 = None
        if isinstance(_m0, dict) and _m0.get("format") == DIST_FORMAT:
            return _import_distribution(pkg, name, overwrite, progress, held, force)
        return _import_voice(pkg, name, overwrite, progress, held, force)


def _import_voice(pkg: Path, name: Optional[str], overwrite: bool,
                  progress: Progress, held: contextlib.ExitStack,
                  force: bool = False) -> dict:
    created: list[Path] = []   # 本次暂存的临时文件 (失败回滚只删这些, 不碰既有档案)
    try:
        with zipfile.ZipFile(pkg) as zf:
            names = set(zf.namelist())
            for must in (_MANIFEST, _META, _REF):
                if must not in names:
                    raise ValueError(f"包缺少 {must}, 不是有效的音色档案包")
            # 批次66: 解压前按声明大小拦 zip-bomb (任何 read/解压之前)
            total = sum(i.file_size for i in zf.infolist())
            if total > _MAX_TOTAL_BYTES:
                raise ValueError(
                    f"包解压后总大小 {total >> 20}MB 超上限 "
                    f"{_MAX_TOTAL_BYTES >> 20}MB (ADR_IMPORT_MAX_TOTAL_MB 可调)")
            for must in (_MANIFEST, _META):
                if zf.getinfo(must).file_size > _MAX_INMEM_BYTES:
                    raise ValueError(
                        f"包内 {must} 解压后超上限 {_MAX_INMEM_BYTES >> 20}MB "
                        f"(ADR_IMPORT_MAX_INMEM_MB 可调)")
            manifest = json.loads(zf.read(_MANIFEST))
            if manifest.get("format") != FORMAT:
                raise ValueError("manifest.format 不符, 不是 ADR 音色档案包")
            ver = int(manifest.get("version", 0))
            if ver > VERSION:
                raise ValueError(f"容器版本过新: v{ver} > 本机支持 v{VERSION}")

            # 完整性校验 (清单里登记且包内存在的文件全查)
            for rel, want in (manifest.get("integrity") or {}).items():
                if rel in names and _sha256_member(zf, rel) != want:
                    raise ValueError(f"完整性校验失败: {rel} (包损坏)")

            target = (name or manifest.get("name") or "").strip()
            if not is_safe_name(target):
                raise ValueError(f"音色名非法: {target!r}")
            held.enter_context(voice_library.profile_lock(target))   # 批次66
            vdir = voice_library.VOICES_DIR / target
            # 冲突判据 = 已有真实档案 (meta.json); 残留半截目录 (仅 ref) 放行续用
            if (vdir / "meta.json").exists() and not overwrite:
                raise ValueError(f"档案已存在: {target} (--overwrite 覆盖或 --name 换名)")

            # 权重清单: 只允许 weights/<单段文件名>, 防 zip-slip
            plan: dict[str, str] = {}
            for kind, rel in (manifest.get("weights") or {}).items():
                if kind not in _FIELDS:
                    continue
                if (not rel or not rel.startswith(_WPREFIX)
                        or "/" in rel[len(_WPREFIX):] or ".." in rel
                        or rel not in names):
                    raise ValueError(f"manifest 权重路径非法或文件缺失: {rel!r}")
                plan[kind] = rel

            # 冲突预检 (批次88 / SEC-05):
            # - 同 hash → 直接复用, 不做无意义覆盖 (也不再需要 force);
            # - 不同 hash + overwrite → 统计其它引用档案, 未 force 则拒绝并
            #   报出"将影响 N 个档案", 避免一次导入静默换掉别人正在用的音色。
            placements: dict[str, Path] = {}
            reuse: set[str] = set()
            for kind, rel in plan.items():
                dst = _dst_dir(kind, target) / Path(rel).name
                if dst.exists():
                    if _sha256_file(dst) == _sha256_member(zf, rel):
                        _log(progress,
                             f"{kind}: 本机已存在同 hash 权重, 复用 {dst.name}")
                        reuse.add(kind)
                    elif not overwrite:
                        raise ValueError(
                            f"权重文件冲突: {dst} (--overwrite 覆盖)")
                    else:
                        users = _profiles_using(dst, target)
                        if users and not force:
                            raise ValueError(
                                f"覆盖 {dst.name} 将影响 {len(users)} 个档案: "
                                f"{', '.join(users)}"
                                f" (确认后加 force/--force)")
                        if users:
                            _log(progress,
                                 f"{kind}: 覆盖 {dst.name}, 将影响 "
                                 f"{len(users)} 个档案 ({', '.join(users)})")
                        else:
                            _log(progress, f"{kind}: 覆盖 {dst.name}")
                placements[kind] = dst

            # 两段式提交 (批次62): 先把权重/ref/meta 全部写成临时文件并校验,
            # meta 解析也在替换之前完成; 全部通过后才一次性 os.replace 落位。
            # 任何中途失败只删临时文件 (created), 既有档案的 ref.wav/权重不受损;
            # overwrite 走临时文件替换, 修复旧实现 "overwrite 不覆盖旧权重字节"。
            commits: list[tuple[str, Path, Path]] = []   # (kind, tmp, final)
            for kind, rel in plan.items():
                dst = placements[kind]
                if kind in reuse:
                    continue   # 同 hash 复用 (前置预检已保证字节一致)
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".adrimport.tmp")
                _copy_member(zf, rel, tmp)
                created.append(tmp)
                commits.append((kind, tmp, dst))
                _log(progress, f"{kind} → {dst} (暂存)")

            from adr.models.gsv_engine import validate_weights_file
            for kind, tmp, _dst in commits:
                if kind in ("t2s", "vits"):
                    _log(progress, f"校验 {kind} 权重...")
                    validate_weights_file(str(tmp))

            vdir.mkdir(parents=True, exist_ok=True)
            ref_tmp = vdir / (_REF + ".adrimport.tmp")
            created.append(ref_tmp)
            _copy_member(zf, _REF, ref_tmp)   # 批次66: 流式落盘, 不整块读进内存

            pmeta = json.loads(zf.read(_META))   # 损坏包在此抛错, 既有档案此刻完好
            pmeta["name"] = target
            # 源模型包不接受锁定标记 (锁定只能来自已验签的分发式模型)
            for _flag in LOCKED_FLAGS:
                pmeta.pop(_flag, None)
            for kind, field in _FIELDS.items():
                if kind not in placements:
                    pmeta[field] = None
                elif kind == "rvc":
                    pmeta[field] = placements[kind].name   # weight_root 下纯文件名
                else:
                    pmeta[field] = str(placements[kind])   # 本机绝对路径
            meta_tmp = vdir / f"meta.json.{os.getpid()}.{uuid.uuid4().hex}.tmp"
            meta_tmp.write_text(json.dumps(pmeta, ensure_ascii=False, indent=2),
                                encoding="utf-8")
            created.append(meta_tmp)

            # ---- 提交: 全部校验/解析通过后才做破坏性替换 ----
            # 批次83 (#16): 每个目标落位前先把既有文件挪到 .adrbak 备份,
            # 中途失败按逆序回滚。旧实现依次 os.replace, 失败会留下
            # "新权重/新 ref + 旧 meta" 的半新档案 (meta 与实际字节不符)。
            backups: list[tuple[Path, Optional[Path]]] = []   # (final, 备份或 None=原不存在)

            def _commit(tmp: Path, final: Path) -> None:
                backup = None
                if final.exists():
                    backup = final.with_name(
                        f"{final.name}.{os.getpid()}.{uuid.uuid4().hex}.adrbak")
                    os.replace(str(final), str(backup))
                backups.append((final, backup))
                os.replace(str(tmp), str(final))

            try:
                for _kind, tmp, dst in commits:
                    _commit(tmp, dst)
                _commit(ref_tmp, vdir / _REF)
                _commit(meta_tmp, vdir / "meta.json")
            except Exception:
                # 逆序恢复: 有备份的还原, 原本不存在的删掉新落位文件
                for final, backup in reversed(backups):
                    try:
                        if backup is not None:
                            os.replace(str(backup), str(final))
                        else:
                            final.unlink(missing_ok=True)
                    except OSError:
                        _log(progress, f"回滚失败, 旧文件保留在 {backup}")
                raise
            else:
                for _final, backup in backups:
                    if backup is not None:
                        backup.unlink(missing_ok=True)
    except Exception:
        for f in created:
            f.unlink(missing_ok=True)
        raise

    _log(progress, f"导入完成: {target}")
    return {"name": target,
            "ref": str(voice_library.VOICES_DIR / target / _REF),
            "weights": {k: str(p) for k, p in placements.items()}}


def _import_distribution(pkg: Path, name: Optional[str], overwrite: bool,
                         progress: Progress, held: contextlib.ExitStack,
                         force: bool = False) -> dict:
    """导入分发式锁定模型 (.adrmodel): 验签 → 解密 → 落位 → meta 写锁定标记。

    与源模型导入共用「先暂存校验、后备份替换、失败回滚」提交语义。
    锁定标记 (locked/model_kind/author/license_notice/distribution_id) 写入
    meta 后: 续训/换权/再导出被拒, 正常合成与删除不受影响。
    """
    created: list[Path] = []
    try:
        with zipfile.ZipFile(pkg) as zf:
            names = set(zf.namelist())
            for must in (_MANIFEST, _META, _REF):
                if must not in names:
                    raise ValueError(f"包缺少 {must}, 不是有效的分发式模型包")
            total = sum(i.file_size for i in zf.infolist())
            if total > _MAX_TOTAL_BYTES:
                raise ValueError(
                    f"包解压后总大小 {total >> 20}MB 超上限 "
                    f"{_MAX_TOTAL_BYTES >> 20}MB (ADR_IMPORT_MAX_TOTAL_MB 可调)")
            for must in (_MANIFEST, _META):
                if zf.getinfo(must).file_size > _MAX_INMEM_BYTES:
                    raise ValueError(
                        f"包内 {must} 解压后超上限 {_MAX_INMEM_BYTES >> 20}MB "
                        "(ADR_IMPORT_MAX_INMEM_MB 可调)")
            manifest = json.loads(zf.read(_MANIFEST))
            if manifest.get("format") != DIST_FORMAT:
                raise ValueError("manifest.format 不符, 不是分发式模型包")
            ver = int(manifest.get("version", 0))
            if ver > DIST_VERSION:
                raise ValueError(f"分发式模型版本过新: v{ver} > 本机支持 v{DIST_VERSION}")
            _log(progress, "校验作者署名与完整性签名...")
            if not _verify_manifest(manifest):
                raise ValueError(
                    "分发式模型署名校验失败 (包被篡改或来源不明), 已拒绝导入")
            integrity = manifest.get("integrity") or {}
            for rel, want in integrity.items():
                if rel in names and _sha256_member(zf, rel) != want:
                    raise ValueError(f"完整性校验失败: {rel} (包损坏或被篡改)")

            target = (name or manifest.get("name") or "").strip()
            if not is_safe_name(target):
                raise ValueError(f"音色名非法: {target!r}")
            held.enter_context(voice_library.profile_lock(target))
            vdir = voice_library.VOICES_DIR / target
            if (vdir / "meta.json").exists() and not overwrite:
                raise ValueError(f"档案已存在: {target} (--overwrite 覆盖或 --name 换名)")

            weights = manifest.get("weights") or {}
            if not weights:
                raise ValueError("分发式模型没有任何权重文件, 无法导入")
            plan: dict[str, str] = {}
            for kind, rel in weights.items():
                if kind not in _FIELDS:
                    continue
                if (not rel or not rel.startswith(_WPREFIX)
                        or "/" in rel[len(_WPREFIX):] or ".." in rel
                        or rel not in names):
                    raise ValueError(f"manifest 权重路径非法或文件缺失: {rel!r}")
                plan[kind] = rel
            if not plan:
                raise ValueError("分发式模型没有可用权重")

            try:
                salt = bytes.fromhex(str(manifest.get("salt") or ""))
            except ValueError:
                salt = b""
            if len(salt) != _ENC_SALT_LEN:
                raise ValueError("分发式模型密钥参数损坏")
            enc_key, mac_key = _enc_keys(salt)
            nonce_map = manifest.get("weight_nonce") or {}
            mac_map = manifest.get("weight_mac") or {}

            commits: list[tuple[Path, Path]] = []   # (tmp, final)
            placements: dict[str, Path] = {}
            from adr.models.gsv_engine import validate_weights_file
            for kind, rel in plan.items():
                base = Path(rel).name
                if base.endswith(".enc"):
                    base = base[:-4]
                dst = _dst_dir(kind, target) / base
                placements[kind] = dst
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".adrimport.tmp")
                created.append(tmp)
                try:
                    nonce = bytes.fromhex(str(nonce_map.get(kind) or ""))
                except ValueError:
                    nonce = b""
                if len(nonce) != _ENC_NONCE_LEN:
                    raise ValueError("分发式模型密钥参数损坏")
                _log(progress, f"解密 {kind} 权重...")
                _decrypt_member(zf, rel, tmp, enc_key, mac_key, nonce,
                                mac_map.get(kind, ""))
                if dst.exists():
                    if _sha256_file(dst) == _sha256_file(tmp):
                        _log(progress,
                             f"{kind}: 本机已存在同内容权重, 复用 {dst.name}")
                        tmp.unlink(missing_ok=True)
                        continue
                    if not overwrite:
                        raise ValueError(f"权重文件冲突: {dst} (--overwrite 覆盖)")
                    users = _profiles_using(dst, target)
                    if users and not force:
                        raise ValueError(
                            f"覆盖 {dst.name} 将影响 {len(users)} 个档案: "
                            f"{', '.join(users)} (确认后加 force/--force)")
                if kind in ("t2s", "vits"):
                    _log(progress, f"校验 {kind} 权重...")
                    validate_weights_file(str(tmp))
                commits.append((tmp, dst))

            vdir.mkdir(parents=True, exist_ok=True)
            ref_tmp = vdir / (_REF + ".adrimport.tmp")
            created.append(ref_tmp)
            _copy_member(zf, _REF, ref_tmp)

            pmeta = json.loads(zf.read(_META))   # 损坏包在此抛错, 既有档案此刻完好
            pmeta["name"] = target
            for kind, field in _FIELDS.items():
                if kind not in placements:
                    pmeta[field] = None
                elif kind == "rvc":
                    pmeta[field] = placements[kind].name
                else:
                    pmeta[field] = str(placements[kind])
            pmeta["locked"] = True
            pmeta["model_kind"] = "distribution"
            pmeta["author"] = str(manifest.get("author") or "")
            pmeta["license_notice"] = str(manifest.get("notice") or DIST_NOTICE)
            pmeta["distribution_id"] = str(manifest.get("distribution_id") or "")
            for k2 in ("weights_history", "last_sim", "degraded", "weights_bound_at"):
                pmeta.pop(k2, None)
            meta_tmp = vdir / f"meta.json.{os.getpid()}.{uuid.uuid4().hex}.tmp"
            meta_tmp.write_text(json.dumps(pmeta, ensure_ascii=False, indent=2),
                                encoding="utf-8")
            created.append(meta_tmp)

            # ---- 提交: 全部校验/解密通过后才做破坏性替换 (同源模型导入) ----
            backups: list[tuple[Path, Optional[Path]]] = []

            def _commit(tmp: Path, final: Path) -> None:
                backup = None
                if final.exists():
                    backup = final.with_name(
                        f"{final.name}.{os.getpid()}.{uuid.uuid4().hex}.adrbak")
                    os.replace(str(final), str(backup))
                backups.append((final, backup))
                os.replace(str(tmp), str(final))

            try:
                for tmp, dst in commits:
                    _commit(tmp, dst)
                _commit(ref_tmp, vdir / _REF)
                _commit(meta_tmp, vdir / "meta.json")
            except Exception:
                for final, backup in reversed(backups):
                    try:
                        if backup is not None:
                            os.replace(str(backup), str(final))
                        else:
                            final.unlink(missing_ok=True)
                    except OSError:
                        _log(progress, f"回滚失败, 旧文件保留在 {backup}")
                raise
            else:
                for _final, backup in backups:
                    if backup is not None:
                        backup.unlink(missing_ok=True)
    except zipfile.BadZipFile as e:
        for f in created:
            f.unlink(missing_ok=True)
        raise ValueError(f"不是有效的分发式模型包: {e}") from e
    except Exception:
        for f in created:
            f.unlink(missing_ok=True)
        raise

    author = str(manifest.get("author") or "")
    _log(progress, f"导入完成 (分发式锁定模型, 作者: {author or '未署名'}): {target}")
    return {"name": target,
            "ref": str(voice_library.VOICES_DIR / target / _REF),
            "weights": {k: str(p) for k, p in placements.items()},
            "locked": True, "model_kind": "distribution", "author": author}
