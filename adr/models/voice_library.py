"""音色档案库: 录一次 → 存成命名音色 → 永久复用 (快速克隆的持久化层)。

档案结构: <ADR_DATA_DIR>/voices/<name>/
    ref.wav        参考音频 (3-10 秒干净人声)
    meta.json      {prompt_text, t2s_weights, vits_weights, created_at}

权重字段可指向微调产物 (如 GPT_weights_v2/user_voice-e8.ckpt),
实现"零样本即用 + 微调升级"两档持久化。

2026-11-15 (深审后修复): 档案目录从仓库 data/voices 迁到 ADR_DATA_DIR。
原实现绑在 REPO_ROOT 下, 安装版解析成 <安装目录>\\runtime\\data\\voices —
装完即空, 用户此前训练的模型"看起来丢了"; 且 meta 里存绝对路径, 换机/重装
必然断。现在: 落盘位置跟用户数据目录走 (跨安装/升级保留), 读取时按文件名
在多个权重目录里重新解析 (见 resolve_weights)。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

from adr.core.config import adr_data_dir
from adr.core.naming import is_safe_name, resolve_within

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
# 用户数据目录 (Windows: %LOCALAPPDATA%/ADR/data 或历史 F:/ADR_data),
# 与安装目录解耦 — 覆盖安装/换包型都不影响音色档案。
VOICES_DIR = adr_data_dir() / "voices"
# 旧位置 (仓库/安装目录内): 仅用于一次性迁移, 迁移完不再写入
LEGACY_VOICES_DIR = REPO_ROOT / "data" / "voices"
_MIGRATE_MARK = ".migrated_from_repo_v1"
_migrate_done = False

# 权重搜索目录 (按顺序): 用户归档 > GSV 训练产物 > 预训练底模, 可用
# ADR_WEIGHTS_DIRS (分号分隔) 追加自定义目录。meta 里只存文件名也能找回。
WEIGHTS_SEARCH_DIRS = (
    "weights_archive",
    "weights",
    "third_party/gpt_sovits/SoVITS_weights_v2",
    "third_party/gpt_sovits/GPT_weights_v2",
    "third_party/gpt_sovits/GPT_SoVITS/pretrained_models",
)


def _weight_roots() -> list[Path]:
    roots = [adr_data_dir() / rel for rel in WEIGHTS_SEARCH_DIRS]
    roots += [REPO_ROOT / rel for rel in WEIGHTS_SEARCH_DIRS]
    for extra in os.environ.get("ADR_WEIGHTS_DIRS", "").split(os.pathsep):
        if extra.strip():
            roots.append(Path(extra.strip()))
    return roots


def resolve_weights(value: str | None) -> str | None:
    """把 meta 里的权重路径解析成当前机器上真实存在的文件。

    - 原路径存在 → 原样返回
    - 否则取文件名, 在 WEIGHTS_SEARCH_DIRS 里逐个找 (跨安装/换机/重命名目录)
    - 都找不到 → 返回原值 (引擎会给出可读的"权重不存在"错误, 不静默降级成零样本)
    """
    if not value:
        return value
    p = Path(value)
    if p.is_file():
        return str(p)
    name = p.name
    for root in _weight_roots():
        cand = root / name
        if cand.is_file():
            return str(cand)
    return value


def _migrate_legacy_once() -> None:
    """把旧 data/voices 一次性复制到用户数据目录 (只复制, 不删旧目录)。

    仅在 VOICES_DIR 仍是默认位置时执行 — 测试里 monkeypatch VOICES_DIR 的
    场景不会被真实档案污染。marker 存在即跳过, 幂等。
    """
    global _migrate_done
    if _migrate_done or VOICES_DIR != adr_data_dir() / "voices":
        return
    _migrate_done = True
    try:
        VOICES_DIR.mkdir(parents=True, exist_ok=True)
        mark = VOICES_DIR / _MIGRATE_MARK
        if mark.exists() or not LEGACY_VOICES_DIR.is_dir():
            return
        for src in LEGACY_VOICES_DIR.iterdir():
            if not src.is_dir() or src.name.startswith("_sweep_tmp"):
                continue
            dst = VOICES_DIR / src.name
            if dst.exists():
                continue
            shutil.copytree(src, dst, dirs_exist_ok=True)
        mark.write_text("migrated " + time.strftime("%Y-%m-%d %H:%M:%S"),
                        encoding="utf-8")
    except OSError:
        # 迁移失败不阻断启动: 用户仍可在设置里手动指定/重新导入
        return



def _trim_silence(wav, sr: int, top_db: float = 30.0):
    """首尾静音裁剪 (纯 numpy, 同 librosa.effects.trim 思路, 免重导入)。"""
    import numpy as np
    frame = max(1, int(0.025 * sr))
    n = len(wav) // frame
    if n < 4:
        return wav
    db = 20 * np.log10(
        np.sqrt((wav[: n * frame].reshape(n, frame) ** 2).mean(axis=1)) + 1e-8)
    loud = np.where(db > db.max() - top_db)[0]
    if len(loud) == 0:
        return wav
    return wav[loud[0] * frame: (loud[-1] + 1) * frame]


def _materialize_ref(src: str, dst: Path) -> dict:
    """ref 落盘 + 时长兜底 (批次18)。

    GSV 合成硬限制 ref 3~10s (TTS.py:815)。此前入库只 copy 不校验,
    超长 ref 直接产出"建档即踩坑"档案 (批次17 事故根源)。
    - ≤10s: 原样 copy
    - >10s: 去首尾静音后取前 8s (留安全边) 重采样写 PCM_16
    - <3s / 无法读取: 报错拒绝 (音频内容不足, 无法自动修复)
    返回 {"action": "copy"|"clipped", "duration_s", "orig_s"?}。
    """
    import soundfile as sf
    try:
        info = sf.info(src)
    except Exception as e:
        raise ValueError(f"参考音频无法读取 (损坏或格式不支持): {e}") from e
    dur = info.frames / info.samplerate
    if dur < 3.0:
        raise ValueError(f"参考音频仅 {dur:.1f}s, 至少需要 3s 干净人声")
    # 批次83 (#17): 先写唯一临时文件再 os.replace — copy/裁剪中途失败或断电
    # 不会在最终 ref.wav 留下半截文件 (旧实现直写档案路径)。
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp.wav")
    try:
        if dur <= 10.0:
            shutil.copy2(src, tmp)
            os.replace(str(tmp), str(dst))
            return {"action": "copy", "duration_s": round(dur, 2)}

        wav, sr = sf.read(src, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = _trim_silence(wav, sr)[: int(8.0 * sr)]
        if len(wav) < int(3.0 * sr):
            # 极端: 去静音后不足 3s (几乎全静音), 兜底取原始前 8s
            wav, sr = sf.read(src, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            wav = wav[: int(8.0 * sr)]
        sf.write(str(tmp), wav, sr, subtype="PCM_16")
        os.replace(str(tmp), str(dst))
    finally:
        tmp.unlink(missing_ok=True)
    print(f"[voice] ref 超长已自动裁剪: {dur:.1f}s -> {len(wav)/sr:.1f}s "
          f"(GSV 合成限 3~10s)", flush=True)
    return {"action": "clipped", "duration_s": round(len(wav) / sr, 2),
            "orig_s": round(dur, 2)}


# 批次66: 档案级进程内锁 — meta 读-改-写 (save/bind/finalize/rollback/import)
# 同名档案串行, 防并发丢更新。仅进程内; 跨进程并发写同名档案不在保护范围。
_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def profile_lock(name: str) -> threading.RLock:
    """同名档案共用一把可重入锁 (批次66)。"""
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(name, threading.RLock())


def _write_meta(vdir: Path, meta: dict) -> None:
    """meta 原子写 (.tmp 中转 + os.replace) — 断电/并发读不会见到半截 JSON。"""
    # 批次66: tmp 名唯一 (旧固定 meta.json.tmp 并发会互相截断);
    # Windows 下目标被读者短暂占用时 os.replace 抛 PermissionError, 短重试。
    tmp_path = vdir / f"meta.json.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        for attempt in range(10):
            try:
                os.replace(str(tmp_path), str(vdir / "meta.json"))
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        tmp_path.unlink(missing_ok=True)


def save_voice(
    name: str,
    ref_audio: str,
    prompt_text: str = "",
    t2s_weights: str | None = None,
    vits_weights: str | None = None,
    rvc_weights: str | None = None,   # D1: RVC 转换模型 (.pth 文件名)
    rvc_index: str | None = None,     # D1: faiss 索引路径
    style: str = "",                     # 批次7: 默认说话风格/人设描述
    language: str = "zh",                # 批次53: 参考音频语种 (语言默认联动面)
    source: str = "",                    # 批次62: 素材来源声明 (空=未声明)
    consent: dict | None = None,      # 批次62: 声纹权利人单独同意记录
) -> Path:
    """保存音色档案, 返回档案目录。ref 超长自动裁剪 (见 _materialize_ref)。"""
    name = name.strip().replace("/", "_").replace("\\", "_")
    if not name:
        raise ValueError("音色名不能为空")
    # 批次41a: 清洗后仍可能残留危险成分 — ".." 直接目录穿越 (ref 会写进
    # 档案库上级目录); "C:xxx" 这类盘符名经 pathlib 拼接会整体替换路径。
    # is_safe_name 拦 "..", resolve 检查兜底拼接后必须仍落在档案库根内。
    if not is_safe_name(name):
        raise ValueError(f"音色名含非法路径成分: {name!r}")
    _migrate_legacy_once()
    vdir = resolve_within(VOICES_DIR, name)
    if vdir is None:
        raise ValueError(f"音色名解析后越出档案库目录: {name!r}")
    with profile_lock(name):   # 批次66: ref + meta 整体与同名其他写者串行
        return _save_voice_locked(vdir, name, ref_audio, prompt_text, t2s_weights,
                                  vits_weights, rvc_weights, rvc_index, style,
                                  language, source, consent)


def _save_voice_locked(vdir, name, ref_audio, prompt_text, t2s_weights,
                       vits_weights, rvc_weights, rvc_index, style, language,
                       source, consent) -> Path:
    created = not vdir.exists()
    vdir.mkdir(parents=True, exist_ok=True)
    try:
        dst = vdir / "ref.wav"
        _materialize_ref(ref_audio, dst)
        # sampling 属档案级手工调优项 (批次20): 重建档案时保留, 不被覆盖
        prev_sampling = None
        try:
            prev_sampling = json.loads(
                (vdir / "meta.json").read_text(encoding="utf-8")).get("sampling")
        except Exception:
            pass
        meta = {
            "name": name,
            "prompt_text": prompt_text,
            "t2s_weights": t2s_weights,
            "vits_weights": vits_weights,
            "rvc_weights": rvc_weights,
            "rvc_index": rvc_index,
            "style": style,
            "language": (language or "zh").lower(),
            "source": source or None,    # 批次62: 素材来源声明 (旧档案无此键, 读侧 .get)
            "consent": consent,          # 批次62: 声纹单独同意 {granted, at, statement}
            "sampling": prev_sampling,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        _write_meta(vdir, meta)
    except BaseException:
        # 本次新建的目录建档失败不留残缺目录 (旧实现留下无 meta 的隐藏目录, 既看不到也删不掉)
        if created:
            shutil.rmtree(vdir, ignore_errors=True)
        raise
    return vdir


def bind_weights(
    name: str,
    vits_weights: str | None,
    t2s_weights: str | None = None,
    sim: float | None = None,
    note: str = "",
) -> dict:
    """批次50 (m10 E 节): 绑定续训/重训产出的新权重, 旧绑定自动入
    weights_history — 续训翻车可回滚 (rollback_voice)。

    与 save_voice 的区别: 只动权重面, 不重建 ref/prompt (续训闭环不改参考音)。
    sim = 新权重相似度 (门禁曲线 best_sim, 可 None); 旧绑定的 last_sim 随其
    入史。档案不存在 / 无既有绑定时报错 (首绑走 save_voice / 微调建档)。
    """
    if not is_safe_name(name):
        raise ValueError(f"音色档案名非法: {name!r}")
    _migrate_legacy_once()
    with profile_lock(name):   # 批次66: 读-改-写整体加锁防丢更新
        return _bind_weights_locked(name, vits_weights, t2s_weights, sim, note)


def _bind_weights_locked(name, vits_weights, t2s_weights, sim, note) -> dict:
    vdir = VOICES_DIR / name
    meta_path = vdir / "meta.json"
    if not meta_path.exists():
        raise ValueError(f"档案不存在: {name} (首次建档走微调建档或 save_voice)")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("locked"):
        raise ValueError(f"档案「{name}」是分发式锁定模型, 禁止换权/续训")
    old_vits = meta.get("vits_weights")
    if not old_vits:
        raise ValueError(f"档案「{name}」无既有绑定权重, 无需版本化 (首绑走 save_voice)")
    hist = meta.get("weights_history") or []
    hist.append({
        "vits": old_vits,
        "t2s": meta.get("t2s_weights"),
        "sim": meta.get("last_sim"),
        "bound_at": meta.get("weights_bound_at") or meta.get("created_at", ""),
        "note": note or "被新版本替换",
    })
    meta["weights_history"] = hist
    meta["vits_weights"] = vits_weights
    meta["t2s_weights"] = t2s_weights
    meta["last_sim"] = sim
    meta["weights_bound_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta.pop("degraded", None)  # 新绑定重置退化标记 (以最新绑定为准)
    _write_meta(vdir, meta)
    return meta


def finalize_bind_sim(name: str, sim: float) -> dict | None:
    """批次50 (m10 E 节): 训练门禁收尾 — 新绑定权重相似度写回 last_sim,
    与旧版本 (history[-1].sim) 比对; 退化 (Δ < -0.05) 时置 degraded 标记
    并返回 {new_sim, old_sim}。首训无基线返回 None。

    门禁曲线 best_sim 由调用方 (console._train_reader) 计算, 本函数只做
    结算落盘 — bind 时子进程拿不到最终门禁曲线 (并行时序), 故拆两步。
    """
    if not is_safe_name(name):
        raise ValueError(f"音色档案名非法: {name!r}")
    with profile_lock(name):   # 批次66
        return _finalize_bind_sim_locked(name, sim)


def _finalize_bind_sim_locked(name: str, sim: float) -> dict | None:
    meta_path = VOICES_DIR / name / "meta.json"
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    hist = meta.get("weights_history") or []
    old_sim = hist[-1].get("sim") if hist else None
    meta["last_sim"] = sim
    degraded = None
    if old_sim is not None and sim < old_sim - 0.05:
        degraded = {"new_sim": sim, "old_sim": old_sim}
        meta["degraded"] = degraded
    else:
        meta.pop("degraded", None)
    _write_meta(VOICES_DIR / name, meta)
    return degraded


def voice_history(name: str) -> list[dict]:
    """权重版本历史 (旧→新; 现行绑定不在其中, 见 load_voice 的 vits_weights)。"""
    if not is_safe_name(name):
        raise ValueError(f"音色档案名非法: {name!r}")
    meta_path = VOICES_DIR / name / "meta.json"
    if not meta_path.exists():
        return []
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return meta.get("weights_history") or []


def rollback_voice(name: str) -> dict:
    """回滚到上一版权重: 现行绑定入史 (带 redo 标记), history 末个非回滚版
    恢复为现行 — 连续调用 = v3→v2→v1 逐版回退 (回滚让位的版本不再被
    当作"上一版"反复弹回, 只作再绑定前的备查记录)。

    无非回滚历史版 / 档案不存在报错。
    """
    if not is_safe_name(name):
        raise ValueError(f"音色档案名非法: {name!r}")
    with profile_lock(name):   # 批次66
        return _rollback_voice_locked(name)


def _rollback_voice_locked(name: str) -> dict:
    vdir = VOICES_DIR / name
    meta_path = vdir / "meta.json"
    if not meta_path.exists():
        raise ValueError(f"档案不存在: {name}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("locked"):
        raise ValueError(f"档案「{name}」是分发式锁定模型, 禁止回滚/换权")
    hist = meta.get("weights_history") or []
    # 末个非回滚条目 = 上一现行 ("redo" 条目是此前回滚时让位的版本, 跳过)
    idx = next((i for i in range(len(hist) - 1, -1, -1)
                if not hist[i].get("redo")), None)
    if idx is None:
        raise ValueError(f"档案「{name}」无历史版本可回滚")
    prev = hist.pop(idx)
    cur_vits = meta.get("vits_weights")
    if cur_vits:  # 现行绑定入史 (回滚动作本身也是一次版本变更)
        hist.insert(idx, {
            "vits": cur_vits,
            "t2s": meta.get("t2s_weights"),
            "sim": meta.get("last_sim"),
            "bound_at": meta.get("weights_bound_at") or meta.get("created_at", ""),
            "note": "回滚前版本",
            "redo": True,
        })
    meta["weights_history"] = hist
    meta["vits_weights"] = prev.get("vits")
    meta["t2s_weights"] = prev.get("t2s")
    meta["last_sim"] = prev.get("sim")
    meta["weights_bound_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta.pop("degraded", None)
    _write_meta(vdir, meta)
    return meta


def bind_emotion_ref(
    name: str,
    tag: str,
    audio_path: str,
    keywords: list[str] | None = None,
    prompt_text: str = "",
) -> dict:
    """规范步骤 b: 档案绑定带情绪标签的参考音频 (多情绪参考自动路由)。

    refs/<tag>.wav 落盘 (复用 ref 的 3~10s 时长兜底), meta["emotion_refs"][tag]
    记 {ref, keywords, prompt_text, added_at}。prompt_text 是该条参考自己的
    转写 — 路由命中时替换档案默认 prompt_text (错配 prompt 是情感毒药,
    见 emotion-steering-gsv-spec.md §六 教训 2)。
    返回更新后的 emotion_refs (tag → 条目)。
    """
    if not is_safe_name(name):
        raise ValueError(f"音色档案名非法: {name!r}")
    tag = (tag or "").strip()
    if not tag or not is_safe_name(tag):
        raise ValueError(f"情绪标签非法: {tag!r} (须为安全的文件名成分)")
    _migrate_legacy_once()
    vdir = VOICES_DIR / name
    if not (vdir / "meta.json").exists():
        raise ValueError(f"档案不存在: {name}")
    kws = sorted({k.strip().lower() for k in (keywords or []) if k and k.strip()})
    with profile_lock(name):   # 批次66: ref + meta 整体与同名其他写者串行
        meta = json.loads((vdir / "meta.json").read_text(encoding="utf-8"))
        if meta.get("locked"):
            raise ValueError(f"档案「{name}」是分发式锁定模型, 禁止改参考")
        (vdir / "refs").mkdir(parents=True, exist_ok=True)
        _materialize_ref(audio_path, vdir / "refs" / f"{tag}.wav")
        refs = dict(meta.get("emotion_refs") or {})
        refs[tag] = {
            "ref": f"refs/{tag}.wav",
            "keywords": kws,
            "prompt_text": prompt_text or "",
            "added_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        meta["emotion_refs"] = refs
        _write_meta(vdir, meta)
    return refs


def remove_emotion_ref(name: str, tag: str) -> dict:
    """移除情绪参考 (meta 条目 + refs/<tag>.wav 文件)。返回剩余 emotion_refs。"""
    if not is_safe_name(name):
        raise ValueError(f"音色档案名非法: {name!r}")
    tag = (tag or "").strip()
    _migrate_legacy_once()
    vdir = VOICES_DIR / name
    if not (vdir / "meta.json").exists():
        raise ValueError(f"档案不存在: {name}")
    with profile_lock(name):
        meta = json.loads((vdir / "meta.json").read_text(encoding="utf-8"))
        refs = dict(meta.get("emotion_refs") or {})
        if tag not in refs:
            raise ValueError(f"档案「{name}」未绑定情绪参考: {tag}")
        refs.pop(tag)
        meta["emotion_refs"] = refs
        _write_meta(vdir, meta)
    (vdir / "refs" / f"{tag}.wav").unlink(missing_ok=True)
    return refs


def list_voices() -> list[str]:
    """全部音色名 (首次调用顺带把旧 data/voices 迁到用户数据目录)。"""
    _migrate_legacy_once()
    if not VOICES_DIR.exists():
        return []
    return sorted(d.name for d in VOICES_DIR.iterdir()
                  if (d / "meta.json").exists() and (d / "ref.wav").exists())


def inspect_voices() -> dict:
    """扫描档案库, 返回 {"valid": [name...], "broken": [{name, reason}...]}。

    broken 覆盖 list_voices() 看不到的损坏/残缺目录 (建档中断、meta 损坏、
    ref 丢失), 供控制台展示与删除 — 此前这些目录藏在档案库里既看不到也删不掉。
    reason: missing_meta / meta_corrupt / missing_ref。
    """
    _migrate_legacy_once()
    valid: list[str] = []
    broken: list[dict] = []
    if not VOICES_DIR.exists():
        return {"valid": valid, "broken": broken}
    for d in sorted(VOICES_DIR.iterdir(), key=lambda p: p.name):
        if not d.is_dir() or d.name.startswith((".", "_sweep_tmp")):
            continue
        meta_p, ref_p = d / "meta.json", d / "ref.wav"
        if not meta_p.exists():
            broken.append({"name": d.name, "reason": "missing_meta"})
            continue
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                raise ValueError("meta.json 不是对象")
        except (OSError, ValueError):
            broken.append({"name": d.name, "reason": "meta_corrupt"})
            continue
        if not ref_p.exists():
            broken.append({"name": d.name, "reason": "missing_ref"})
            continue
        valid.append(d.name)
    return {"valid": valid, "broken": broken}


_PRETRAINED_DIR_MARK = "pretrained_models"


def _meta_weight_values(meta: dict) -> list[str]:
    """meta 里引用的全部权重值 (现行绑定 + 版本历史 + RVC)。"""
    out: list[str] = []
    if not isinstance(meta, dict):
        return out
    for k in ("t2s_weights", "vits_weights", "rvc_weights"):
        v = meta.get(k)
        if isinstance(v, str) and v.strip():
            out.append(v.strip())
    for h in meta.get("weights_history") or []:
        if isinstance(h, dict):
            for k in ("t2s", "vits"):
                v = h.get(k)
                if isinstance(v, str) and v.strip():
                    out.append(v.strip())
    return out


def _norm_weight_path(raw: str) -> str | None:
    resolved = resolve_weights(raw)
    if not resolved:
        return None
    try:
        return os.path.normcase(str(Path(resolved).resolve()))
    except OSError:
        return os.path.normcase(str(Path(resolved)))


def _referenced_weight_paths(exclude: str | None = None) -> set[str]:
    """除 exclude 外其它档案 (含损坏档案里能读出的 meta) 引用的权重路径集合。"""
    refs: set[str] = set()
    try:
        entries = list(VOICES_DIR.iterdir()) if VOICES_DIR.exists() else []
    except OSError:
        entries = []
    for d in entries:
        if (not d.is_dir() or d.name == exclude
                or d.name.startswith((".", "_sweep_tmp"))):
            continue
        try:
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(meta, dict):
            continue
        for raw in _meta_weight_values(meta):
            np = _norm_weight_path(raw)
            if np:
                refs.add(np)
    return refs


def _is_deletable_weight(path: Path) -> bool:
    """权重清理白名单: 只允许删权重搜索目录 (排除预训练底模) 下的文件。"""
    try:
        rp = path.resolve()
    except OSError:
        return False
    if _PRETRAINED_DIR_MARK.lower() in {p.lower() for p in rp.parts}:
        return False
    for root in _weight_roots():
        try:
            rr = root.resolve()
        except OSError:
            continue
        if rr in rp.parents:
            return True
    return False


_CKPT_STEM_RE = re.compile(r"^(?P<pre>.+)_e\d+_s\d+$")


def _sibling_checkpoints(path: Path) -> list[Path]:
    """同一轮训练产出的其它 epoch 检查点 (如 X_e1_s25.pth..X_e8_s200.pth)。"""
    m = _CKPT_STEM_RE.match(path.stem)
    if not m:
        return []
    pre = m.group("pre")
    try:
        cands = list(path.parent.glob(f"{pre}_e*_s*{path.suffix}"))
    except OSError:
        return []
    out = []
    for c in cands:
        cm = _CKPT_STEM_RE.match(c.stem)
        if cm and cm.group("pre") == pre and c.is_file():
            out.append(c)
    return sorted(out)


def delete_voice(name: str, delete_weights: bool = False) -> dict:
    """删除音色档案 (有效或损坏/残缺目录均可)。

    delete_weights=True 时一并清理该档案绑定的微调权重:
    - 只删权重搜索目录内 (排除预训练底模) 且未被其它档案 (含版本历史) 引用的文件;
    - 共用 / 受保护 / 删除失败的权重保留, 在 kept_weights 里列出原因
      (shared / protected / missing / failed)。
    返回 {"deleted": name, "removed_weights": [文件名...], "kept_weights": [{name, reason}...]}。
    """
    if not is_safe_name(name):
        raise ValueError(f"音色档案名非法: {name!r}")
    _migrate_legacy_once()
    vdir = resolve_within(VOICES_DIR, name)
    if vdir is None:
        raise ValueError(f"音色名解析后越出档案库目录: {name!r}")
    with profile_lock(name):
        if not vdir.is_dir():
            raise FileNotFoundError(f"档案不存在: {name}")
        raw_weights: list[str] = []
        shared: set[str] = set()
        if delete_weights:
            try:
                meta = json.loads((vdir / "meta.json").read_text(encoding="utf-8"))
                raw_weights = _meta_weight_values(meta)
            except Exception:
                raw_weights = []
            shared = _referenced_weight_paths(exclude=name)
        try:
            shutil.rmtree(vdir)
        except OSError as e:
            raise OSError(f"删除档案目录失败 (文件可能正被占用): {e}") from e
        removed: list[str] = []
        kept: list[dict] = []
        seen: set[str] = set()
        removed_paths: list[Path] = []
        for raw in raw_weights:
            resolved = resolve_weights(raw)
            if not resolved:
                continue
            np = _norm_weight_path(resolved)
            if not np or np in seen:
                continue
            seen.add(np)
            p = Path(resolved)
            fname = p.name
            if not p.is_file():
                kept.append({"name": fname, "reason": "missing"})
                continue
            if np in shared:
                kept.append({"name": fname, "reason": "shared"})
                continue
            if not _is_deletable_weight(p):
                kept.append({"name": fname, "reason": "protected"})
                continue
            try:
                p.unlink()
                removed.append(fname)
                removed_paths.append(p)
            except OSError:
                kept.append({"name": fname, "reason": "failed"})
        # 训练留存的其它 epoch 检查点 (meta 只记最终权重, 旧检查点一并清理)
        for p in removed_paths:
            for sib in _sibling_checkpoints(p):
                snp = _norm_weight_path(str(sib))
                if not snp or snp in seen:
                    continue
                seen.add(snp)
                if snp in shared:
                    kept.append({"name": sib.name, "reason": "shared"})
                    continue
                if not _is_deletable_weight(sib):
                    kept.append({"name": sib.name, "reason": "protected"})
                    continue
                try:
                    sib.unlink()
                    removed.append(sib.name)
                except OSError:
                    kept.append({"name": sib.name, "reason": "failed"})
        return {"deleted": name, "removed_weights": removed, "kept_weights": kept}


def load_voice(name: str) -> dict:
    """加载音色档案 → {ref_audio, prompt_text, t2s_weights, vits_weights}。

    权重路径在此统一解析 (跨安装/换机后仍能找到同名权重文件)。
    """
    # 批次41a: 用户可控名直接拼路径, 非法成分 (../ 等) 先拒绝再落盘
    if not is_safe_name(name):
        raise ValueError(f"音色档案名非法: {name!r}")
    _migrate_legacy_once()
    vdir = VOICES_DIR / name
    meta = json.loads((vdir / "meta.json").read_text(encoding="utf-8"))
    meta["ref_audio"] = str(vdir / "ref.wav")
    for key in ("t2s_weights", "vits_weights"):
        if meta.get(key):
            meta[f"{key}_missing"] = not Path(resolve_weights(meta[key])).is_file()
            meta[key] = resolve_weights(meta[key])
    # 步骤 b: 情绪参考解析为绝对路径; 文件已丢失的条目剔除 (路由是增强,
    # 不因残缺条目让档案加载失败)。
    refs = meta.get("emotion_refs")
    if isinstance(refs, dict) and refs:
        resolved = {}
        for tg, ent in refs.items():
            if not isinstance(ent, dict):
                continue
            p = vdir / "refs" / f"{tg}.wav"
            if p.is_file():
                e = dict(ent)
                e["ref"] = str(p)
                resolved[tg] = e
        meta["emotion_refs"] = resolved
    return meta


_PROBE_TEXT = "你好,这是我的声音克隆测试,希望听起来像我。"
_PROBE_LEN_S = 7.0     # 参考段长度
_SWEEP_COUNT = 6       # 扫段数

# 节奏过滤阈值: 静音占比过高 / 长停顿过多 / 尾音塌陷的段不进克隆打分
_RHYTHM_MAX_SILENCE = 0.35   # 帧级静音占比上限
_RHYTHM_MAX_PAUSES = 2       # ≥200ms 停顿次数上限
_RHYTHM_MIN_TAIL_DB = -10.0  # 尾部 400ms 相对全段均值的最小 dB


def _seg_rhythm(seg, sr: int) -> dict:
    """段级节奏特征 (纯 numpy, 毫秒级): 静音占比 / 长停顿数 / 尾音相对能量。

    选段加节奏过滤的依据: 参考段若本身破碎 (多次停顿) 或尾音塌陷,
    克隆输出会逐句模仿该节奏 — 用户听感"顿挫"的根源之一。
    """
    import numpy as np
    frame = int(0.025 * sr)
    n = len(seg) // frame
    if n < 10:
        return {"silence_ratio": 1.0, "pauses": 99, "tail_db": -99.0}
    frames = seg[: n * frame].reshape(n, frame)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-8)
    sil = db < -40.0
    min_pause = max(1, int(0.2 / 0.025))
    pauses = run = 0
    for s in sil:
        run = run + 1 if s else 0
        if run == min_pause:
            pauses += 1
    tail_n = min(n, max(1, int(0.4 / 0.025)))
    tail_db = float(db[-tail_n:].mean() - db.mean())
    return {"silence_ratio": round(float(sil.mean()), 3),
            "pauses": pauses, "tail_db": round(tail_db, 1)}


def _rhythm_ok(r: dict) -> bool:
    return (r["silence_ratio"] <= _RHYTHM_MAX_SILENCE
            and r["pauses"] <= _RHYTHM_MAX_PAUSES
            and r["tail_db"] >= _RHYTHM_MIN_TAIL_DB)


def save_voice_auto(
    name: str,
    audio_path: str,
    prompt_text: str = "",
    t2s_weights: str | None = None,
    vits_weights: str | None = None,
    progress=None,
    style: str = "",
    language: str = "zh",
    source: str = "",                # 批次62: 素材来源声明透传
    consent: dict | None = None,  # 批次62: 声纹单独同意透传
):
    """A2: 长音频自动选段建档。

    音频 >15s 时: 均分扫 6 个 7s 段 → 各做零样本探测克隆 → ERes2Net 打分
    → 以最优段建档。短音频直接整段建档。

    progress: 可选回调 fn(msg: str) 用于 WebUI 进度展示。
    返回 (vdir, info_dict)。
    """
    import numpy as np
    import soundfile as sf

    def _log(msg):
        if progress:
            progress(msg)

    wav, sr = sf.read(str(audio_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    dur = len(wav) / sr

    if dur <= 15:
        _log(f"音频 {dur:.1f}s ≤15s, 直接整段建档")
        vdir = save_voice(name, audio_path, prompt_text, t2s_weights, vits_weights,
                          style=style, language=language,
                          source=source, consent=consent)
        return vdir, {"mode": "whole", "duration_s": round(dur, 1)}

    from adr.eval.speaker_sim import similarity
    from adr.models.gsv_engine import get_gsv_engine
    eng = get_gsv_engine()

    starts = np.linspace(2, dur - _PROBE_LEN_S - 2, _SWEEP_COUNT)
    # 批次83 (#17): 每轮扫描用独立临时目录 (旧固定 _sweep_tmp 被并发建档
    # 共享, 后到者会删掉别人正在用的 seg/clone 文件), 且无论成败都清理。
    tmp_dir = VOICES_DIR / f"_sweep_tmp_{os.getpid()}_{uuid.uuid4().hex}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        best = (-1.0, None)
        best_any = (-1.0, None)   # 全部被节奏过滤时的兜底
        for i, st in enumerate(starts):
            seg = wav[int(st * sr):int((st + _PROBE_LEN_S) * sr)]
            rhythm = _seg_rhythm(seg, sr)
            seg_path = tmp_dir / f"seg_{i}.wav"
            sf.write(str(seg_path), seg, sr)
            clone, osr = eng.synthesize(_PROBE_TEXT, str(seg_path))
            clone_path = tmp_dir / f"seg_{i}_clone.wav"
            sf.write(str(clone_path), clone, osr)
            sim = similarity(str(seg_path), str(clone_path))
            if sim > best_any[0]:
                best_any = (sim, seg_path)
            ok = _rhythm_ok(rhythm)
            _log(f"段{i + 1}/{_SWEEP_COUNT} @{st:.0f}s: 相似度 {sim:.3f} "
                 f"(静音{rhythm['silence_ratio']:.0%} 停顿{rhythm['pauses']} "
                 f"尾音{rhythm['tail_db']:+.0f}dB {'✓' if ok else '✗节奏'})")
            if ok and sim > best[0]:
                best = (sim, seg_path)

        if best[1] is None:
            best = best_any
            _log("所有段未过节奏过滤, 取相似度最高段兜底")
        sim, best_seg = best
        vdir = save_voice(name, str(best_seg), prompt_text, t2s_weights,
                          vits_weights, style=style, language=language,
                          source=source, consent=consent)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    _log(f"建档完成, 最优段相似度 {sim:.3f}")
    return vdir, {"mode": "auto-sweep", "best_sim": round(sim, 3),
                  "duration_s": round(dur, 1), "segments": _SWEEP_COUNT}
