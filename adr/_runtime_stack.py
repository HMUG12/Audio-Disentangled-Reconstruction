"""GPU 积木 (加速组件) 的独立双栈引导与本地组件存储 (M4-b)。

设计要点 (v1.3.2-plan.md §2.3 / §2.4):
- 基础包内是 CPU torch 栈, 永远可用; GPU 积木是**另一套完整 torch 栈**
  (含 CUDA DLL), 落在 ``<data>/components/<id>/<version>/``。
- 本模块**纯标准库、不 import adr 其他子模块/torch**: 由 ``adr/__init__.py``
  在 import torch 之前直接调用 ``apply_active_stack()``; 也被构建脚本与
  安装器辅助脚本按文件路径加载 (避免拉起 torch)。
- 同一时刻只生效一套加速栈; 组件损坏/缺失/记录异常一律静默回退 CPU 栈。
- 旧 GPU 整包升级: ``register_legacy_gpu()`` 把旧 ``runtime/python`` 整树
  移入数据目录并登记为 ``gpu-<channel>/0.0.0-legacy``, 不重新下载。
- 本地离线积木包 (.adrcomp, zip): ``install_local_package()`` 原子安装
  (先落 staging → 校验 → 改名), 失败自动清理 staging。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import uuid
import zipfile
from pathlib import Path, PurePosixPath

MODELS_DIRNAME = "models"
COMPONENTS_DIRNAME = "components"
ACTIVE_FILENAME = "active.json"
COMPONENT_META = "component.json"
INSTALL_META = "install.json"
LEGACY_VERSION = "0.0.0-legacy"
SCHEMA = 1

_APPLIED: dict[str, dict] = {}
_DLL_HANDLES: list = []  # os.add_dll_directory 句柄必须持有到进程退出


class ComponentError(RuntimeError):
    """组件包/登记/安装错误 (消息面向用户, 中文可读)。"""


def _is_windows() -> bool:
    return os.name == "nt"


def data_dir() -> Path:
    """数据目录, 与 ``adr.core.config.adr_data_dir`` 同序 (启动最早阶段无法
    import config — 会拉起 adr.core → torch)。优先级: ADR_DATA_DIR 环境变量
    > F:/ADR_data (Windows 历史约定, 存在即沿用) > 平台用户目录。
    """
    env = os.environ.get("ADR_DATA_DIR", "").strip()
    if env:
        return Path(env)
    if _is_windows():
        legacy = Path("F:/ADR_data")
        if legacy.is_dir():
            return legacy
        base = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
        return Path(base) / "ADR" / "data"
    return Path.home() / ".adr" / "data"


def layout_paths(base: str | Path | None = None) -> dict[str, Path]:
    root = Path(base) if base is not None else data_dir()
    return {
        "root": root,
        "models": root / MODELS_DIRNAME,
        "components": root / COMPONENTS_DIRNAME,
    }


def component_dir(component_id: str, version: str,
                  base: str | Path | None = None) -> Path:
    return layout_paths(base)["components"] / component_id / version


def _safe_id(value: object) -> bool:
    s = str(value or "")
    return bool(s) and "/" not in s and "\\" not in s and ".." not in s \
        and s not in (".", "..")


def _safe_rel(value: object) -> bool:
    if not isinstance(value, str) or not value:
        return False
    if value.startswith(("/", "\\")) or ":" in value:
        return False
    return ".." not in PurePosixPath(value.replace("\\", "/")).parts


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


# ===== 组件元数据 / 已安装列表 =====

def _validate_component_meta(meta: dict | None) -> list[str]:
    problems: list[str] = []
    if not isinstance(meta, dict):
        return ["component.json 不是对象"]
    if meta.get("schema") != SCHEMA:
        problems.append(f"schema 应为 {SCHEMA}")
    for key in ("id", "version", "kind", "title"):
        if not isinstance(meta.get(key), str) or not meta[key].strip():
            problems.append(f"缺字段 {key}")
    if problems:
        return problems
    if not _safe_id(meta["id"]) or not _safe_id(meta["version"]):
        problems.append("id/version 含非法路径字符")
    if meta["kind"] not in ("accelerator", "model", "feature", "plugin"):
        problems.append(f"kind 非法 {meta['kind']!r}")
    if meta["kind"] == "plugin":
        # 插件是声明式资源包, 不需要 site_packages 载荷
        sp_value = meta.get("site_packages")
        if sp_value not in (None, "") and not _safe_rel(sp_value):
            problems.append("site_packages 必须是组件内相对路径")
    elif not _safe_rel(meta.get("site_packages", "")):
        problems.append("site_packages 必须是组件内相对路径")
    dll_dirs = meta.get("dll_dirs", [])
    if not isinstance(dll_dirs, list) or not all(_safe_rel(d) for d in dll_dirs):
        problems.append("dll_dirs 必须是相对路径列表")
    return problems


def read_component(path: str | Path) -> dict | None:
    """读取组件目录下的 component.json 并校验 (无效返回 None)。"""
    d = Path(path)
    meta = _read_json(d / COMPONENT_META)
    if not meta or _validate_component_meta(meta):
        return None
    return meta


def list_components(base: str | Path | None = None) -> list[dict]:
    comp = layout_paths(base)["components"]
    out: list[dict] = []
    if not comp.is_dir():
        return out
    for id_dir in sorted(p for p in comp.iterdir() if p.is_dir()):
        if id_dir.name.startswith("."):
            continue
        for ver_dir in sorted(p for p in id_dir.iterdir() if p.is_dir()):
            meta = read_component(ver_dir)
            if meta is None:
                continue
            rec = dict(meta)
            rec["path"] = str(ver_dir)
            install_meta = _read_json(ver_dir / INSTALL_META) or {}
            if isinstance(install_meta.get("sha256"), str):
                rec["sha256"] = install_meta["sha256"]
            rec["source"] = install_meta.get("source") or meta.get("source") or "unknown"
            out.append(rec)
    return out


# ===== 激活状态 (active.json) =====

def _active_path(base: str | Path | None = None) -> Path:
    return layout_paths(base)["components"] / ACTIVE_FILENAME


def get_active(base: str | Path | None = None) -> dict | None:
    data = _read_json(_active_path(base))
    return data if isinstance(data, dict) else None


def activate_component(component_id: str, version: str,
                       base: str | Path | None = None) -> dict:
    """启用指定组件为当前加速栈 (重启引擎后生效)。失败抛 ComponentError。"""
    if not _safe_id(component_id) or not _safe_id(version):
        raise ComponentError("组件 id/version 非法")
    cdir = component_dir(component_id, version, base)
    meta = read_component(cdir)
    if meta is None:
        raise ComponentError(f"组件未安装或元数据损坏: {component_id} {version}")
    if meta["id"] != component_id or meta["version"] != version:
        raise ComponentError("组件元数据与目录不一致")
    if meta["kind"] == "plugin":
        raise ComponentError("插件不是加速栈，请在插件列表中启用/停用")
    sp = cdir / meta["site_packages"]
    if not sp.is_dir():
        raise ComponentError(f"组件载荷缺失: {sp}")
    if meta["kind"] == "accelerator" and not (sp / "torch").is_dir():
        raise ComponentError("加速组件缺少 torch 栈, 无法启用")
    record = {"schema": SCHEMA, "kind": meta["kind"],
              "id": component_id, "version": version}
    _write_json_atomic(_active_path(base), record)
    return record


def deactivate_component(base: str | Path | None = None) -> bool:
    """停用当前加速栈 (下次启动回 CPU 栈)。返回是否原本有激活项。"""
    p = _active_path(base)
    if not p.exists():
        return False
    try:
        p.unlink()
    except OSError:
        return False
    return True


def _dll_dirs_for(cdir: Path, meta: dict, sp: Path) -> list[Path]:
    dirs: list[Path] = []
    for rel in meta.get("dll_dirs", []):
        cand = cdir / rel
        if cand.is_dir():
            dirs.append(cand)
    extra = [sp / "torch" / "lib"]
    nv = sp / "nvidia"
    if nv.is_dir():
        extra.extend(sorted(nv.glob("*/bin")))
    for cand in extra:
        if cand.is_dir():
            dirs.append(cand)
    seen: set[str] = set()
    uniq: list[Path] = []
    for d in dirs:
        key = str(d.resolve()) if d.exists() else str(d)
        if key not in seen:
            seen.add(key)
            uniq.append(d)
    return uniq


def resolve_active(base: str | Path | None = None) -> dict:
    """解析当前应生效的加速栈 (不改 sys.path)。任何异常回退 CPU (enabled=False)。"""
    out = {"enabled": False, "id": "", "version": "", "kind": "",
           "component_dir": "", "site_packages": "", "dll_dirs": [],
           "reason": "no-active"}
    active = get_active(base)
    if active is None:
        if _active_path(base).exists():
            out["reason"] = "invalid-active-json"
        return out
    cid, ver = active.get("id"), active.get("version")
    if not (_safe_id(cid) and _safe_id(ver)):
        out["reason"] = "invalid-active-fields"
        return out
    cdir = component_dir(str(cid), str(ver), base)
    meta = read_component(cdir)
    if meta is None:
        out["reason"] = f"component-missing-or-invalid:{cid}:{ver}"
        return out
    if meta["id"] != cid or meta["version"] != ver:
        out["reason"] = "meta-mismatch"
        return out
    if meta["kind"] == "plugin":
        out["reason"] = "not-an-accelerator"
        return out
    sp = cdir / meta["site_packages"]
    if not sp.is_dir():
        out["reason"] = "site-packages-missing"
        return out
    if meta["kind"] == "accelerator" and not (sp / "torch").is_dir():
        out["reason"] = "torch-stack-missing"
        return out
    out.update({
        "enabled": True,
        "id": str(cid),
        "version": str(ver),
        "kind": meta["kind"],
        "component_dir": str(cdir),
        "site_packages": str(sp),
        "dll_dirs": [str(d) for d in _dll_dirs_for(cdir, meta, sp)],
        "reason": "",
    })
    return out


def apply_active_stack(base: str | Path | None = None) -> dict:
    """把已启用加速组件挂到 sys.path / DLL 搜索路径最前 (先于 import torch)。

    幂等; 任何失败都回退 CPU 栈 (信息写在返回值的 reason 里)。
    """
    key = str(Path(base)) if base is not None else "<default>"
    if key in _APPLIED:
        cached = dict(_APPLIED[key])
        cached["applied"] = bool(cached.get("enabled"))
        return cached
    info = resolve_active(base)
    if not info["enabled"]:
        info["applied"] = False
        _APPLIED[key] = info
        return info
    sp = info["site_packages"]
    try:
        while sp in sys.path:
            sys.path.remove(sp)
        sys.path.insert(0, sp)
        path_parts = os.environ.get("PATH", "").split(os.pathsep)
        for d in info["dll_dirs"]:
            if d not in path_parts:
                path_parts.insert(0, d)
            if _is_windows() and hasattr(os, "add_dll_directory"):
                try:
                    _DLL_HANDLES.append(os.add_dll_directory(d))
                except OSError:
                    pass
        os.environ["PATH"] = os.pathsep.join(path_parts)
        info["applied"] = True
    except Exception as exc:  # noqa: BLE001 - 引导失败必须静默回退 CPU
        info = {**info, "enabled": False, "applied": False,
                "reason": f"apply-failed:{type(exc).__name__}: {exc}"}
    _APPLIED[key] = info
    return info


# ===== 旧 GPU 整包登记复用 (不重下) =====

def legacy_gpu_id(runtime_root: str | Path) -> str | None:
    """旧 GPU runtime 树 → 积木 id (gpu-cu130 / gpu-cu126); 非 GPU 返回 None。"""
    root = Path(runtime_root)
    vf = root / "BUILD_VARIANT.txt"
    if not vf.is_file():
        return None
    try:
        tag = vf.read_text(encoding="utf-8", errors="replace").strip().lower()
    except OSError:
        return None
    if not tag.startswith("gpu"):
        return None
    channel = ""
    cf = root / "CUDA_CHANNEL.txt"
    if cf.is_file():
        try:
            channel = cf.read_text(encoding="utf-8", errors="replace").strip().lower()
        except OSError:
            channel = ""
    if not channel:
        channel = "cu126" if "cu126" in tag else "cu130"
    if not channel.startswith("cu"):
        channel = "cu130" if channel != "cu126" else "cu126"
    return f"gpu-{channel}"


def _find_site_packages(python_root: Path) -> Path | None:
    cand = python_root / "Lib" / "site-packages"
    if cand.is_dir():
        return cand
    for sp in sorted(python_root.glob("lib/python*/site-packages")):
        if sp.is_dir():
            return sp
    return None


def register_legacy_gpu(runtime_root: str | Path,
                        base: str | Path | None = None,
                        move: bool = True,
                        activate: bool = True) -> dict:
    """把旧 GPU 整包的 runtime/python 登记为已装 GPU 积木 (整树移入数据目录)。

    - 非 GPU runtime (无 BUILD_VARIANT 或 cpu) 返回 registered=False;
    - 已登记过 (幂等) 返回 already=True, 必要时补写 active;
    - move=False 保留旧树 (测试/只读探测用, 但 active 仍指向组件目录, 仅当
      移入后才生效 — move=False 且未移入时抛 ComponentError)。
    """
    root = Path(runtime_root)
    gid = legacy_gpu_id(root)
    if gid is None:
        reason = "no-variant" if not (root / "BUILD_VARIANT.txt").is_file() else "not-gpu"
        return {"registered": False, "already": False, "reason": reason,
                "id": "", "version": "", "component_dir": "",
                "site_packages": "", "active": False}
    cdir = component_dir(gid, LEGACY_VERSION, base)
    if (cdir / COMPONENT_META).is_file():
        meta = read_component(cdir)
        if meta is None or not (cdir / meta["site_packages"]).is_dir():
            raise ComponentError(f"已登记组件损坏: {cdir}")
        if activate:
            _write_json_atomic(_active_path(base), {
                "schema": SCHEMA, "kind": "accelerator",
                "id": gid, "version": LEGACY_VERSION})
        return {"registered": True, "already": True, "reason": "",
                "id": gid, "version": LEGACY_VERSION,
                "component_dir": str(cdir),
                "site_packages": str(cdir / meta["site_packages"]),
                "active": activate, "torch_variant": meta.get("torch_variant", "")}

    python_root = root / "python"
    source_sp = _find_site_packages(python_root)
    if source_sp is None or not (source_sp / "torch").is_dir():
        raise ComponentError(f"旧 GPU runtime 缺少 torch 栈: {python_root}")
    rel_sp = (PurePosixPath("python")
              / source_sp.relative_to(python_root).as_posix()).as_posix()
    dest_sp = cdir / rel_sp

    if not move:
        raise ComponentError("register_legacy_gpu 需要 move=True 将旧 python 树移入数据目录")
    if cdir.exists():
        raise ComponentError(f"组件目录已存在但无有效元数据: {cdir}")
    channel = gid.split("-", 1)[1] if "-" in gid else "cu130"
    tmp_cdir = cdir.with_name(cdir.name + f".tmp-{uuid.uuid4().hex[:8]}")
    tmp_cdir.mkdir(parents=True, exist_ok=False)
    try:
        shutil.move(str(python_root), str(tmp_cdir / "python"))
        meta = {
            "schema": SCHEMA,
            "id": gid,
            "kind": "accelerator",
            "title": "旧 GPU 整包登记复用",
            "version": LEGACY_VERSION,
            "provider": "official",
            "torch_variant": channel,
            "site_packages": rel_sp,
            "dll_dirs": [],
            "source": "legacy-gpu-tree",
        }
        _write_json_atomic(tmp_cdir / COMPONENT_META, meta)
        _write_json_atomic(tmp_cdir / INSTALL_META, {
            "schema": SCHEMA, "id": gid, "version": LEGACY_VERSION,
            "sha256": "", "source": "legacy-gpu-tree"})
        moved_sp = tmp_cdir / rel_sp
        if not (moved_sp / "torch").is_dir():
            raise ComponentError("移入后未找到 torch 栈")
        cdir.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp_cdir, cdir)
    except Exception:
        # 失败时尽量把旧 python 树挪回原位, 不破坏用户旧安装
        try:
            if (tmp_cdir / "python").exists() and not python_root.exists():
                shutil.move(str(tmp_cdir / "python"), str(python_root))
        except OSError:
            pass
        shutil.rmtree(tmp_cdir, ignore_errors=True)
        raise
    if activate:
        _write_json_atomic(_active_path(base), {
            "schema": SCHEMA, "kind": "accelerator",
            "id": gid, "version": LEGACY_VERSION})
    return {"registered": True, "already": False, "reason": "",
            "id": gid, "version": LEGACY_VERSION,
            "component_dir": str(cdir),
            "site_packages": str(dest_sp),
            "active": activate, "torch_variant": channel}


# ===== 本地离线积木包安装 (.adrcomp zip) =====

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract_zip(zf: zipfile.ZipFile, dest: Path) -> None:
    """拒绝绝对路径/.. 穿越/符号链接条目后解压。"""
    dest_resolved = dest.resolve()
    for info in zf.infolist():
        name = info.filename.replace("\\", "/")
        if not name or name.startswith("/") or ":" in name:
            raise ComponentError(f"组件包含非法路径: {info.filename!r}")
        parts = PurePosixPath(name).parts
        if any(p == ".." for p in parts):
            raise ComponentError(f"组件包含路径穿越: {info.filename!r}")
        mode = (info.external_attr >> 16) & 0xFFFF
        if mode and (mode & 0o170000) == 0o120000:
            raise ComponentError(f"组件包含符号链接: {info.filename!r}")
        target = (dest_resolved / name).resolve()
        if dest_resolved != target and dest_resolved not in target.parents:
            raise ComponentError(f"组件包路径越界: {info.filename!r}")
        if info.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info, "r") as src, open(target, "wb") as out:
            shutil.copyfileobj(src, out, 1024 * 1024)


def install_local_package(package_path: str | Path,
                          base: str | Path | None = None,
                          expected_sha256: str | None = None,
                          activate: bool = False) -> dict:
    """从本地 .adrcomp (zip) 原子安装组件到数据目录。

    流程: 计算/校验外层 sha256 → 解压到 components/.staging-* → 校验
    component.json 与载荷 → 原子改名到 components/<id>/<version>/。
    任何失败清理 staging 并抛 ComponentError。
    """
    pkg = Path(package_path)
    if not pkg.is_file():
        raise ComponentError(f"组件包不存在: {pkg}")
    sha = _sha256_file(pkg)
    if expected_sha256 and sha.lower() != expected_sha256.strip().lower():
        raise ComponentError("组件包 sha256 与预期不一致, 已拒绝安装")

    comp_root = layout_paths(base)["components"]
    comp_root.mkdir(parents=True, exist_ok=True)
    stage = comp_root / f".staging-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    try:
        try:
            with zipfile.ZipFile(pkg) as zf:
                _safe_extract_zip(zf, stage)
        except zipfile.BadZipFile as exc:
            raise ComponentError(f"组件包不是有效 zip: {exc}") from exc
        meta = read_component(stage)
        if meta is None:
            raise ComponentError("组件包缺少有效的 component.json")
        cdir = component_dir(meta["id"], meta["version"], base)
        if cdir.exists():
            raise ComponentError(f"组件已安装: {meta['id']} {meta['version']}")
        if meta["kind"] == "plugin":
            if not (stage / "plugin.json").is_file():
                raise ComponentError("插件包缺少 plugin.json 清单")
        else:
            sp = stage / meta["site_packages"]
            if not sp.is_dir():
                raise ComponentError("组件包缺少声明的 site_packages 载荷")
            if meta["kind"] == "accelerator" and not (sp / "torch").is_dir():
                raise ComponentError("加速组件包缺少 torch 栈")
        _write_json_atomic(stage / INSTALL_META, {
            "schema": SCHEMA, "id": meta["id"], "version": meta["version"],
            "sha256": sha, "size": pkg.stat().st_size, "source": "local-package"})
        cdir.parent.mkdir(parents=True, exist_ok=True)
        os.replace(stage, cdir)
    except ComponentError:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    except Exception as exc:  # 统一转用户可读错误并清理残留
        shutil.rmtree(stage, ignore_errors=True)
        raise ComponentError(f"组件安装失败: {type(exc).__name__}: {exc}") from exc

    rec = dict(meta)
    rec.update({"path": str(cdir), "sha256": sha, "source": "local-package",
                "active": False})
    if activate and meta["kind"] != "plugin":
        activate_component(meta["id"], meta["version"], base)
        rec["active"] = True
    return rec


def uninstall_component(component_id: str, version: str,
                        base: str | Path | None = None) -> bool:
    """卸载组件 (若为当前激活项则自动回 CPU); 目录不存在返回 False。"""
    if not _safe_id(component_id) or not _safe_id(version):
        raise ComponentError("组件 id/version 非法")
    active = get_active(base)
    if active and active.get("id") == component_id and active.get("version") == version:
        deactivate_component(base)
    cdir = component_dir(component_id, version, base)
    if not cdir.is_dir():
        return False
    shutil.rmtree(cdir)
    parent = cdir.parent
    try:
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
    except OSError:
        pass
    return True
