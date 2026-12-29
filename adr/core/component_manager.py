"""积木管理业务层 (M4-c / v1.3.2-plan.md §2.2、§2.3、§2.6)。

- catalog 是条目、下载地址、哈希与硬件门禁的唯一事实源；
- 安装复用 :mod:`adr._runtime_stack` 的 staging + 原子改名，切换失败恢复上一套栈；
- 下载复用 :mod:`adr.core.downloader`，网络中断保留分块供下次续传；
- 官方积木强制 Ed25519 验签，``unknown`` 来源必须显式确认。

本模块被服务进程正常导入，也被独立下载 worker 按文件路径加载。后一种场景
不能 import ``adr`` 包 (会连带拉起 torch)，因此 sibling 模块按文件路径加载。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import threading
import zipfile
from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_PUBLIC_KEY_HEX = (
    "a7afe6393380f2efd5606d70035c87ba06df3cb11e68b77fc2cfcc2e3117c965"
)
_COMPONENT_META_LIMIT = 1 << 20
_ARCH_RE = re.compile(r"^sm_(\d+)$")


_MODULE_CACHE: dict[str, object] = {}


def _sibling(name: str):
    """服务内走包导入；独立 worker 直接读文件，避免 import adr → torch。"""
    if name in _MODULE_CACHE:
        return _MODULE_CACHE[name]
    if __name__.startswith("adr."):
        mod = __import__(f"adr.core.{name}", fromlist=["*"])
    else:
        path = Path(__file__).resolve().with_name(f"{name}.py")
        spec = importlib.util.spec_from_file_location(f"_adr_core_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
    _MODULE_CACHE[name] = mod
    return mod


def _stack():
    if __name__.startswith("adr."):
        from adr import _runtime_stack
        return _runtime_stack
    path = _PACKAGE_DIR / "_runtime_stack.py"
    spec = importlib.util.spec_from_file_location("_adr_runtime_stack", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _catalog():
    return _sibling("catalog")


def _downloader():
    return _sibling("downloader")


def _plugins():
    return _sibling("plugins")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tree_size(path: Path) -> int:
    total = 0
    try:
        for p in path.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _urls(item: dict) -> list[str]:
    raw = (item.get("download") or {}).get("urls") or {}
    values = raw.values() if isinstance(raw, dict) else raw
    return [str(u) for u in values if str(u).startswith("https://")]


def _cc_value(text: str) -> int | None:
    m = _ARCH_RE.match(str(text or "").strip().lower())
    if not m:
        return None
    digits = m.group(1)
    if len(digits) < 2:
        return int(digits) * 10
    return int(digits[:-1]) * 10 + int(digits[-1])


def _cc_number(text: str) -> int | None:
    try:
        major, minor = str(text).split(".", 1)
        return int(major) * 10 + int(minor)
    except (TypeError, ValueError):
        return None


def hardware_probe() -> dict:
    """只读探测 NVIDIA 显卡；驱动不可达时给出 CPU 回退，不 import torch。"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"vendor": "none", "devices": [], "source": "none",
                "reason": "未检测到 NVIDIA 驱动工具 (nvidia-smi)，当前使用 CPU 栈"}
    cmd = [exe, "--query-gpu=index,name,compute_cap,memory.total,driver_version",
           "--format=csv,noheader,nounits"]
    kwargs = {"creationflags": 0x08000000} if os.name == "nt" else {}
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5,
                              encoding="utf-8", errors="replace", check=False,
                              **kwargs)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"vendor": "none", "devices": [], "source": "nvidia-smi",
                "reason": f"显卡探测失败，当前使用 CPU 栈: {exc}"}
    devices: list[dict] = []
    for line in (proc.stdout or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            index = int(parts[0])
        except ValueError:
            continue
        cc = parts[2] if parts[2].count(".") == 1 else ""
        vram_gb = 0.0
        if len(parts) > 3 and parts[3]:
            try:
                vram_gb = round(float(parts[3]) * 1048576 / 1e9, 1)
            except ValueError:
                pass
        devices.append({"index": index, "name": parts[1], "cc": cc,
                        "vram_gb": vram_gb,
                        "driver": parts[4] if len(parts) > 4 else ""})
    if not devices:
        return {"vendor": "none", "devices": [], "source": "nvidia-smi",
                "reason": "未检测到可用 NVIDIA 显卡，当前使用 CPU 栈"}
    return {"vendor": "nvidia", "devices": devices, "source": "nvidia-smi",
            "reason": ""}


def recommend_accelerator(hardware: dict, catalog_items: list[dict]) -> dict:
    """按显卡算力与 catalog gates.min_arch 推荐，不在代码另写产品映射。"""
    if hardware.get("vendor") != "nvidia" or not hardware.get("devices"):
        return {"id": "", "reason": hardware.get("reason") or "未检测到 NVIDIA 显卡",
                "device": None}
    device = hardware["devices"][0]
    cc = _cc_number(device.get("cc", ""))
    if cc is None:
        return {"id": "", "reason": "无法读取显卡算力，暂不推荐加速积木",
                "device": device}
    candidates: list[tuple[int, dict]] = []
    for item in catalog_items:
        if item.get("kind") != "accelerator" or item.get("vendor") != "nvidia":
            continue
        if item.get("status") not in ("available", "planned"):
            continue
        minimum = _cc_value((item.get("gates") or {}).get("min_arch", ""))
        if minimum is not None and cc >= minimum:
            candidates.append((minimum, item))
    if not candidates:
        return {"id": "", "device": device,
                "reason": f"{device['name']} (算力 {device['cc']}) 低于现有积木最低要求，"
                          "请继续使用 CPU 栈"}
    # 同时满足时选 min_arch 更高者 (如 sm_86 选 cu130 而非老卡 cu126)。
    minimum, item = max(candidates, key=lambda pair: pair[0])
    return {"id": item["id"], "device": device, "min_arch": f"sm_{minimum}",
            "reason": f"检测到 {device['name']} (算力 {device['cc']})，推荐 {item['title']}"}


def _component_state(item: dict, installed: list[dict], active: dict | None,
                     resolved: dict, enabled_plugins: set[tuple[str, str]] | None = None) -> dict:
    records = sorted((r for r in installed if r.get("id") == item.get("id")),
                     key=lambda r: str(r.get("version") or ""))
    active_id = str((active or {}).get("id") or "")
    active_version = str((active or {}).get("version") or "")
    is_plugin = item.get("kind") == "plugin"
    if is_plugin:
        is_active = any((item.get("id"), r.get("version")) in (enabled_plugins or set())
                        for r in records)
        effective = is_active
        corrupted = False
        restart_required = False
    else:
        is_active = item.get("id") == active_id and any(
            r.get("version") == active_version for r in records)
        effective = bool(resolved.get("enabled") and resolved.get("id") == item.get("id"))
        corrupted = bool(is_active and not effective)
        restart_required = corrupted
    download = item.get("download") or {}
    out = {k: item.get(k) for k in
           ("id", "kind", "title", "version", "provider", "status", "vendor",
            "requires", "platforms", "gates")}
    out.update({
        "installed": bool(records),
        "active": is_active,
        "effective": effective,
        "corrupted": corrupted,
        "restart_required": restart_required,
        "installed_versions": [{
            "version": r.get("version"), "path": r.get("path"),
            "source": r.get("source"), "sha256": r.get("sha256", ""),
            "size_bytes": _tree_size(Path(r["path"])) if r.get("path") else 0,
        } for r in records],
        "download_ready": bool(item.get("status") == "available"
                               and download.get("type") == "component"
                               and download.get("sha256") and _urls(item)),
        "download_size": int(download.get("size") or 0),
        "size_installed": int(item.get("size_installed") or 0),
        "installable": item.get("status") == "available",
        "reserved": item.get("status") == "reserved",
    })
    return out


def status_report(base: str | Path | None = None) -> dict:
    """积木列表 + 当前栈 + 硬件推荐 (API 与测试共用的数据口径)。"""
    stack = _stack()
    data = _catalog().load_catalog()
    items = list(data.get("items") or [])
    installed = stack.list_components(base)
    active = stack.get_active(base)
    resolved = stack.resolve_active(base)
    known_ids = {it.get("id") for it in items}
    for rec in installed:
        if rec.get("id") in known_ids:
            continue
        items.append({"id": rec.get("id"), "kind": rec.get("kind"),
                      "title": rec.get("title"), "version": rec.get("version"),
                      "provider": rec.get("provider") or "unknown",
                      "status": "local", "vendor": "", "requires": [],
                      "platforms": [], "gates": {}, "download": {}})
    hardware = hardware_probe()
    recommendation = recommend_accelerator(hardware, items)
    try:
        enabled_pairs = {(p["id"], p["version"])
                         for p in _plugins().enabled_plugins(base)}
    except Exception:
        enabled_pairs = set()
    return {
        "schema": 1,
        "data_dir": str(stack.data_dir() if base is None else Path(base)),
        "items": [_component_state(it, installed, active, resolved, enabled_pairs)
                  for it in items],
        "active": active or {},
        "resolved": resolved,
        "hardware": hardware,
        "recommendation": recommendation,
    }


def signing_payload(meta: dict, package_sha256: str) -> bytes:
    """官方积木待签名字节；与发布签名工具/测试共用，字段逐行稳定。"""
    return "\n".join([
        "adr-component-v1",
        str(meta.get("id") or ""),
        str(meta.get("version") or ""),
        str(meta.get("kind") or ""),
        str(package_sha256 or "").lower(),
        "",
    ]).encode("utf-8")


def verify_official_signature(meta: dict, package_sha256: str,
                              pubkey_hex: str | None = None) -> bool:
    """Ed25519 验签；缺签名、缺依赖、格式错误一律 False。"""
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        signature = str(meta.get("signature") or "").strip()
        if not signature:
            return False
        pub = Ed25519PublicKey.from_public_bytes(
            bytes.fromhex(pubkey_hex or OFFICIAL_PUBLIC_KEY_HEX))
        pub.verify(bytes.fromhex(signature), signing_payload(meta, package_sha256))
        return True
    except Exception:
        return False


def inspect_package(package_path: str | Path) -> dict:
    """只读 zip 内 component.json，供安装前分级与确认。"""
    path = Path(package_path)
    try:
        with zipfile.ZipFile(path) as zf:
            info = zf.getinfo("component.json")
            if info.file_size > _COMPONENT_META_LIMIT:
                raise ValueError("component.json 过大")
            meta = json.loads(zf.read(info).decode("utf-8"))
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        raise _stack().ComponentError(f"无法读取积木元数据: {exc}") from exc
    if not isinstance(meta, dict):
        raise _stack().ComponentError("component.json 不是对象")
    return meta


def install_package(package_path: str | Path, base: str | Path | None = None,
                    *, expected_sha256: str | None = None,
                    allow_unknown: bool = False, activate: bool = False,
                    catalog_item: dict | None = None) -> dict:
    """验哈希/签名后原子安装本地包；未知来源未确认时拒绝。"""
    stack = _stack()
    path = Path(package_path)
    if not path.is_file():
        raise stack.ComponentError(f"积木包不存在: {path}")
    actual_sha = _sha256_file(path)
    if expected_sha256 and actual_sha.lower() != expected_sha256.strip().lower():
        raise stack.ComponentError("积木包 sha256 与 catalog 不一致，已拒绝安装")
    meta = inspect_package(path)
    is_plugin = meta.get("kind") == "plugin"
    if is_plugin:
        # 插件只允许声明式资源; 安装前在服务端先做全量清单校验
        _plugins().inspect_plugin_package(path)
    if catalog_item is not None:
        for key in ("id", "version", "kind"):
            if meta.get(key) != catalog_item.get(key):
                raise stack.ComponentError(f"积木包 {key} 与 catalog 不一致，已拒绝安装")
    provider = str(meta.get("provider") or "unknown")
    if catalog_item is not None:
        provider = str(catalog_item.get("provider") or provider)
    if provider not in ("official", "verified", "unknown"):
        provider = "unknown"
    signature = str(meta.get("signature") or "")
    if catalog_item is not None and catalog_item.get("signature"):
        signature = str(catalog_item["signature"])
    if not signature:
        # 离线包: 签名在旁车 .meta.json (签名覆盖包字节 sha256, 不能塞回包内)
        try:
            sidecar = json.loads(
                path.with_name(path.name + ".meta.json").read_text(encoding="utf-8"))
            signature = str(sidecar.get("signature") or "")
        except (OSError, ValueError):
            signature = ""
    signature_ok = False
    if provider == "official":
        signature_ok = verify_official_signature({**meta, "signature": signature},
                                                 actual_sha)
        if not signature_ok:
            raise stack.ComponentError("官方积木 Ed25519 验签失败或缺少签名，已拒绝安装")
    elif provider == "unknown" and not allow_unknown:
        raise stack.ComponentError("该积木来源未知，需明确确认风险后才能安装")
    rec = stack.install_local_package(path, base, expected_sha256=actual_sha,
                                      activate=False)
    rec.update({"provider": provider, "signature_verified": signature_ok,
                "restart_required": False})
    if is_plugin:
        # 插件启用状态独立记录 (enabled.json), 不进加速栈 active.json
        enabled = False
        if activate:
            _plugins().enable_plugin(rec["id"], rec["version"], base)
            enabled = True
        rec.update({"active": False, "enabled": enabled, "restart_required": False})
        return rec
    if activate:
        activation = activate_with_rollback(rec["id"], rec["version"], base)
        rec.update({"active": True, "resolved": activation,
                    "restart_required": True})
    return rec


def activate_with_rollback(component_id: str, version: str,
                           base: str | Path | None = None) -> dict:
    """原子切换激活项并复核；新栈无效时恢复上一项，再不行回 CPU。"""
    stack = _stack()
    meta = stack.read_component(
        stack.component_dir(str(component_id), str(version), base))
    if meta is not None and meta.get("kind") == "plugin":
        raise stack.ComponentError("插件不是加速栈，请在插件列表中启用/停用")
    previous = stack.get_active(base)
    try:
        stack.activate_component(component_id, version, base)
        resolved = stack.resolve_active(base)
        if not resolved.get("enabled") or resolved.get("id") != component_id \
                or resolved.get("version") != version:
            raise stack.ComponentError(
                f"积木启用后校验失败: {resolved.get('reason') or '未知原因'}")
        resolved["restart_required"] = True
        return resolved
    except Exception:
        if previous and previous.get("id") and previous.get("version"):
            try:
                stack.activate_component(str(previous["id"]), str(previous["version"]), base)
                if stack.resolve_active(base).get("enabled"):
                    pass
                else:
                    stack.deactivate_component(base)
            except Exception:
                stack.deactivate_component(base)
        else:
            stack.deactivate_component(base)
        raise


def install_download(item_id: str, base: str | Path | None = None, *,
                     activate: bool = True, allow_unknown: bool = False,
                     threads: int = 4, progress=None,
                     cancel: threading.Event | None = None) -> dict:
    """从内置 catalog 下载并安装；网络失败保留分块，安装成功清理包体。"""
    stack = _stack()
    item = _catalog().get_item(item_id)
    if item is None:
        raise stack.ComponentError(f"catalog 中不存在积木: {item_id}")
    download = item.get("download") or {}
    if item.get("status") != "available" or download.get("type") != "component":
        raise stack.ComponentError(f"积木尚未发布下载: {item_id} ({item.get('status')})")
    sha = str(download.get("sha256") or "").strip().lower()
    urls = _urls(item)
    if not sha or not urls:
        raise stack.ComponentError(f"积木下载清单不完整: {item_id}")
    root = Path(base) if base is not None else stack.data_dir()
    dest = root / "downloads" / "components" / f"{item_id}-{item['version']}.adrcomp"
    errors: list[str] = []
    for index, url in enumerate(urls):
        try:
            _downloader().download(url, dest, sha256=sha, threads=threads,
                                   progress=progress, cancel=cancel)
            break
        except _downloader().DownloadCancelled:
            raise
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            if progress:
                progress({"phase": "source-retry", "message": str(exc),
                          "source_index": index})
    else:
        # 保留续传用的 .parts 分块，但组装出来且哈希不符的成品不留下。
        try:
            if dest.exists() and _sha256_file(dest).lower() != sha:
                dest.unlink(missing_ok=True)
        except OSError:
            pass
        raise stack.ComponentError("所有下载源均失败 (已保留续传分块): "
                                   + "；".join(errors[-3:]))
    try:
        rec = install_package(dest, base, expected_sha256=sha,
                              allow_unknown=allow_unknown, activate=activate,
                              catalog_item=item)
    except Exception:
        # 哈希虽对但签名/元数据不符的包不可继续使用，避免每次重复踩雷。
        for suffix in ("", ".part"):
            try:
                dest.with_name(dest.name + suffix).unlink(missing_ok=True)
            except OSError:
                pass
        raise
    for suffix in ("", ".part", ".assemble.tmp"):
        try:
            dest.with_name(dest.name + suffix).unlink(missing_ok=True)
        except OSError:
            pass
    shutil.rmtree(dest.with_name(dest.name + ".parts"), ignore_errors=True)
    rec["source"] = "catalog"
    return rec


def uninstall(component_id: str, version: str,
              base: str | Path | None = None) -> dict:
    """卸载并返回回退后的栈状态；激活项被删时自动回 CPU。"""
    stack = _stack()
    meta = stack.read_component(
        stack.component_dir(str(component_id), str(version), base))
    removed = stack.uninstall_component(component_id, version, base)
    if not removed:
        raise stack.ComponentError(f"积木未安装: {component_id} {version}")
    resolved = stack.resolve_active(base)
    if meta is not None and meta.get("kind") == "plugin":
        _plugins().clear_enabled(component_id, version, base)
        resolved.update({"removed": True, "id": component_id, "version": version,
                         "kind": "plugin", "restart_required": False})
        return resolved
    resolved.update({"removed": True, "id": component_id, "version": version,
                     "restart_required": True})
    return resolved
