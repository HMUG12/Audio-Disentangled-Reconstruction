"""插件框架 v0 (v1.3.2-plan.md §6.4)。

插件 = 积木的一种 (``kind=plugin``)：只允许**声明式 JSON 资源 + 受限能力白名单**，
安装包内出现任何可执行/脚本文件一律拒绝。安装、卸载与第三方分级复用积木通道
(:mod:`adr.core.component_manager` + :mod:`adr._runtime_stack`)，启用状态单独
记录在 ``<数据目录>/plugins/enabled.json``，与加速栈 ``active.json`` 互不干扰。

纯标准库实现：服务进程走包导入，下载/安装 worker 按文件路径加载本模块
(不 import ``adr`` 包，避免拉起 torch)。
"""
from __future__ import annotations

import importlib.util
import json
import re
import zipfile
from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parents[1]
BUILTIN_DIR = _PACKAGE_DIR / "data" / "plugins"

PLUGIN_MANIFEST = "plugin.json"
COMPONENT_META = "component.json"
ENABLED_FILENAME = "enabled.json"
SCHEMA = 1
# 受限能力白名单：新增能力必须先在此登记并补资源内容校验，不允许插件自带代码。
CAPABILITIES = ("prompt_tags",)
MANIFEST_LIMIT = 1 << 20
RESOURCE_LIMIT = 4 << 20
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")

_STACK = None


def _stack():
    global _STACK
    if _STACK is None:
        if __name__.startswith("adr."):
            # 服务进程走包导入: 与 component_manager 共享同一 ComponentError 类
            from adr import _runtime_stack
            _STACK = _runtime_stack
        else:
            path = _PACKAGE_DIR / "_runtime_stack.py"
            spec = importlib.util.spec_from_file_location(
                "_adr_runtime_stack_for_plugins", path)
            mod = importlib.util.module_from_spec(spec)
            assert spec and spec.loader
            spec.loader.exec_module(mod)
            _STACK = mod
    return _STACK


def _safe_id(value: object) -> bool:
    s = str(value or "")
    return bool(s) and "/" not in s and "\\" not in s and ".." not in s \
        and s not in (".", "..")


def _safe_resource_path(value: object) -> bool:
    if not isinstance(value, str) or not value.startswith("resources/") \
            or not value.endswith(".json"):
        return False
    if "\\" in value or ":" in value:
        return False
    return all(part not in ("", ".", "..") for part in value.split("/"))


# ===== 清单与资源校验 =====

def validate_manifest(manifest) -> list[str]:
    """校验 plugin.json 结构 (不碰文件系统)；返回问题列表 (空 = 通过)。"""
    if not isinstance(manifest, dict):
        return ["plugin.json 不是对象"]
    problems: list[str] = []
    if manifest.get("schema") != SCHEMA:
        problems.append(f"schema 应为 {SCHEMA}")
    iid = manifest.get("id")
    if not isinstance(iid, str) or not _ID_RE.match(iid):
        problems.append("id 非法 (需小写字母/数字/连字符)")
    version = manifest.get("version")
    if not isinstance(version, str) or not _safe_id(version):
        problems.append("version 缺失或含非法路径字符")
    if not isinstance(manifest.get("title"), str) or not manifest["title"].strip():
        problems.append("title 不能为空")
    if "description" in manifest and not isinstance(manifest["description"], str):
        problems.append("description 应为字符串")
    caps = manifest.get("capabilities")
    if not isinstance(caps, list) or not caps or not all(isinstance(c, str) for c in caps):
        problems.append("capabilities 应为非空字符串列表")
    else:
        for cap in caps:
            if cap not in CAPABILITIES:
                problems.append(f"capabilities 含未授权能力: {cap!r}")
        if len(set(caps)) != len(caps):
            problems.append("capabilities 有重复项")
    resources = manifest.get("resources")
    if not isinstance(resources, list) or not resources:
        problems.append("resources 应为非空列表")
    else:
        seen_types: set[str] = set()
        for index, res in enumerate(resources):
            where = f"resources[{index}]"
            if not isinstance(res, dict):
                problems.append(f"{where}: 应为对象")
                continue
            rtype = res.get("type")
            if rtype not in CAPABILITIES:
                problems.append(f"{where}: type 不在能力白名单 {rtype!r}")
            elif isinstance(caps, list) and rtype not in caps:
                problems.append(f"{where}: type {rtype} 未在 capabilities 声明")
            if isinstance(rtype, str) and rtype in seen_types:
                problems.append(f"{where}: 同类资源重复 {rtype}")
            if isinstance(rtype, str):
                seen_types.add(rtype)
            if not _safe_resource_path(res.get("path")):
                problems.append(f"{where}: path 必须是 resources/ 下的 .json 相对路径")
    return problems


def validate_resource_data(rtype: str, data) -> list[str]:
    """按能力类型校验声明式资源内容。"""
    if rtype == "prompt_tags":
        if not isinstance(data, list) or not data:
            return ["prompt_tags 资源应为非空列表"]
        problems: list[str] = []
        seen: set[str] = set()
        for index, item in enumerate(data):
            where = f"prompt_tags[{index}]"
            if not isinstance(item, dict):
                problems.append(f"{where}: 应为对象")
                continue
            tid = item.get("id")
            if not isinstance(tid, str) or not _ID_RE.match(tid):
                problems.append(f"{where}: id 非法")
            elif tid in seen:
                problems.append(f"{where}: id 重复 {tid}")
            else:
                seen.add(tid)
            for key in ("zh", "en"):
                if not isinstance(item.get(key), str) or not item[key].strip():
                    problems.append(f"{where}: 缺少 {key}")
            tags = item.get("tags")
            if not isinstance(tags, list) or not tags or not all(
                    isinstance(t, str) and t.strip() for t in tags):
                problems.append(f"{where}: tags 应为非空字符串列表")
        return problems
    return [f"未知能力类型: {rtype}"]


def _read_json_file(path: Path, limit: int):
    try:
        if path.is_symlink() or path.stat().st_size > limit:
            return None, "文件为符号链接或超过大小上限"
        return json.loads(path.read_text(encoding="utf-8")), ""
    except (OSError, ValueError) as exc:
        return None, str(exc)


def validate_plugin_dir(plugin_dir: str | Path) -> tuple[dict | None, list[str]]:
    """校验已解压插件目录 (plugin.json + 全部声明资源)；返回 (manifest, 问题)。"""
    d = Path(plugin_dir)
    manifest, err = _read_json_file(d / PLUGIN_MANIFEST, MANIFEST_LIMIT)
    if manifest is None:
        return None, [f"无法读取 {PLUGIN_MANIFEST}: {err}"]
    problems = validate_manifest(manifest)
    if problems:
        return None, problems
    root = d.resolve()
    for res in manifest["resources"]:
        rel = res["path"]
        rp = d / rel
        try:
            rp.resolve().relative_to(root)
        except ValueError:
            problems.append(f"资源路径越界: {rel}")
            continue
        if rp.is_symlink() or not rp.is_file():
            problems.append(f"资源缺失: {rel}")
            continue
        data, err = _read_json_file(rp, RESOURCE_LIMIT)
        if data is None:
            problems.append(f"资源无法解析 {rel}: {err}")
            continue
        problems.extend(f"{rel}: {x}" for x in validate_resource_data(res["type"], data))
    if problems:
        return None, problems
    return manifest, []


# ===== 离线包检查 (安装前) =====

def inspect_plugin_package(package_path: str | Path) -> dict:
    """只读检查插件 .adrcomp：仅允许 component.json / plugin.json / resources/*.json。"""
    stack = _stack()
    path = Path(package_path)

    def _read_entry(zf: zipfile.ZipFile, name: str, limit: int):
        try:
            info = zf.getinfo(name)
        except KeyError:
            return None, f"缺少 {name}"
        if info.file_size > limit:
            return None, f"{name} 过大"
        try:
            return json.loads(zf.read(info).decode("utf-8")), ""
        except (OSError, ValueError) as exc:
            return None, f"{name} 无法解析: {exc}"

    try:
        with zipfile.ZipFile(path) as zf:
            names: set[str] = set()
            for info in zf.infolist():
                if info.is_dir():
                    continue
                norm = info.filename.replace("\\", "/")
                if norm.startswith("/") or ":" in norm or ".." in norm.split("/"):
                    raise stack.ComponentError(f"插件包含非法路径条目: {info.filename}")
                if norm in (COMPONENT_META, PLUGIN_MANIFEST):
                    names.add(norm)
                    continue
                if norm.startswith("resources/") and norm.endswith(".json"):
                    names.add(norm)
                    continue
                raise stack.ComponentError(
                    "插件包只允许声明式 JSON 资源 (component.json / plugin.json / "
                    f"resources/*.json)，发现不受支持条目: {info.filename}")
            meta, err = _read_entry(zf, COMPONENT_META, MANIFEST_LIMIT)
            if meta is None or not isinstance(meta, dict):
                raise stack.ComponentError(f"插件包缺少有效的 component.json: {err}")
            if meta.get("kind") != "plugin":
                raise stack.ComponentError("该包不是插件 (component.json kind 应为 plugin)")
            manifest, err = _read_entry(zf, PLUGIN_MANIFEST, MANIFEST_LIMIT)
            if manifest is None:
                raise stack.ComponentError(f"插件包缺少有效的 {PLUGIN_MANIFEST}: {err}")
            problems = validate_manifest(manifest)
            if not problems and (meta.get("id") != manifest.get("id")
                                 or meta.get("version") != manifest.get("version")):
                problems.append("plugin.json 与 component.json 的 id/version 不一致")
            if isinstance(manifest, dict):
                for res in manifest.get("resources") or []:
                    if not isinstance(res, dict) or not _safe_resource_path(res.get("path")):
                        continue
                    rel = res["path"]
                    if rel not in names:
                        problems.append(f"缺少资源文件: {rel}")
                        continue
                    data, err = _read_entry(zf, rel, RESOURCE_LIMIT)
                    if data is None:
                        problems.append(f"资源无法解析 {rel}: {err}")
                        continue
                    problems.extend(f"{rel}: {x}" for x in validate_resource_data(
                        str(res.get("type")), data))
            if problems:
                raise stack.ComponentError("插件清单校验失败: " + "；".join(problems[:4]))
            return {"meta": meta, "manifest": manifest}
    except zipfile.BadZipFile as exc:
        raise stack.ComponentError(f"插件包不是有效 zip: {exc}") from exc


# ===== 启用状态 (<数据目录>/plugins/enabled.json) =====

def _enabled_path(base: str | Path | None = None) -> Path:
    return _stack().layout_paths(base)["root"] / "plugins" / ENABLED_FILENAME


def _read_enabled(base: str | Path | None = None) -> list[dict]:
    p = _enabled_path(base)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = raw.get("enabled") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return []
    out: list[dict] = []
    for it in items:
        if isinstance(it, dict) and _safe_id(it.get("id")) and _safe_id(it.get("version")):
            out.append({"id": it["id"], "version": it["version"]})
    return out


def _write_enabled(entries: list[dict], base: str | Path | None = None) -> None:
    p = _enabled_path(base)
    p.parent.mkdir(parents=True, exist_ok=True)
    _stack()._write_json_atomic(p, {"schema": SCHEMA, "enabled": entries})


def _installed_plugin_dir(component_id: str, version: str,
                          base: str | Path | None = None) -> Path | None:
    stack = _stack()
    if not (_safe_id(component_id) and _safe_id(version)):
        return None
    cdir = stack.component_dir(component_id, version, base)
    meta = stack.read_component(cdir)
    if meta is None or meta.get("kind") != "plugin":
        return None
    return cdir


def enable_plugin(component_id: str, version: str,
                  base: str | Path | None = None) -> dict:
    """启用本地已安装插件；清单无效时拒绝并抛 ComponentError。"""
    stack = _stack()
    if not (_safe_id(component_id) and _safe_id(version)):
        raise stack.ComponentError("插件 id/version 非法")
    cdir = _installed_plugin_dir(component_id, version, base)
    if cdir is None:
        raise stack.ComponentError(f"插件未安装: {component_id} {version}")
    manifest, problems = validate_plugin_dir(cdir)
    if manifest is None:
        raise stack.ComponentError("插件清单无效，无法启用: " + "；".join(problems[:4]))
    entries = [e for e in _read_enabled(base) if e["id"] != component_id]
    entries.append({"id": component_id, "version": version})
    _write_enabled(entries, base)
    return {"id": component_id, "version": version, "enabled": True,
            "capabilities": list(manifest["capabilities"])}


def clear_enabled(component_id: str, version: str = "",
                  base: str | Path | None = None) -> bool:
    """移除启用记录 (卸载清理用，不抛错)；返回是否有变更。"""
    entries = _read_enabled(base)
    kept = [e for e in entries
            if not (e["id"] == component_id and (not version or e["version"] == version))]
    if len(kept) == len(entries):
        return False
    _write_enabled(kept, base)
    return True


def disable_plugin(component_id: str, version: str = "",
                   base: str | Path | None = None) -> dict:
    """停用插件；内置样例插件未安装同名本地包时不可停用。"""
    stack = _stack()
    if not _safe_id(component_id):
        raise stack.ComponentError("插件 id 非法")
    builtin = _builtin_records()
    if not version:
        builtin_hit = any(b["manifest"]["id"] == component_id for b in builtin)
        installed_hit = any(r.get("kind") == "plugin" and r.get("id") == component_id
                            for r in stack.list_components(base))
        if builtin_hit and not installed_hit:
            raise stack.ComponentError("内置样例插件默认启用，不可停用")
    else:
        builtin_same = any(b["manifest"]["id"] == component_id
                           and b["manifest"]["version"] == version for b in builtin)
        if builtin_same and _installed_plugin_dir(component_id, version, base) is None:
            raise stack.ComponentError("内置样例插件默认启用，不可停用")
    removed = clear_enabled(component_id, version, base)
    return {"id": component_id, "version": version, "removed": removed}


# ===== 列表 =====

def _builtin_records() -> list[dict]:
    out: list[dict] = []
    root = BUILTIN_DIR
    if not root.is_dir():
        return out
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        manifest, _ = validate_plugin_dir(d)
        if manifest is None:
            continue
        out.append({"manifest": manifest, "path": str(d)})
    return out


def _plugin_view(manifest: dict, *, origin: str, provider: str, enabled: bool,
                 read_only: bool, path: str, install_source: str = "") -> dict:
    resources: list[dict] = []
    for res in manifest.get("resources") or []:
        data = None
        try:
            data = json.loads((Path(path) / res["path"]).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        resources.append({"type": res["type"], "path": res["path"], "data": data})
    return {
        "id": manifest["id"], "version": manifest["version"], "kind": "plugin",
        "title": manifest.get("title") or manifest["id"],
        "description": manifest.get("description") or "",
        "provider": provider, "origin": origin, "install_source": install_source,
        "enabled": bool(enabled), "read_only": bool(read_only), "corrupted": False,
        "capabilities": list(manifest.get("capabilities") or []),
        "resources": resources, "path": path, "problems": [],
    }


def list_plugins(base: str | Path | None = None) -> list[dict]:
    """内置官方样例 + 本地已安装插件 (含启用状态、声明资源与损坏标记)。"""
    stack = _stack()
    enabled = {(e["id"], e["version"]) for e in _read_enabled(base)}
    by_key: dict[tuple[str, str], dict] = {}
    for b in _builtin_records():
        manifest = b["manifest"]
        key = (manifest["id"], manifest["version"])
        by_key[key] = _plugin_view(manifest, origin="builtin", provider="official",
                                   enabled=True, read_only=True, path=b["path"])
    for rec in stack.list_components(base):
        if rec.get("kind") != "plugin":
            continue
        cid, ver = str(rec.get("id") or ""), str(rec.get("version") or "")
        cdir = Path(rec["path"])
        manifest, problems = validate_plugin_dir(cdir)
        if manifest is None:
            by_key[(cid, ver)] = {
                "id": cid, "version": ver, "kind": "plugin",
                "title": rec.get("title") or cid, "description": "",
                "provider": rec.get("provider") or "unknown", "origin": "installed",
                "install_source": rec.get("source") or "", "enabled": False,
                "read_only": False, "corrupted": True, "capabilities": [],
                "resources": [], "path": str(cdir), "problems": problems[:4],
            }
            continue
        by_key[(manifest["id"], manifest["version"])] = _plugin_view(
            manifest, origin="installed",
            provider=str(rec.get("provider") or "unknown"),
            enabled=(manifest["id"], manifest["version"]) in enabled,
            read_only=False, path=str(cdir), install_source=rec.get("source") or "")
    return [by_key[k] for k in sorted(by_key)]


def enabled_plugins(base: str | Path | None = None) -> list[dict]:
    """当前启用且清单有效的插件视图 (供后续合成/前端消费声明式资源)。"""
    return [p for p in list_plugins(base) if p["enabled"] and not p["corrupted"]]
