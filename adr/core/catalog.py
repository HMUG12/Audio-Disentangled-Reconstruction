"""内置统一 catalog (M4-a / v1.3.2-plan.md §2.2)。

单一事实源: 模型与积木 (加速 / 功能 / 插件) 的 id、来源、校验哈希、依赖与落位路径。
构建期由 ``scripts/gen_runtime_manifest.py`` 与 ``adr/modules.toml`` 对账,
运行期供 ``doctor --modules`` 与后续积木管理使用。

纯标准库实现 (可被 scripts/ 下的门禁脚本按文件路径直接加载, 不牵连 torch)。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

CATALOG_PATH = Path(__file__).resolve().parents[1] / "catalog.json"
SCHEMA = 1
KINDS = ("accelerator", "model", "feature", "plugin")
PROVIDERS = ("official", "verified", "unknown")
# available: 已可下载安装; bootstrap: 现状由首启引导下载;
# planned: 已登记待打包 (M4-b/c); reserved: 硬件预留位 (未验证不宣称支持)
STATUSES = ("available", "bootstrap", "planned", "reserved")
DOWNLOAD_TYPES = ("zip", "files", "component")

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_ABS_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|/|\\\\)")
_USER_MARKERS = ("\\Users\\", "/Users/", "/home/")
_REQUIRED_KEYS = ("id", "kind", "title", "version", "provider", "status",
                  "requires", "platforms", "gates", "download", "install")


def load_catalog(path: str | Path | None = None) -> dict:
    p = Path(path) if path else CATALOG_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def _walk_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _walk_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk_strings(v)


def _is_abs_or_private(s: str) -> bool:
    return bool(_ABS_RE.match(s)) or any(m in s for m in _USER_MARKERS)


def _check_urls(urls, where: str, problems: list[str]) -> None:
    if isinstance(urls, dict):
        vals = [v for v in urls.values() if isinstance(v, str)]
        if not vals:
            problems.append(f"{where}: download.urls 为空")
        for v in vals:
            if not v.startswith("https://"):
                problems.append(f"{where}: download.urls 非 https: {v[:40]}")
    elif isinstance(urls, list):
        if not urls:
            problems.append(f"{where}: download.urls 为空")
        for v in urls:
            if not isinstance(v, str) or not v.startswith("https://"):
                problems.append(f"{where}: download.urls 非 https 条目: {str(v)[:40]}")
    else:
        problems.append(f"{where}: download.urls 类型应为 list/dict")


def validate_catalog(data: dict) -> list[str]:
    """校验 catalog 结构/一致性; 返回问题列表 (空 = 通过)。"""
    problems: list[str] = []
    if not isinstance(data, dict):
        return ["catalog 根节点不是 JSON 对象"]
    if data.get("schema") != SCHEMA:
        problems.append(f"catalog schema 应为 {SCHEMA}, 实际 {data.get('schema')!r}")
    items = data.get("items")
    if not isinstance(items, list) or not items:
        return problems + ["catalog items 缺失或为空"]

    ids = {it.get("id") for it in items if isinstance(it, dict)}
    seen: set[str] = set()
    for it in items:
        if not isinstance(it, dict):
            problems.append("catalog item 不是对象")
            continue
        iid = it.get("id")
        where = f"catalog[{iid!r}]"
        if not isinstance(iid, str) or not _ID_RE.match(iid):
            problems.append(f"{where}: id 非法 (需小写字母/数字/连字符)")
            continue
        if iid in seen:
            problems.append(f"{where}: id 重复")
        seen.add(iid)
        for k in _REQUIRED_KEYS:
            if k not in it:
                problems.append(f"{where}: 缺字段 {k}")
        if it.get("kind") not in KINDS:
            problems.append(f"{where}: kind 非法 {it.get('kind')!r}")
        if it.get("provider") not in PROVIDERS:
            problems.append(f"{where}: provider 非法 {it.get('provider')!r}")
        status = it.get("status")
        if status not in STATUSES:
            problems.append(f"{where}: status 非法 {status!r}")
        if not isinstance(it.get("title"), str) or not it["title"].strip():
            problems.append(f"{where}: title 为空")
        if not isinstance(it.get("version"), str) or not it["version"].strip():
            problems.append(f"{where}: version 为空")
        reqs = it.get("requires")
        if not isinstance(reqs, list) or not all(isinstance(r, str) for r in reqs):
            problems.append(f"{where}: requires 应为字符串列表")
        else:
            for r in reqs:
                if r not in ids:
                    problems.append(f"{where}: requires 指向不存在的 id {r!r}")
        plats = it.get("platforms")
        if not isinstance(plats, list) or not plats or not all(isinstance(p, str) for p in plats):
            problems.append(f"{where}: platforms 应为非空字符串列表")
        if not isinstance(it.get("gates"), dict):
            problems.append(f"{where}: gates 应为对象")

        # install.target 规则: model -> models/<id>, 其余 -> components/<id>/<version>
        inst = it.get("install")
        if not isinstance(inst, dict):
            problems.append(f"{where}: install 应为对象")
        else:
            target = inst.get("target")
            if not isinstance(target, str) or not target:
                problems.append(f"{where}: install.target 缺失")
            else:
                want = (f"models/{iid}" if it.get("kind") == "model"
                        else f"components/{iid}/{it.get('version')}")
                if target != want:
                    problems.append(f"{where}: install.target 应为 {want}, 实际 {target}")
            for k in ("legacy_path", "legacy_extract_to"):
                v = inst.get(k)
                if v is not None and (not isinstance(v, str) or not v):
                    problems.append(f"{where}: install.{k} 应为非空字符串")
                if isinstance(v, str) and (v.startswith("/") or ".." in v.split("/")):
                    problems.append(f"{where}: install.{k} 必须是相对安全路径")

        # download: 已可下载 (available/bootstrap) 必须带完整哈希与来源
        dl = it.get("download")
        if not isinstance(dl, dict):
            problems.append(f"{where}: download 应为对象")
        else:
            dtype = dl.get("type")
            if dtype not in DOWNLOAD_TYPES:
                problems.append(f"{where}: download.type 非法 {dtype!r}")
            if status in ("available", "bootstrap"):
                _check_urls(dl.get("urls"), where, problems)
                if dtype == "zip":
                    if not isinstance(dl.get("zip_name"), str) or not dl["zip_name"]:
                        problems.append(f"{where}: zip 包缺 zip_name")
                    if not _SHA_RE.match(str(dl.get("sha256", ""))):
                        problems.append(f"{where}: zip 包 sha256 缺失或格式非法")
                elif dtype == "files":
                    files = dl.get("files")
                    if not isinstance(files, dict) or not files:
                        problems.append(f"{where}: files 清单为空")
                    else:
                        for rel, sha in files.items():
                            if not _SHA_RE.match(str(sha)):
                                problems.append(f"{where}: files[{rel}] sha256 非法")
                elif dtype == "component":
                    if not _SHA_RE.match(str(dl.get("sha256", ""))):
                        problems.append(f"{where}: 组件包 sha256 缺失或格式非法")
            else:
                # planned/reserved: 若已填哈希则必须合法
                sha = dl.get("sha256")
                if sha not in (None, "") and not _SHA_RE.match(str(sha)):
                    problems.append(f"{where}: sha256 格式非法")
                files = dl.get("files")
                if isinstance(files, dict):
                    for rel, fsha in files.items():
                        if not _SHA_RE.match(str(fsha)):
                            problems.append(f"{where}: files[{rel}] sha256 非法")

        for s in _walk_strings(it):
            if _is_abs_or_private(s):
                problems.append(f"{where}: 含绝对路径/用户目录 {s[:60]}")
    return problems


def get_item(item_id: str, data: dict | None = None) -> dict | None:
    data = data if data is not None else load_catalog()
    for it in data.get("items", []):
        if it.get("id") == item_id:
            return it
    return None


def items(kind: str | None = None, data: dict | None = None) -> list[dict]:
    data = data if data is not None else load_catalog()
    out = list(data.get("items", []))
    if kind is not None:
        out = [it for it in out if it.get("kind") == kind]
    return out
