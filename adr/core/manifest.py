"""runtime.manifest.json 结构校验 (M4-a / runtime-and-module-spec.md §3)。

清单由构建脚本 (``scripts/gen_runtime_manifest.py``) 生成, 由
``scripts/check_runtime.py`` 与 ``doctor --modules`` 校验。
纯标准库实现, 可被 scripts 按文件路径直接加载。
"""
from __future__ import annotations

import re

SCHEMA = 1
PROFILES = ("desktop-cpu", "desktop-gpu", "docker-cpu", "docker-cuda", "dev")
TORCH_VARIANTS = ("cpu", "cu126", "cu128", "cu130")
ASSET_DELIVERIES = ("bundled", "bootstrap", "path")
ALLOWED_FIELDS = frozenset((
    "schema", "profile", "adr_version", "python", "torch", "requirements",
    "gsv_commit", "modules", "assets", "size_budget_gb", "allowed_drift",
))
REQUIRED_FIELDS = ("schema", "profile", "adr_version", "python", "torch",
                   "requirements", "gsv_commit", "modules", "assets",
                   "size_budget_gb")

_SHA_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_ABS_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|/|\\\\)")
_USER_MARKERS = ("\\Users\\", "/Users/", "/home/")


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


def _check_keys(d: dict, allowed: tuple[str, ...], where: str,
                problems: list[str]) -> None:
    extra = sorted(set(d) - set(allowed))
    if extra:
        problems.append(f"{where}: 未知字段 {extra}")


def validate_runtime_manifest(
    data: dict,
    expected_modules: list[str] | None = None,
    adr_version: str | None = None,
) -> list[str]:
    """校验 runtime.manifest.json; 返回问题列表 (空 = 通过)。"""
    problems: list[str] = []
    if not isinstance(data, dict):
        return ["runtime.manifest.json 根节点不是对象"]
    for k in REQUIRED_FIELDS:
        if k not in data:
            problems.append(f"缺字段 {k}")
    _check_keys(data, tuple(ALLOWED_FIELDS), "runtime.manifest.json", problems)
    if data.get("schema") != SCHEMA:
        problems.append(f"schema 应为 {SCHEMA}, 实际 {data.get('schema')!r}")
    if data.get("profile") not in PROFILES:
        problems.append(f"profile 非法 {data.get('profile')!r}")
    ver = data.get("adr_version")
    if not isinstance(ver, str) or not ver.strip():
        problems.append("adr_version 为空")
    elif adr_version and ver != adr_version:
        problems.append(f"adr_version {ver!r} != 仓库版本 {adr_version!r}")

    py = data.get("python")
    if not isinstance(py, dict):
        problems.append("python 应为对象")
    else:
        _check_keys(py, ("version", "source", "tag", "sha256"), "python", problems)
        for k in ("version", "source"):
            if not isinstance(py.get(k), str) or not py[k].strip():
                problems.append(f"python.{k} 为空")
        if "sha256" in py and py["sha256"] and not _SHA_RE.match(str(py["sha256"])):
            problems.append("python.sha256 格式非法")

    torch = data.get("torch")
    if not isinstance(torch, dict):
        problems.append("torch 应为对象")
    else:
        _check_keys(torch, ("version", "variant", "index_url"), "torch", problems)
        for k in ("version", "variant", "index_url"):
            if not isinstance(torch.get(k), str) or not torch[k].strip():
                problems.append(f"torch.{k} 为空")
        if torch.get("variant") not in TORCH_VARIANTS:
            problems.append(f"torch.variant 非法 {torch.get('variant')!r}")

    reqs = data.get("requirements")
    if not isinstance(reqs, list) or not reqs:
        problems.append("requirements 应为非空列表")
    else:
        for i, r in enumerate(reqs):
            if not isinstance(r, dict):
                problems.append(f"requirements[{i}] 应为对象")
                continue
            _check_keys(r, ("file", "pins"), f"requirements[{i}]", problems)
            if not isinstance(r.get("file"), str) or not r["file"].strip():
                problems.append(f"requirements[{i}].file 为空")
            pins = r.get("pins")
            if not isinstance(pins, int) or isinstance(pins, bool) or pins < 0:
                problems.append(f"requirements[{i}].pins 应为非负整数")

    if not isinstance(data.get("gsv_commit"), str) or not data["gsv_commit"].strip():
        problems.append("gsv_commit 为空")

    mods = data.get("modules")
    if not isinstance(mods, list) or not mods or not all(isinstance(m, str) for m in mods):
        problems.append("modules 应为非空字符串列表")
    else:
        if len(set(mods)) != len(mods):
            problems.append("modules 存在重复项")
        if expected_modules is not None and set(mods) != set(expected_modules):
            miss = sorted(set(expected_modules) - set(mods))
            extra = sorted(set(mods) - set(expected_modules))
            problems.append(
                f"modules 与 adr/modules.toml 必需模块不一致 "
                f"(缺 {miss}, 多 {extra})")

    assets = data.get("assets")
    if not isinstance(assets, list):
        problems.append("assets 应为列表")
    else:
        seen: set[tuple[str, str]] = set()
        for i, a in enumerate(assets):
            if not isinstance(a, dict):
                problems.append(f"assets[{i}] 应为对象")
                continue
            _check_keys(a, ("name", "path", "required", "delivery"), f"assets[{i}]", problems)
            if not isinstance(a.get("name"), str) or not a["name"].strip():
                problems.append(f"assets[{i}].name 为空")
            path = a.get("path")
            if not isinstance(path, str) or not path.strip():
                problems.append(f"assets[{i}].path 为空")
            if not isinstance(a.get("required"), bool):
                problems.append(f"assets[{i}].required 应为布尔")
            if "delivery" in a and a["delivery"] not in ASSET_DELIVERIES:
                problems.append(f"assets[{i}].delivery 非法 {a['delivery']!r}")
            key = (str(a.get("name")), str(path))
            if key in seen:
                problems.append(f"assets[{i}] 重复 {key}")
            seen.add(key)

    budget = data.get("size_budget_gb")
    if isinstance(budget, bool) or not isinstance(budget, (int, float)) or budget < 0:
        problems.append("size_budget_gb 应为非负数")

    drift = data.get("allowed_drift")
    if drift is not None and (not isinstance(drift, list)
                              or not all(isinstance(x, str) for x in drift)):
        problems.append("allowed_drift 应为字符串列表")

    for s in _walk_strings(data):
        if _is_abs_or_private(s):
            problems.append(f"含绝对路径/用户目录 {s[:60]}")
    return problems
