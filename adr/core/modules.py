"""模块清单 (adr/modules.toml) 与自检 (M4-a / runtime-and-module-spec.md §4)。

- ``load_modules_manifest()``: 读取声明 (纯标准库; 3.10 无 tomllib 时要求 tomli)
- ``required_module_ids()``: runtime.manifest.json 的 modules 字段对照口径
- ``check_modules()``: doctor --modules 的结构化报告 (包导入链 / 资产 / 运行时清单 / 数据目录)

模块级不 import adr 其他子模块或 torch, 以便 scripts/ 门禁按文件路径直接加载。
"""
from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

MODULES_TOML = Path(__file__).resolve().parents[1] / "modules.toml"
REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 1


def _load_toml(path: Path) -> dict:
    try:
        import tomllib as _toml
    except ModuleNotFoundError:  # pragma: no cover - Python 3.10
        try:
            import tomli as _toml  # type: ignore[no-redef]
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "读取 adr/modules.toml 需要 Python 3.11+ (tomllib) 或已安装 tomli"
            ) from exc
    with open(path, "rb") as fh:
        return _toml.load(fh)


def load_modules_manifest(path: str | Path | None = None) -> dict:
    p = Path(path) if path else MODULES_TOML
    data = _load_toml(p)
    data.setdefault("schema", SCHEMA)
    data.setdefault("aliases", {})
    data["modules"] = list(data.get("modules") or [])
    return data


def required_module_ids(manifest: dict | None = None) -> list[str]:
    m = manifest if manifest is not None else load_modules_manifest()
    return [mod["id"] for mod in m["modules"] if mod.get("required")]


def all_module_ids(manifest: dict | None = None) -> list[str]:
    m = manifest if manifest is not None else load_modules_manifest()
    return [mod["id"] for mod in m["modules"]]


def validate_modules_manifest(manifest: dict) -> list[str]:
    problems: list[str] = []
    if not isinstance(manifest, dict):
        return ["modules.toml 根节点不是表"]
    if manifest.get("schema") != SCHEMA:
        problems.append(f"schema 应为 {SCHEMA}, 实际 {manifest.get('schema')!r}")
    mods = manifest.get("modules")
    if not isinstance(mods, list) or not mods:
        return problems + ["modules 缺失或为空"]
    seen: set[str] = set()
    for i, mod in enumerate(mods):
        if not isinstance(mod, dict):
            problems.append(f"modules[{i}] 不是表")
            continue
        mid = mod.get("id")
        where = f"module[{mid!r}]"
        if not isinstance(mid, str) or not mid.strip():
            problems.append(f"modules[{i}]: id 为空")
            continue
        if mid in seen:
            problems.append(f"{where}: id 重复")
        seen.add(mid)
        if not isinstance(mod.get("required"), bool):
            problems.append(f"{where}: required 应为布尔")
        pkgs = mod.get("packages")
        if not isinstance(pkgs, list) or not all(isinstance(p, str) for p in pkgs):
            problems.append(f"{where}: packages 应为字符串列表")
        pip = mod.get("pip", [])
        if not isinstance(pip, list) or not all(isinstance(p, str) for p in pip):
            problems.append(f"{where}: pip 应为字符串列表")
        assets = mod.get("assets")
        if not isinstance(assets, list):
            problems.append(f"{where}: assets 应为列表")
        else:
            for j, a in enumerate(assets):
                if not isinstance(a, dict):
                    problems.append(f"{where}.assets[{j}] 不是表")
                    continue
                for k in ("name", "path", "delivery"):
                    if not isinstance(a.get(k), str) or not a[k]:
                        problems.append(f"{where}.assets[{j}] 缺 {k}")
                if not isinstance(a.get("required"), bool):
                    problems.append(f"{where}.assets[{j}] required 应为布尔")
                if a.get("delivery") not in ("bundled", "bootstrap", "path"):
                    problems.append(f"{where}.assets[{j}] delivery 非法 {a.get('delivery')!r}")
        if not isinstance(mod.get("degrade"), str) or not mod["degrade"].strip():
            problems.append(f"{where}: degrade 为空")
    return problems


def _sibling(name: str):
    """先走包内导入, 失败则按文件路径加载 (scripts 场景无包上下文)。"""
    try:
        return __import__(f"adr.core.{name}", fromlist=["*"])
    except Exception:  # noqa: BLE001
        p = Path(__file__).resolve().with_name(f"{name}.py")
        spec = importlib.util.spec_from_file_location(f"_adr_core_{name}", p)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        return mod


def _has_package(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _check_asset(asset: dict, repo_root: Path) -> str:
    """返回状态: 'ok' | 'missing' | 'bootstrap' | 'path-missing'。"""
    delivery = asset.get("delivery", "bundled")
    rel = asset["path"]
    path = repo_root / rel
    if path.exists():
        return "ok"
    if delivery == "bootstrap":
        return "bootstrap"
    if delivery == "path" and shutil.which(asset["name"]):
        return "ok"
    if delivery == "path":
        return "path-missing"
    return "missing"


def check_modules(
    modules_path: str | Path | None = None,
    repo_root: str | Path | None = None,
    data_dir: str | Path | None = None,
    runtime_manifest_path: str | Path | None = None,
) -> dict:
    """模块清单自检 (doctor --modules 的数据源)。"""
    repo = Path(repo_root) if repo_root is not None else REPO_ROOT
    manifest = load_modules_manifest(modules_path)
    problems = validate_modules_manifest(manifest)

    results: list[dict] = []
    for mod in manifest["modules"]:
        if not isinstance(mod, dict) or not isinstance(mod.get("id"), str):
            continue
        required = bool(mod.get("required"))
        missing_pkgs = [p for p in mod.get("packages", []) if not _has_package(p)]
        missing_assets: list[str] = []
        pending_bootstrap: list[str] = []
        path_warnings: list[str] = []
        for asset in mod.get("assets", []):
            st = _check_asset(asset, repo)
            if st == "missing":
                missing_assets.append(asset["path"])
            elif st == "bootstrap":
                pending_bootstrap.append(asset["name"])
            elif st == "path-missing":
                path_warnings.append(asset["name"])
        broken = bool(missing_pkgs or missing_assets)
        if required:
            status = "fail" if broken else "ok"
        else:
            status = "degraded" if broken else "ok"
        results.append({
            "id": mod["id"],
            "required": required,
            "status": status,
            "missing_packages": missing_pkgs,
            "missing_assets": missing_assets,
            "pending_bootstrap": pending_bootstrap,
            "path_warnings": path_warnings,
            "degrade": mod.get("degrade", ""),
        })

    # 运行时清单 (构建产物才有; 源码环境缺失属正常)
    mf_path = (Path(runtime_manifest_path) if runtime_manifest_path
               else repo / "runtime.manifest.json")
    manifest_info: dict = {"path": str(mf_path), "status": "absent", "problems": []}
    if mf_path.is_file():
        try:
            import json
            data = json.loads(mf_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            manifest_info.update(status="invalid", problems=[f"无法解析: {exc}"])
        else:
            adr_ver = None
            pp = repo / "pyproject.toml"
            if pp.is_file():
                try:
                    import re
                    m = re.search(r'^version\s*=\s*"([^"]+)"',
                                  pp.read_text(encoding="utf-8"), re.MULTILINE)
                    adr_ver = m.group(1) if m else None
                except OSError:
                    adr_ver = None
            probs = _sibling("manifest").validate_runtime_manifest(
                data,
                expected_modules=required_module_ids(manifest),
                adr_version=adr_ver,
            )
            manifest_info.update(
                status="ok" if not probs else "mismatch", problems=probs)

    # 数据目录布局 + 旧数据识别 (只读)
    layout_info: dict = {"root": "", "models_exists": False,
                         "components_exists": False, "items": [], "error": ""}
    try:
        lay = _sibling("data_layout")
        paths = lay.layout_paths(data_dir)
        layout_info.update(
            root=str(paths["root"]),
            models_exists=paths["models"].is_dir(),
            components_exists=paths["components"].is_dir(),
            items=lay.scan_legacy(repo_root=repo, data_dir=paths["root"]),
        )
    except Exception as exc:  # noqa: BLE001 - 数据目录不可推导不算模块失败
        layout_info["error"] = str(exc)

    required = [r for r in results if r["required"]]
    required_ok = bool(required) and all(r["status"] == "ok" for r in required) \
        and not problems and manifest_info["status"] not in ("invalid", "mismatch")
    return {
        "modules_manifest_problems": problems,
        "modules": results,
        "required_ok": required_ok,
        "runtime_manifest": manifest_info,
        "data_layout": layout_info,
    }


def render_modules_report(report: dict) -> str:
    """doctor --modules 的人读输出 (CLI 与测试共用)。"""
    lines = ["ADR 模块清单自检 (adr/modules.toml)", "=" * 64]
    for m in report["modules"]:
        tag = "必需" if m["required"] else "可选"
        if m["status"] == "ok":
            notes = []
            if m["pending_bootstrap"]:
                notes.append("首启下载: " + ", ".join(m["pending_bootstrap"]))
            if m["path_warnings"]:
                notes.append("警告: 缺少外部命令 " + ", ".join(m["path_warnings"]))
            extra = f" ({'; '.join(notes)})" if notes else ""
            lines.append(f"[✓] {m['id']} ({tag}){extra}")
        elif m["status"] == "degraded":
            why = []
            if m["missing_packages"]:
                why.append("缺少 " + ", ".join(m["missing_packages"]))
            if m["missing_assets"]:
                why.append("缺少资产 " + ", ".join(m["missing_assets"]))
            lines.append(f"[!] {m['id']} ({tag}) 降级: {'; '.join(why)} — {m['degrade']}")
        else:
            why = []
            if m["missing_packages"]:
                why.append("缺少 " + ", ".join(m["missing_packages"]))
            if m["missing_assets"]:
                why.append("缺少资产 " + ", ".join(m["missing_assets"]))
            lines.append(f"[✗] {m['id']} ({tag}) 不可用: {'; '.join(why)} — {m['degrade']}")
    for p in report["modules_manifest_problems"]:
        lines.append(f"[✗] modules.toml: {p}")

    mf = report["runtime_manifest"]
    if mf["status"] == "absent":
        lines.append("")
        lines.append("运行时清单 runtime.manifest.json: 未找到 (源码环境可忽略; "
                     "构建产物应随包生成)")
    elif mf["status"] == "ok":
        lines.append("")
        lines.append("运行时清单 runtime.manifest.json: 校验通过")
    else:
        lines.append("")
        lines.append(f"[✗] 运行时清单 runtime.manifest.json: {mf['status']}")
        for p in mf["problems"][:6]:
            lines.append(f"      {p}")

    lay = report["data_layout"]
    if lay.get("error"):
        lines.append(f"数据目录不可用: {lay['error']}")
    else:
        lines.append("")
        lines.append(f"数据目录: {lay['root']}")
        lines.append(f"  models/ {'已创建' if lay['models_exists'] else '未创建'}; "
                     f"components/ {'已创建' if lay['components_exists'] else '未创建'}")
        legacy = [it for it in lay["items"]
                  if it["kind"] == "model" and it["state"] == "legacy"]
        ready = [it for it in lay["items"]
                 if it["kind"] == "model" and it["state"] == "ready"]
        legacy_gpu = [it for it in lay["items"]
                      if it["kind"] == "accelerator" and it["state"] == "legacy"]
        if legacy:
            lines.append("  旧位置已有模型 (可登记复用/迁移, 不重下): "
                         + ", ".join(f"{it['id']} <- {it['path']}" for it in legacy))
        if legacy_gpu:
            lines.append("  旧 GPU 树 (可登记为积木): "
                         + ", ".join(f"{it['id']} <- {it['path']}" for it in legacy_gpu))
        if ready:
            lines.append("  数据目录已就绪模型: " + ", ".join(it["id"] for it in ready))

    req = [m for m in report["modules"] if m["required"]]
    ok_req = sum(1 for m in req if m["status"] == "ok")
    opt = [m for m in report["modules"] if not m["required"]]
    ok_opt = sum(1 for m in opt if m["status"] == "ok")
    lines.append("=" * 64)
    lines.append(f"结果: 必需模块 {ok_req}/{len(req)} 正常, "
                 f"可选模块 {ok_opt}/{len(opt)} 可用"
                 + ("" if report["required_ok"] else " — 必需项异常"))
    return "\n".join(lines)
