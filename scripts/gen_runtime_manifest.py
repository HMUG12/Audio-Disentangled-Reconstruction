#!/usr/bin/env python3
"""生成 runtime.manifest.json (M4-a / runtime-and-module-spec.md §3)。

单一来源: pyproject.toml (版本)、adr/modules.toml (必需模块与资产)、
build_runtime.ps1 / docker/requirements-linux.txt (钉版数)、third_party/gpt_sovits
(git commit)。不写绝对路径/用户名/时间戳, 重复运行结果逐字节一致。

用法:
  python scripts/gen_runtime_manifest.py --profile desktop-cpu --out build/runtime-cpu/runtime.manifest.json
  python scripts/gen_runtime_manifest.py --profile docker-cuda --torch-variant cu130 \
      --gsv-commit d523079fc05d9a8028d6085bffe4a2757c32abb6 --out /app/runtime.manifest.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PE_ROOT = REPO / "adr" / "core"
PROFILES = ("desktop-cpu", "desktop-gpu", "docker-cpu", "docker-cuda", "dev")
_SIZE_BUDGET = {"desktop-cpu": 2.2, "desktop-gpu": 4.6, "docker-cpu": 0,
                "docker-cuda": 0, "dev": 0}
_PIN_RE = re.compile(r"^[A-Za-z0-9_.\-]+(?:\[[^\]]+\])?\s*==")


def _load_core(name: str):
    p = PE_ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_adr_core_{name}", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _adr_version() -> str:
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if not m:
        raise RuntimeError("pyproject.toml 缺少 [project].version")
    return m.group(1)


def _pbs_info() -> dict:
    """从 build_runtime.ps1 解析 PBS Python 钉版 (避免两处硬编码漂移)。"""
    text = (REPO / "scripts" / "build_runtime.ps1").read_text(encoding="utf-8")

    def grab(pattern: str, what: str) -> str:
        m = re.search(pattern, text, re.MULTILINE)
        if not m:
            raise RuntimeError(f"build_runtime.ps1 缺少 {what}")
        return m.group(1)

    tag = grab(r'^\$PbsTag\s*=\s*"([^"]+)"', "$PbsTag")
    asset = grab(r'^\$PbsAsset\s*=\s*"([^"]+)"', "$PbsAsset")
    sha = grab(r'^\$PbsSha256\s*=\s*"([0-9A-Fa-f]{64})"', "$PbsSha256")
    m = re.search(r"cpython-(\d+\.\d+\.\d+)\+", asset)
    if not m:
        raise RuntimeError(f"$PbsAsset 解析不出 Python 版本: {asset}")
    return {"version": m.group(1), "source": "python-build-standalone",
            "tag": tag, "sha256": sha}


def _torch_version() -> str:
    text = (REPO / "scripts" / "build_runtime.ps1").read_text(encoding="utf-8")
    m = re.search(r'^\$TorchVersion\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if not m:
        raise RuntimeError("build_runtime.ps1 缺少 $TorchVersion")
    return m.group(1)


def _count_pins(block: str) -> int:
    n = 0
    for raw in block.splitlines():
        line = raw.split("#", 1)[0].strip()
        if line and _PIN_RE.match(line):
            n += 1
    return n


def _desktop_pins() -> int:
    text = (REPO / "scripts" / "build_runtime.ps1").read_text(encoding="utf-8")
    start = text.find('$requirements = @"')
    if start < 0:
        raise RuntimeError("build_runtime.ps1 缺少 $requirements here-string")
    return _count_pins(text[start:].split('"@', 1)[0])


def _container_pins() -> int:
    return _count_pins((REPO / "docker" / "requirements-linux.txt").read_text(encoding="utf-8"))


def _gsv_commit(explicit: str | None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    env = os.environ.get("GSV_COMMIT", "").strip()
    if env:
        return env
    gsv = REPO / "third_party" / "gpt_sovits"
    try:
        r = subprocess.run(["git", "-C", str(gsv), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=15, check=False)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    raise RuntimeError(
        "无法确定 GSV commit: 请传 --gsv-commit 或设 GSV_COMMIT 环境变量")


def _assets(manifest: dict) -> list[dict]:
    out: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for mod in manifest["modules"]:
        for a in mod.get("assets", []):
            key = (a["name"], a["path"])
            if key in seen:
                continue
            seen.add(key)
            item = {"name": a["name"], "path": a["path"],
                    "required": bool(a["required"])}
            if a.get("delivery"):
                item["delivery"] = a["delivery"]
            out.append(item)
    return out


def build_manifest(profile: str, torch_variant: str | None,
                   gsv_commit_arg: str | None) -> dict:
    if profile not in PROFILES:
        raise ValueError(f"未知 profile: {profile}")
    mod_mod = _load_core("modules")
    manifest_mod = _load_core("manifest")
    mods_manifest = mod_mod.load_modules_manifest()
    probs = mod_mod.validate_modules_manifest(mods_manifest)
    if probs:
        raise RuntimeError("adr/modules.toml 校验失败: " + "; ".join(probs))

    adr_version = _adr_version()
    gsv_commit = _gsv_commit(gsv_commit_arg)
    modules = mod_mod.required_module_ids(mods_manifest)
    assets = _assets(mods_manifest)
    base_torch = _torch_version()

    if profile.startswith("desktop"):
        python = _pbs_info()
        variant = torch_variant or ("cpu" if profile == "desktop-cpu" else "cu130")
        if profile == "desktop-gpu" and variant == "cpu":
            raise ValueError("desktop-gpu 不能配 cpu 变体")
        if profile == "desktop-cpu" and variant != "cpu":
            raise ValueError("desktop-cpu 只能配 cpu 变体")
        if variant == "cpu":
            index_url = "https://pypi.org/simple"
            torch_version = base_torch
        else:
            index_url = f"https://download.pytorch.org/whl/{variant}"
            torch_version = f"{base_torch}+{variant}"
        requirements = [{"file": "scripts/build_runtime.ps1#Step4",
                         "pins": _desktop_pins()}]
    elif profile.startswith("docker"):
        variant = torch_variant or ("cpu" if profile == "docker-cpu" else "cu130")
        if profile == "docker-cpu" and variant != "cpu":
            raise ValueError("docker-cpu 只能配 cpu 变体")
        if profile == "docker-cuda" and variant == "cpu":
            raise ValueError("docker-cuda 不能配 cpu 变体")
        python = {"version": "3.11", "source": "python:3.11-slim"}
        index_url = "https://download.pytorch.org/whl/cpu" if variant == "cpu" \
            else f"https://download.pytorch.org/whl/{variant}"
        torch_version = base_torch if variant == "cpu" \
            else f"{base_torch}+{variant}"
        requirements = [{"file": "docker/requirements-linux.txt",
                         "pins": _container_pins()}]
    else:  # dev
        variant = torch_variant or "cpu"
        python = {"version": ">=3.10", "source": "system"}
        index_url = "pypi"
        torch_version = base_torch
        requirements = [{"file": "pyproject.toml", "pins": 0}]

    data = {
        "schema": manifest_mod.SCHEMA,
        "profile": profile,
        "adr_version": adr_version,
        "python": python,
        "torch": {"version": torch_version, "variant": variant,
                  "index_url": index_url},
        "requirements": requirements,
        "gsv_commit": gsv_commit,
        "modules": modules,
        "assets": assets,
        "size_budget_gb": _SIZE_BUDGET[profile],
        "allowed_drift": [],
    }
    problems = manifest_mod.validate_runtime_manifest(
        data, expected_modules=modules, adr_version=adr_version)
    if problems:
        raise RuntimeError("生成结果未通过校验: " + "; ".join(problems))
    return data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True, choices=PROFILES)
    ap.add_argument("--torch-variant", default=None,
                    help="cpu / cu126 / cu128 / cu130 (默认按 profile)")
    ap.add_argument("--gsv-commit", default=None)
    ap.add_argument("--out", required=True, help="输出 runtime.manifest.json 路径")
    args = ap.parse_args()
    try:
        data = build_manifest(args.profile, args.torch_variant, args.gsv_commit)
    except Exception as exc:  # noqa: BLE001
        print(f"gen_runtime_manifest: {exc}", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    print(f"gen_runtime_manifest: wrote {out} ({args.profile})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
