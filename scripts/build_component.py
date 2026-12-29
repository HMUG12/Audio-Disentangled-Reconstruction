#!/usr/bin/env python3
"""离线积木包制作 (M4-b): 从 GPU runtime 树中抽出独立 torch 栈打为 .adrcomp。

输入: 已构建的 GPU runtime (如 build/runtime-gpu / build/runtime-gpu-cu126),
      其中 python/Lib/site-packages 下是完整 GPU torch 栈 (torch/torchaudio/
      torchgen/functorch/nvidia/triton + CUDA DLL 在 torch/lib)。
输出: <out>.adrcomp (zip: component.json + site-packages/...) 与
      <out 同名 .meta.json> (外层 sha256/size, 供发布时回填 catalog 或校验)。

约束:
- 组件元数据 (id/title/provider/gates) 以 adr/catalog.json 为单源, 不在脚本里
  另写常量; 版本默认取 catalog 条目, 可用 --version 覆盖。
- zip 条目顺序/时间戳固定 → 同一输入重复构建字节一致 (可复现)。
- 纯标准库 (zipfile/hashlib/json), 可用 GPU runtime 自带 python 执行。

用法:
  python scripts/build_component.py --runtime build/runtime-gpu \
      --id gpu-cu130 --out build/components/gpu-cu130-1.0.0.adrcomp
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CATALOG = REPO / "adr" / "catalog.json"
CATALOG_MOD = REPO / "adr" / "core" / "catalog.py"

# 独立 GPU torch 栈的顶层载荷 (其余包与基础 CPU runtime 共用, 不进积木)
_PAYLOAD_DIRS = ("torch", "torchaudio", "torchgen", "functorch", "nvidia", "triton")
_DIST_INFO_PREFIXES = ("torch-", "torchaudio-", "nvidia_", "triton-")
_FIXED_DATE = (1980, 1, 1, 0, 0, 0)
_FIXED_MODE = 0o644 << 16


def _load_catalog_mod():
    spec = importlib.util.spec_from_file_location("_adr_core_catalog", CATALOG_MOD)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _find_site_packages(runtime: Path) -> Path:
    cand = runtime / "python" / "Lib" / "site-packages"
    if cand.is_dir():
        return cand
    for sp in sorted((runtime / "python").glob("lib/python*/site-packages")):
        if sp.is_dir():
            return sp
    raise SystemExit(f"build_component: runtime 缺少 site-packages: {runtime}")


def _select_payload(sp: Path) -> list[Path]:
    picked: list[Path] = []
    for entry in sorted(sp.iterdir(), key=lambda p: p.name):
        name = entry.name
        if name in _PAYLOAD_DIRS or (
                name.endswith(".dist-info") and name.startswith(_DIST_INFO_PREFIXES)):
            picked.append(entry)
    if not any(p.name == "torch" and p.is_dir() for p in picked):
        raise SystemExit(f"build_component: 未在 {sp} 找到 torch 栈 (是否传错 runtime?)")
    return picked


def _iter_files(entries: list[Path]) -> list[tuple[Path, str]]:
    out: list[tuple[Path, str]] = []
    for entry in entries:
        if entry.is_file():
            out.append((entry, f"site-packages/{entry.name}"))
            continue
        for p in entry.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                rel = p.relative_to(entry.parent).as_posix()
                out.append((p, f"site-packages/{rel}"))
    out.sort(key=lambda item: item[1])
    return out


def _dll_dirs(sp: Path) -> list[str]:
    dirs: list[str] = []
    if (sp / "torch" / "lib").is_dir():
        dirs.append("site-packages/torch/lib")
    nv = sp / "nvidia"
    if nv.is_dir():
        for sub in sorted(nv.iterdir()):
            if (sub / "bin").is_dir():
                dirs.append(f"site-packages/nvidia/{sub.name}/bin")
    return dirs


def build_component(runtime: Path, comp_id: str, version: str | None,
                    out: Path) -> dict:
    catalog_mod = _load_catalog_mod()
    catalog = catalog_mod.load_catalog(CATALOG)
    problems = catalog_mod.validate_catalog(catalog)
    if problems:
        raise SystemExit("build_component: adr/catalog.json 校验失败: " + "; ".join(problems[:4]))
    item = catalog_mod.get_item(comp_id, catalog)
    if item is None:
        raise SystemExit(f"build_component: catalog 中不存在积木 id {comp_id!r}")
    if item.get("kind") != "accelerator":
        raise SystemExit(f"build_component: {comp_id} 不是 accelerator 条目")
    version = version or str(item["version"])
    if item.get("version") == version and version == "0.0.0" and item.get("status") == "reserved":
        raise SystemExit(f"build_component: {comp_id} 仍是 reserved 预留位, 不可打包")
    gate_channel = (item.get("gates") or {}).get("cuda_channel", "")
    channel = gate_channel or (comp_id.split("-", 1)[1] if "-" in comp_id else "")

    sp = _find_site_packages(runtime)
    entries = _select_payload(sp)
    files = _iter_files(entries)
    if not files:
        raise SystemExit("build_component: 载荷为空")

    meta = {
        "schema": 1,
        "id": item["id"],
        "kind": item["kind"],
        "title": item["title"],
        "version": version,
        "provider": item["provider"],
        "torch_variant": channel,
        "requires": list(item.get("requires") or []),
        "platforms": list(item.get("platforms") or []),
        "gates": dict(item.get("gates") or {}),
        "site_packages": "site-packages",
        "dll_dirs": _dll_dirs(sp),
    }
    meta_bytes = (json.dumps(meta, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=6) as zf:
            info = zipfile.ZipInfo("component.json", date_time=_FIXED_DATE)
            info.external_attr = _FIXED_MODE
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, meta_bytes)
            for src, arcname in files:
                zi = zipfile.ZipInfo(arcname, date_time=_FIXED_DATE)
                zi.external_attr = _FIXED_MODE
                zi.compress_type = zipfile.ZIP_DEFLATED
                with open(src, "rb") as fh, zf.open(zi, "w") as dst:
                    shutil.copyfileobj(fh, dst, 1024 * 1024)
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass

    h = hashlib.sha256()
    with open(out, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    sha = h.hexdigest()
    size = out.stat().st_size
    record = {
        "schema": 1,
        "id": meta["id"],
        "kind": meta["kind"],
        "version": meta["version"],
        "provider": meta["provider"],
        "torch_variant": channel,
        "package": out.name,
        "sha256": sha,
        "size": size,
        "files": len(files),
        "download": {"type": "component", "urls": [], "sha256": sha, "size": size},
    }
    meta_out = out.with_name(out.stem + ".meta.json")
    meta_out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    return record


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime", required=True, help="已构建的 GPU runtime 目录")
    ap.add_argument("--id", required=True, help="catalog 积木 id (如 gpu-cu130)")
    ap.add_argument("--version", default=None, help="默认取 catalog 条目版本")
    ap.add_argument("--out", required=True, help="输出 .adrcomp 路径")
    args = ap.parse_args()
    try:
        rec = build_component(Path(args.runtime), args.id, args.version,
                              Path(args.out))
    except SystemExit as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"build_component: wrote {args.out} ({rec['files']} files, "
          f"{rec['size']} bytes, sha256={rec['sha256']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
