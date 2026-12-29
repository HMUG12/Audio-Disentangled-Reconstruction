#!/usr/bin/env python3
"""声明式插件包制作 (插件框架 v0 / v1.3.2-plan.md §6.4)。

输入: 插件源目录 (plugin.json + resources/*.json, 可选 component.json)
输出: <out>.adrcomp (zip: component.json + plugin.json + resources/...)
      与 <out 同名 .meta.json> (外层 sha256/size, 可选 Ed25519 签名)

约束:
- 只打包声明式 JSON 资源 (component.json / plugin.json / resources/*.json),
  任何脚本/二进制条目直接拒绝 (插件 v1 不允许任意可执行代码);
- zip 条目顺序/时间戳固定 → 同一输入重复构建字节一致 (可复现);
- 零 exec/import 插件代码, 纯标准库 (仅 --sign-key 时用 cryptography)。

用法:
  python scripts/build_plugin.py --src adr/data/plugins/sample-prompt-tags \
      --out build/components/sample-prompt-tags-1.0.0.adrcomp
  python scripts/build_plugin.py --src my-plugin --out build/components/my-plugin-1.0.0.adrcomp \
      --provider official --sign-key ~/.adr/update_signing_key.pem
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PLUGINS_MOD = REPO / "adr" / "core" / "plugins.py"
MANAGER_MOD = REPO / "adr" / "core" / "component_manager.py"
_FIXED_DATE = (1980, 1, 1, 0, 0, 0)
_FIXED_MODE = 0o644 << 16


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _load_plugins():
    return _load(PLUGINS_MOD, "_adr_core_plugins_for_build")


def _load_manager():
    return _load(MANAGER_MOD, "_adr_core_manager_for_build")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sign(package_sha: str, meta: dict, key_path: Path, manager) -> str:
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    except ImportError as exc:  # pragma: no cover - 仅发布机签名需要
        raise SystemExit("签名需要 cryptography: python -m pip install cryptography") from exc
    key_file = Path(key_path).expanduser()
    if not key_file.is_file():
        raise SystemExit(f"签名私钥不存在: {key_file}")
    key = serialization.load_pem_private_key(key_file.read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise SystemExit("签名私钥必须是 Ed25519 PEM")
    return key.sign(manager.signing_payload(meta, package_sha)).hex()


def build_plugin(src: str | Path, out: str | Path, *,
                 provider: str | None = None,
                 sign_key: str | Path | None = None) -> dict:
    """把插件源目录打成可复现 .adrcomp；返回 {package, meta_path, sha256, size, signature}。"""
    plugins = _load_plugins()
    manager = _load_manager()
    src_dir = Path(src)
    manifest, problems = plugins.validate_plugin_dir(src_dir)
    if manifest is None:
        raise SystemExit("build_plugin: 插件清单无效: " + "；".join(problems[:4]))

    comp_path = src_dir / "component.json"
    if comp_path.is_file():
        try:
            meta = json.loads(comp_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SystemExit(f"build_plugin: component.json 无法解析: {exc}") from exc
        if not isinstance(meta, dict):
            raise SystemExit("build_plugin: component.json 不是对象")
        if meta.get("kind") != "plugin":
            raise SystemExit("build_plugin: component.json kind 必须为 plugin")
        if meta.get("id") != manifest["id"] or meta.get("version") != manifest["version"]:
            raise SystemExit("build_plugin: component.json 与 plugin.json 的 id/version 不一致")
    else:
        meta = {
            "schema": 1, "id": manifest["id"], "version": manifest["version"],
            "kind": "plugin", "title": manifest["title"],
            "provider": provider or "unknown",
            "site_packages": "", "dll_dirs": [],
        }
    if provider:
        meta = {**meta, "provider": provider}
    meta.setdefault("provider", "unknown")
    meta.setdefault("site_packages", "")
    meta.setdefault("dll_dirs", [])
    stack_problems = plugins._stack()._validate_component_meta(meta)
    if stack_problems:
        raise SystemExit("build_plugin: component.json 校验失败: "
                         + "；".join(stack_problems[:4]))

    files: dict[str, bytes] = {
        "component.json": json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8"),
        "plugin.json": json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
    }
    for res in manifest["resources"]:
        rel = res["path"]
        files[rel] = (src_dir / rel).read_bytes()

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=_FIXED_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = _FIXED_MODE
            zf.writestr(info, files[name])
    os.replace(tmp, out_path)

    sha = _sha256_file(out_path)
    sidecar = {
        "schema": 1, "id": meta["id"], "version": meta["version"],
        "kind": "plugin", "provider": meta["provider"],
        "sha256": sha, "size": out_path.stat().st_size,
    }
    signature = ""
    if sign_key:
        signature = _sign(sha, meta, Path(sign_key), manager)
        sidecar["signature"] = signature
    meta_path = out_path.with_name(out_path.name + ".meta.json")
    meta_path.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    return {"package": str(out_path), "meta_path": str(meta_path),
            "sha256": sha, "size": out_path.stat().st_size,
            "signature": bool(signature)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ADR declarative plugin packager")
    ap.add_argument("--src", required=True, help="插件源目录 (plugin.json + resources/)")
    ap.add_argument("--out", required=True, help="输出 .adrcomp 路径")
    ap.add_argument("--provider", default="", choices=["", "official", "verified", "unknown"],
                    help="覆盖 component.json 的 provider 分级")
    ap.add_argument("--sign-key", default="", help="Ed25519 PEM 私钥 (仅官方签名包需要)")
    args = ap.parse_args(argv)
    result = build_plugin(args.src, args.out, provider=args.provider or None,
                          sign_key=args.sign_key or None)
    print(f"[OK] {result['package']} ({result['size']} bytes, sha256={result['sha256']})")
    print(f"[OK] {result['meta_path']} (signed={result['signature']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
