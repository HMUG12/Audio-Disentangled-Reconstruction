#!/usr/bin/env python3
"""安装器升级前登记旧 GPU 整包 (M4-b)。

由 installer.iss 在文件拷贝前用**旧 runtime 的 python** 调用:
  1. 读旧 runtime\\BUILD_VARIANT.txt / CUDA_CHANNEL.txt, 非 GPU 直接退出 0;
  2. 把旧 runtime\\python 整树移入 <数据目录>/components/gpu-<channel>/0.0.0-legacy;
  3. 写 component.json + active.json — 新基础包装完后引擎仍走 GPU 栈 (不重下)。

纯标准库; 默认从同目录加载 _runtime_stack.py (安装器用 ExtractTemporaryFile
同时解出两份到 {tmp}); 也可用 --stack 显式指定。
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


def _load_stack(path: Path):
    spec = importlib.util.spec_from_file_location("_adr_runtime_stack", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime", required=True, help="待升级的 <app>\\runtime 目录")
    ap.add_argument("--stack", default=None, help="_runtime_stack.py 路径")
    ap.add_argument("--data-dir", default=None, help="覆盖数据目录 (默认同 Python 口径)")
    args = ap.parse_args()
    stack_path = Path(args.stack) if args.stack else Path(__file__).resolve().parent / "_runtime_stack.py"
    if not stack_path.is_file():
        print(f"register_legacy_gpu: 缺少 {stack_path}", file=sys.stderr)
        return 2
    stack = _load_stack(stack_path)
    try:
        info = stack.register_legacy_gpu(args.runtime, base=args.data_dir,
                                         move=True, activate=True)
    except Exception as exc:  # noqa: BLE001 - 安装器看退出码与 stderr
        print(f"register_legacy_gpu: {exc}", file=sys.stderr)
        return 1
    if not info.get("registered"):
        print("register_legacy_gpu: 非 GPU 旧安装, 无需登记")
        return 0
    state = "已存在, 已启用" if info.get("already") else "已登记并启用"
    print(f"register_legacy_gpu: {info['id']} ({state}) -> {info['component_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
