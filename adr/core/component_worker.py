"""独立积木下载/安装 worker (M4-c)。

由控制台以文件路径启动，纯标准库引导；不会 import ``adr`` 包，因此点击安装
无需等待 torch 初始化。stdout 复用 downloader 的 ``[dl]`` 进度行，最后一行
输出 ``[component-result] <json>`` 供服务端回收安装结果。
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_here = _Path(__file__).resolve().parent
_sys.path[:] = [p for p in _sys.path
                if _Path(p or ".").resolve() != _here]
del _sys, _Path, _here

import argparse
import importlib.util
import json
import threading
import time
from pathlib import Path


def _load_manager():
    path = Path(__file__).resolve().with_name("component_manager.py")
    spec = importlib.util.spec_from_file_location("_adr_component_worker_manager", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ADR component install worker")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--item", default="")
    source.add_argument("--package", default="")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--activate", action="store_true")
    ap.add_argument("--allow-unknown", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)

    manager = _load_manager()
    cancel = threading.Event()
    state = {"last": 0.0}

    def progress(payload: dict) -> None:
        now = time.monotonic()
        if now - state["last"] < 0.4 and (payload.get("percent") or 0) < 100:
            return
        state["last"] = now
        if payload.get("phase") == "source-retry":
            print(f"  ↻ 下载源失败，尝试下一源: {payload.get('message', '')}", flush=True)
            return
        print(manager._downloader().progress_line(
            payload.get("percent"), payload.get("downloaded", 0),
            payload.get("total", 0), payload.get("speed_bps"),
            payload.get("eta_sec")), flush=True)

    try:
        base = args.data_dir or None
        if args.item:
            rec = manager.install_download(
                args.item, base, activate=args.activate, threads=args.threads,
                allow_unknown=args.allow_unknown, progress=progress, cancel=cancel)
        else:
            print("[component] 校验并安装本地积木包", flush=True)
            rec = manager.install_package(
                args.package, base, allow_unknown=args.allow_unknown,
                activate=args.activate)
    except manager._downloader().DownloadCancelled:
        print("已取消积木下载，已保留续传分块", flush=True)
        return 130
    except Exception as exc:
        print(f"[FAIL] {exc}", flush=True)
        return 1
    print("[component-result] " + json.dumps(rec, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
