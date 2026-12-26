#!/usr/bin/env python3
"""复审 #6: HTTP 合成压测/性能基线工具 (纯标准库, 不引入 locust/k6)。

用法 (先启动服务或指向已运行实例)::

    python scripts/bench_http.py --url http://127.0.0.1:9881 --api-key KEY
    python scripts/bench_http.py --url http://127.0.0.1:9881 --ref-fa data/ref.wav --concurrency 1,2,4 --requests 20

输出 JSON: 每个并发档位的 p50/p95/p99 首包与总耗时 (ms)、吞吐 (req/s)、错误数。
可用 --baseline FILE 写出/对比基线: 超过 p95 阈值 (--max-p95-ms) 时退出码 2,
便于接入 CI 或发布前人工核验。默认用 /api/v2/tts 非流式 WAV 请求。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    ys = sorted(xs)
    k = min(len(ys) - 1, max(0, int(round((p / 100.0) * (len(ys) - 1)))))
    return round(ys[k], 2)


def _one(url: str, api_key: str, payload: dict, timeout: float) -> tuple[float, int]:
    t0 = time.perf_counter()
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    req = urllib.request.Request(url.rstrip("/") + "/api/v2/tts", data=data,
                                 headers=headers, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as r:
            r.read()
            code = r.status
    except urllib.error.HTTPError as e:
        code = e.code
        try:
            e.read()
        except Exception:
            pass
    except Exception:
        code = 0
    return (time.perf_counter() - t0) * 1000.0, code


def run_level(url: str, api_key: str, payload: dict, concurrency: int,
              requests: int, timeout: float) -> dict:
    lat: list[float] = []
    errors = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_one, url, api_key, payload, timeout)
                for _ in range(requests)]
        for f in futs:
            ms, code = f.result()
            lat.append(ms)
            if code != 200:
                errors += 1
    wall = max(1e-6, time.perf_counter() - t0)
    return {
        "concurrency": concurrency,
        "requests": requests,
        "errors": errors,
        "qps": round(requests / wall, 2),
        "p50_ms": _pct(lat, 50),
        "p95_ms": _pct(lat, 95),
        "p99_ms": _pct(lat, 99),
        "max_ms": round(max(lat), 2) if lat else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ADR HTTP 合成压测 (标准库实现)")
    ap.add_argument("--url", default="http://127.0.0.1:9881")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--ref-fa", required=True, help="参考音频绝对/相对路径")
    ap.add_argument("--text", default="你好，这是一条性能基线测试。")
    ap.add_argument("--concurrency", default="1,2,4",
                    help="逗号分隔并发档位, 如 1,2,4,6")
    ap.add_argument("--requests", type=int, default=20)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--max-p95-ms", type=float, default=0.0,
                    help=">0 时 p95 超过该值退出码 2")
    ap.add_argument("--baseline", default="", help="写入/对比基线 JSON 路径")
    args = ap.parse_args(argv)

    ref = str(Path(args.ref_fa).resolve())
    payload = {
        "text": args.text, "text_lang": "zh", "ref_audio_path": ref,
        "prompt_text": "", "prompt_lang": "zh", "media_type": "wav",
        "streaming_mode": 0, "seed": 7,
    }
    levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
    results = [run_level(args.url, args.api_key, payload, c, args.requests,
                         args.timeout) for c in levels]
    report = {"url": args.url, "requests": args.requests, "levels": results}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.baseline:
        Path(args.baseline).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    bad = False
    if args.max_p95_ms > 0:
        for r in results:
            if r["p95_ms"] > args.max_p95_ms or r["errors"] > 0:
                bad = True
    return 2 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
