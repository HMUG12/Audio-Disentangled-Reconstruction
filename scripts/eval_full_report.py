"""综合评测: 性能 (冷/热 TTFB、RTF、并发吞吐) + 质量 (SECS 音色相似度) + 资源峰值。

产物:
  output/eval_full/eval_full_report.json   — 完整数据报告
  output/eval_full/wavs/*.wav              — 每句合成音频 (供人工试听)
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

os.environ["ADR_SEG_CACHE"] = "0"          # 关段缓存: 测真实推理
os.environ["NUMBA_CACHE_DIR"] = str(REPO / ".numba_cache")

import numpy as np
import soundfile as sf
import torch

from adr.models.gsv_engine import GSVEngine
from scripts.eval_baseline import EVAL_SENTS

REF = r"F:\ADR_data\voices\nori\ref.wav"
VITS = str(REPO / "third_party" / "gpt_sovits" / "SoVITS_weights_v2" / "nori_e13_s325.pth")
OUT = REPO / "output" / "eval_full"


def ram_mb() -> dict:
    try:
        import psutil
        mi = psutil.Process(os.getpid()).memory_info()
        return {"rss_mb": round(mi.rss / 1048576, 1),
                "peak_mb": round(getattr(mi, "peak_wset", mi.rss) / 1048576, 1)}
    except Exception:
        return {"rss_mb": None, "peak_mb": None}


def vram_mb() -> dict:
    if not torch.cuda.is_available():
        return {}
    return {"allocated_mb": round(torch.cuda.memory_allocated() / 1048576, 1),
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1048576, 1),
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 1048576, 1)}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    wav_dir = OUT / "wavs"
    wav_dir.mkdir(exist_ok=True)
    report: dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}

    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        report["gpu"] = {"name": p.name, "vram_gb": round(p.total_memory / 2**30, 1),
                         "cc": f"{p.major}.{p.minor}"}
    report["torch"] = torch.__version__

    # ── 1. 加载与冷启动 ────────────────────────────────────────────────
    print("[eval] 加载引擎 + nori 微调权重 (冷启动)...", flush=True)
    t0 = time.perf_counter()
    eng = GSVEngine()
    eng.warmup(vits_weights=VITS)
    load_s = time.perf_counter() - t0
    print(f"[eval] 权重加载完成: {load_s:.2f}s | VRAM={vram_mb()}", flush=True)
    report["load_weights_s"] = round(load_s, 2)
    report["vram_after_load"] = vram_mb()

    # 冷启动首帧: 加载后第一个请求的 TTFB (真实用户视角)
    t0 = time.perf_counter()
    cold_ttfb = None
    for c, sr in eng.synthesize_stream("你好。", ref_audio=REF, vits_weights=VITS,
                                       split_method="cut3"):
        if cold_ttfb is None:
            cold_ttfb = time.perf_counter() - t0
    print(f"[eval] 冷启动首帧: {cold_ttfb:.3f}s", flush=True)
    report["cold_ttfb_s"] = round(cold_ttfb, 3)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    from adr.eval.speaker_sim import similarity

    # ── 2. 固定 8 句评测集: 非流式 RTF + SECS / 流式 TTFB ───────────────
    rows = []
    print("[eval] 8 句评测集开始 (非流式 + 流式)...", flush=True)
    t_all = time.perf_counter()
    for i, (kind, text) in enumerate(EVAL_SENTS):
        row = {"kind": kind, "chars": len(text)}

        t0 = time.perf_counter()
        wav, sr = eng.synthesize(text, ref_audio=REF, vits_weights=VITS)
        wall = time.perf_counter() - t0
        audio_s = len(wav) / sr
        wp = wav_dir / f"ns_{i}_{kind}.wav"
        sf.write(str(wp), wav, sr)
        row["nonstream"] = {"wall_s": round(wall, 2), "audio_s": round(audio_s, 2),
                            "rtf": round(wall / audio_s, 3) if audio_s > 0 else None}
        try:
            row["nonstream"]["secs"] = round(similarity(REF, str(wp)), 4)
        except Exception as exc:
            row["nonstream"]["secs"] = None
            row["nonstream"]["secs_error"] = str(exc)[:100]

        t0 = time.perf_counter()
        ttfb = None
        chunks = 0
        audio_s2 = 0.0
        for c, csr in eng.synthesize_stream(text, ref_audio=REF, vits_weights=VITS,
                                            split_method="cut3"):
            if ttfb is None:
                ttfb = time.perf_counter() - t0
            chunks += 1
            audio_s2 += len(c) / csr
        row["stream"] = {"ttfb_s": round(ttfb, 3) if ttfb is not None else None,
                         "chunks": chunks, "audio_s": round(audio_s2, 2)}
        rows.append(row)
        print(f"  [{kind}] RTF={row['nonstream']['rtf']} SECS={row['nonstream']['secs']} "
              f"TTFB={row['stream']['ttfb_s']}s", flush=True)
    suite_wall = time.perf_counter() - t_all

    rtfs = [r["nonstream"]["rtf"] for r in rows if r["nonstream"]["rtf"]]
    secs_v = [r["nonstream"]["secs"] for r in rows if r["nonstream"].get("secs")]
    ttfbs = [r["stream"]["ttfb_s"] for r in rows if r["stream"]["ttfb_s"]]
    report["suite"] = {
        "wall_s": round(suite_wall, 1),
        "per_sentence": rows,
        "rtf": {"mean": round(sum(rtfs) / len(rtfs), 3), "min": min(rtfs), "max": max(rtfs)},
        "ttfb_s": {"mean": round(sum(ttfbs) / len(ttfbs), 3),
                   "min": min(ttfbs), "max": max(ttfbs)},
        "secs": {"mean": round(sum(secs_v) / len(secs_v), 4),
                 "min": min(secs_v), "max": max(secs_v)},
        "vram_peak": vram_mb(),
        "ram_peak": ram_mb(),
    }
    print(f"[eval] 8 句完成: RTF均值={report['suite']['rtf']['mean']} "
          f"TTFB均值={report['suite']['ttfb_s']['mean']}s "
          f"SECS均值={report['suite']['secs']['mean']}", flush=True)

    # ── 3. 并发: 2 请求 solo vs coalesce ───────────────────────────────
    conc_texts = [
        "今天天气非常晴朗，适合出门散步，感受微风和阳光的温暖。",
        "语音合成系统的并发吞吐测试正在运行，观察整体响应速度表现。",
    ]

    def run_conc(coalesce: bool) -> dict:
        os.environ["ADR_T2S_COALESCE"] = "1" if coalesce else "0"
        os.environ["ADR_T2S_BATCH_RNG"] = "1" if coalesce else "0"
        barrier = threading.Barrier(len(conc_texts))

        def worker(i: int, txt: str):
            barrier.wait()
            ts = time.perf_counter()
            w, s = eng.synthesize(txt, ref_audio=REF, vits_weights=VITS, seed=42 + i)
            return time.perf_counter() - ts, len(w) / s

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as pool:
            outs = list(pool.map(worker, range(2), conc_texts))
        wall = time.perf_counter() - t0
        audio_sum = sum(o[1] for o in outs)
        return {"wall_s": round(wall, 2),
                "per_req_s": [round(o[0], 2) for o in outs],
                "total_audio_s": round(audio_sum, 2),
                "throughput_x": round(audio_sum / wall, 2),
                "vram_peak": vram_mb()}

    print("[eval] 并发测速: solo x2 -> coalesce x2 ...", flush=True)
    solo = run_conc(False)
    coal = run_conc(True)
    report["concurrency_n2"] = {"solo": solo, "coalesce": coal,
                                "speedup_x": round(solo["wall_s"] / max(coal["wall_s"], 0.01), 2)}
    print(f"  solo:     {solo}", flush=True)
    print(f"  coalesce: {coal}", flush=True)

    # ── 4. 稳态重复请求 (缓存友好度观察) ───────────────────────────────
    t0 = time.perf_counter()
    eng.synthesize("您好，请问有什么可以帮您的吗？", ref_audio=REF, vits_weights=VITS)
    rep1 = time.perf_counter() - t0
    t0 = time.perf_counter()
    eng.synthesize("您好，请问有什么可以帮您的吗？", ref_audio=REF, vits_weights=VITS)
    rep2 = time.perf_counter() - t0
    report["repeat_short_sentence_s"] = {"first": round(rep1, 2), "second": round(rep2, 2)}
    report["ram_final"] = ram_mb()

    rp = OUT / "eval_full_report.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval] 报告已写入: {rp}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
