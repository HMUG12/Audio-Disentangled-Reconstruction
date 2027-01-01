"""20秒4分片音频合成 + 性能评测脚本 (首帧 TTFB, RAM/VRAM 资源占用, 并发合批速度)."""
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

os.environ.setdefault(
    "NUMBA_CACHE_DIR",
    os.path.join(os.environ.get("TEMP") or os.environ.get("TMP") or "/tmp", "adr_numba_cache"),
)
# 关闭段缓存以测真实推理速度；并发槽设为 2 以便同进程对比 solo vs coalesce
os.environ["ADR_SEG_CACHE"] = "0"
os.environ["ADR_SCHED_MAX_CONCURRENCY"] = "2"

import numpy as np
import soundfile as sf
import torch

from adr.models.gsv_engine import GSVEngine


def get_ram_mb() -> dict[str, float | None]:
    """获取当前进程常驻内存与峰值内存 (MB)。"""
    try:
        import psutil
        info = psutil.Process(os.getpid()).memory_info()
        rss = round(info.rss / (1024 * 1024), 1)
        peak = round(getattr(info, "peak_wset", info.rss) / (1024 * 1024), 1)
        return {"rss_mb": rss, "peak_mb": peak}
    except Exception:
        return {"rss_mb": None, "peak_mb": None}


def get_vram_mb() -> dict[str, float | None]:
    if not torch.cuda.is_available():
        return {"allocated_mb": None, "peak_allocated_mb": None, "peak_reserved_mb": None}
    return {
        "allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 1),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1),
    }


def main() -> None:
    test_dir = Path(r"E:\新创意构思\新建文件夹\ADR\测试")
    test_dir.mkdir(parents=True, exist_ok=True)

    ref = r"F:\ADR_data\voices\nori\ref.wav"
    vits = r"E:\新创意构思\新建文件夹\ADR\third_party\gpt_sovits\SoVITS_weights_v2\nori_e13_s325.pth"

    # 4 个纯中文分片，每片约 18~22 字（约 4.5~5.5 秒），合计约 20 秒
    chunks_text = [
        "夜色渐深，城市的灯火次第亮起，微风轻轻拂过窗台。",
        "街道上行人渐渐稀少，远处的车灯在路面拉出柔和光影。",
        "泡一杯温热的清茶，静静聆听此刻细腻而温暖的声音。",
        "愿你今晚好梦相伴，明天的每一步都走得从容而坚定。",
    ]

    print("[bench] 初始化 GSV 引擎...", flush=True)
    t_init = time.perf_counter()
    eng = GSVEngine()
    eng.warmup(vits_weights=vits)
    load_s = time.perf_counter() - t_init
    print(f"[bench] 权重加载完成: {load_s:.2f}s | RAM={get_ram_mb()} | VRAM={get_vram_mb()}", flush=True)

    # 真正的前向预热（1句短文本），消除首句 CUDA kernel / BERT 冷启动对 TTFB 的污染
    t_fw = time.perf_counter()
    for _c, _sr in eng.synthesize_stream("你好，开始测试。", ref_audio=ref, vits_weights=vits, split_method="cut3"):
        pass
    fw_warmup_s = time.perf_counter() - t_fw
    print(f"[bench] 首句前向预热完成: {fw_warmup_s:.2f}s", flush=True)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # ── 1. 20秒 4分片流式合成与首帧测速 ──
    results = []
    all_audio = []
    sr_global = 32000

    print("[bench] 开始 4 分片流式合成（目标合计 ~20s）...", flush=True)
    t_total_0 = time.perf_counter()
    for idx, txt in enumerate(chunks_text, start=1):
        t0 = time.perf_counter()
        t_first = None
        seg_chunks = []
        for chunk, sr in eng.synthesize_stream(
            text=txt,
            ref_audio=ref,
            vits_weights=vits,
            split_method="cut3",
        ):
            if t_first is None:
                t_first = time.perf_counter() - t0
            seg_chunks.append(chunk)
            sr_global = sr

        wall = time.perf_counter() - t0
        full_seg = seg_chunks[0] if len(seg_chunks) == 1 else np.concatenate(seg_chunks)
        audio_dur = len(full_seg) / sr_global
        rtf = wall / audio_dur if audio_dur > 0 else 0.0

        chunk_path = test_dir / f"chunk_{idx}.wav"
        sf.write(str(chunk_path), full_seg, sr_global)
        all_audio.append(full_seg)

        res = {
            "chunk": idx,
            "text": txt,
            "text_len": len(txt),
            "audio_dur_s": round(audio_dur, 2),
            "wall_s": round(wall, 2),
            "ttfb_s": round(t_first, 3) if t_first is not None else None,
            "rtf": round(rtf, 3),
            "path": str(chunk_path),
        }
        results.append(res)
        print(
            f"[bench] 分片 {idx}: 时长={audio_dur:.2f}s, 耗时={wall:.2f}s, "
            f"TTFB={res['ttfb_s']}s, RTF={rtf:.3f}",
            flush=True,
        )

    total_wall = time.perf_counter() - t_total_0
    combined = np.concatenate(all_audio)
    combined_path = test_dir / "combined_20s_4chunks.wav"
    sf.write(str(combined_path), combined, sr_global)
    total_audio_s = len(combined) / sr_global
    stream_vram = get_vram_mb()
    stream_ram = get_ram_mb()

    # ── 2. 并发测速: 2并发 Solo (串行排队) vs 2并发 Coalesce (跨请求合批) ──
    conc_texts = [
        "今天天气非常晴朗，适合出门散步，感受微风和阳光。",
        "语音合成系统的并发吞吐测试正在运行，观察响应速度。",
    ]

    def run_concurrent(coalesce: bool) -> dict:
        os.environ["ADR_T2S_COALESCE"] = "1" if coalesce else "0"
        os.environ["ADR_T2S_BATCH_RNG"] = "1" if coalesce else "0"
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        barrier = threading.Barrier(len(conc_texts))

        def _worker(i: int, txt: str):
            barrier.wait()
            ts = time.perf_counter()
            wav, sr = eng.synthesize(
                text=txt,
                ref_audio=ref,
                prompt_text="你好，这是一个参考音频。",
                vits_weights=vits,
                seed=42 + i,
            )
            return time.perf_counter() - ts, len(wav) / sr

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=len(conc_texts)) as pool:
            futs = [pool.submit(_worker, i, txt) for i, txt in enumerate(conc_texts)]
            outs = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        audio_sum = sum(o[1] for o in outs)
        return {
            "mode": "coalesce_n2" if coalesce else "solo_n2",
            "wall_s": round(wall, 2),
            "per_req_s": [round(o[0], 2) for o in outs],
            "total_audio_s": round(audio_sum, 2),
            "throughput_x_realtime": round(audio_sum / wall, 2) if wall > 0 else 0.0,
            "vram": get_vram_mb(),
            "ram": get_ram_mb(),
        }

    print("[bench] 开始 2 并发测速: Solo vs Coalesce...", flush=True)
    conc_solo = run_concurrent(coalesce=False)
    print(f"[bench] 2并发 Solo: {conc_solo}", flush=True)
    conc_coal = run_concurrent(coalesce=True)
    print(f"[bench] 2并发 Coalesce: {conc_coal}", flush=True)

    avg_ttfb = round(
        sum(r["ttfb_s"] for r in results if r["ttfb_s"] is not None) / len(results), 3
    )
    overall_rtf = round(total_wall / total_audio_s, 3) if total_audio_s > 0 else None

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "load_weights_s": round(load_s, 2),
        "forward_warmup_s": round(fw_warmup_s, 2),
        "stream_4chunks": {
            "total_audio_s": round(total_audio_s, 2),
            "total_wall_s": round(total_wall, 2),
            "overall_rtf": overall_rtf,
            "avg_ttfb_s": avg_ttfb,
            "vram": stream_vram,
            "ram": stream_ram,
            "chunks": results,
            "combined_path": str(combined_path),
        },
        "concurrency_n2": {
            "solo": conc_solo,
            "coalesce": conc_coal,
            "speedup": round(conc_solo["wall_s"] / conc_coal["wall_s"], 2)
            if conc_coal["wall_s"] > 0
            else None,
        },
    }

    report_path = test_dir / "perf_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[bench] 全部完成！报告已写入: {report_path}", flush=True)


if __name__ == "__main__":
    main()
