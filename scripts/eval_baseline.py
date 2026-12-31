"""评测基线套件 (v1.3.2-plan.md §4.2/§4.3) — 底座决策门的统一数据入口。

把分散的评测口径收进一个可复现报告:
  - 句面: §4.2 固定评测集 (陈述/疑问/感叹/长句/中英混/数字符号/方言/客服);
  - 条件: --ref 可传多个参考音频 (男/女/情绪), 每条件独立打分;
  - 指标: 非流式 RTF、流式首包延迟 (TTFB)、SECS 音色保持 (adr.eval.speaker_sim)、
          进程内存峰值 + CUDA 显存峰值、每句耗时;
  - 约束: 串行单请求批 1 (引擎 solo), --threads 限 torch/OMP 线程,
          默认进程降为低于正常优先级 (Windows BELOW_NORMAL / POSIX nice 10);
  - 复现: 报告记录句集 sha256、torch/GSV 版本、设备、采样参数与优化开关。

用法:
    python scripts/eval_baseline.py --ref ref.wav --ref ref2.wav --tag 女-平静
    python scripts/eval_baseline.py --ref ref.wav --cpu --limit 3
    python scripts/eval_baseline.py --dry-run            # 只打印计划, 不加载引擎

产物: output/eval_baseline_<tag>.json + output/eval_baseline_wavs/<tag>/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# §4.2 固定评测集: 覆盖陈述/疑问/感叹/长句/中英混/数字符号/方言/客服。
# 与 adr.eval.probes.PROBES (训练门禁共用) 分开 — 评测集独立演进不互相牵连。
EVAL_SENTS = [
    ("statement", "人工智能技术正在以前所未有的速度发展，语音合成系统已经能够生成接近真人水平的自然流畅音频。"),
    ("question", "你觉得明天的天气会比今天更好吗？"),
    ("exclaim", "哇，这个结果真是太让人惊喜了！"),
    ("long", "夜色渐深，城市的灯火次第亮起，街道上行人渐渐稀少，偶尔驶过的车灯在湿漉漉的路面上拉出一道长长的反光，然后又迅速消失在下一个转角。"),
    ("mixed", "这个 API 的平均延迟已经优化到两百毫秒以内了，P99 也在一秒以下，非常不错。"),
    ("numeric", "本次会议共有 12 人参加，预算 3.5 万元，达标率 98.6%，比上季度提升了 2 个百分点。"),
    ("dialect", "咱们今儿个去哪儿耍？先把这袋东西提回屋头再说。"),
    ("service", "您好，请问有什么可以帮您的吗？"),
]


def apply_resource_limits(threads: int | None, lower_priority: bool = True) -> dict:
    """§4.3 资源约束: 限线程 + 进程降优先级。返回实际生效的记录。"""
    applied: dict = {"threads": None, "priority": "unchanged"}
    if threads and threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(threads)
        os.environ["MKL_NUM_THREADS"] = str(threads)
        try:
            import torch
            torch.set_num_threads(threads)
            applied["threads"] = threads
        except Exception:
            applied["threads"] = None
    if not lower_priority:
        return applied
    try:
        if sys.platform == "win32":
            import ctypes
            BELOW_NORMAL = 0x4000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL):
                applied["priority"] = "below_normal"
        else:
            os.nice(10)
            applied["priority"] = "nice+10"
    except Exception:
        pass
    return applied


def resource_peaks() -> dict:
    """进程内存峰值 (MB) + CUDA 显存峰值 (MB, 无 GPU 时为 null)。"""
    out: dict = {"ram_peak_mb": None, "vram_peak_mb": None}
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out["ram_peak_mb"] = round(peak / 1024, 1)  # Linux/mac KB; Windows=MB
        if sys.platform == "win32":
            out["ram_peak_mb"] = round(peak / (1024 * 1024), 1)
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            out["vram_peak_mb"] = round(
                torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    except Exception:
        pass
    return out


def gpu_info() -> dict | None:
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        props = torch.cuda.get_device_properties(0)
        return {"name": props.name, "vram_gb": round(props.total_memory / 2**30, 1),
                "cc": f"{props.major}.{props.minor}"}
    except Exception:
        return None


def sents_hash(sents: list[tuple[str, str]]) -> str:
    h = hashlib.sha256()
    for _, text in sents:
        h.update(text.encode("utf-8"))
    return h.hexdigest()[:16]


def _plan(args) -> dict:
    sents = [(k, t) for k, t in EVAL_SENTS][: args.limit or None]
    return {
        "tag": args.tag,
        "refs": list(args.ref),
        "device": "cpu" if args.cpu else "cuda",
        "threads": args.threads,
        "skip_stream": args.skip_stream,
        "sents": [{"kind": k, "text": t} for k, t in sents],
        "sents_sha256_16": sents_hash(sents),
        "expected_runtime": f"{len(args.ref)} 条件 × {len(sents)} 句 × "
                            f"{2 if not args.skip_stream else 1} 遍 (非流式+流式)",
    }


def run_condition(eng, ref: str, sents, wav_dir: Path, *, skip_stream: bool,
                  similarity_fn) -> dict:
    """单参考条件: 串行逐句 → 非流式 (RTF+SECS) → 流式 (TTFB)。"""
    import soundfile as sf

    rows: list[dict] = []
    ref = str(Path(ref).resolve())
    from adr.eval.probes import clip_ref
    ref = clip_ref(ref, wav_dir.name)

    for i, (kind, text) in enumerate(sents):
        row: dict = {"kind": kind}
        t0 = time.perf_counter()
        wav, sr = eng.synthesize(text, ref)
        wall = time.perf_counter() - t0
        audio_s = len(wav) / sr
        wav_path = wav_dir / f"p{i}_{kind}.wav"
        sf.write(str(wav_path), wav, sr)
        row["nonstream"] = {
            "wall_s": round(wall, 2), "audio_s": round(audio_s, 2),
            "rtf": round(wall / audio_s, 3) if audio_s > 0 else None,
        }
        if similarity_fn is not None:
            try:
                row["nonstream"]["secs"] = round(similarity_fn(ref, str(wav_path)), 4)
            except Exception as exc:
                row["nonstream"]["secs"] = None
                row["nonstream"]["secs_error"] = str(exc)[:120]
        if not skip_stream:
            t0 = time.perf_counter()
            t_first = None
            total_dur = 0.0
            n_chunks = 0
            for chunk, chunk_sr in eng.synthesize_stream(text, ref):
                if t_first is None:
                    t_first = time.perf_counter() - t0
                n_chunks += 1
                total_dur += len(chunk) / chunk_sr
            row["stream"] = {
                "ttfb_s": round(t_first, 3) if t_first is not None else None,
                "chunks": n_chunks,
                "audio_s": round(total_dur, 2),
                "wall_s": round(time.perf_counter() - t0, 2),
            }
        rows.append(row)
        print(f"  [{Path(ref).name}] 句{i + 1}/{len(sents)} ({kind}): "
              f"RTF={row['nonstream']['rtf']} SECS={row['nonstream'].get('secs')}",
              flush=True)
    return {"ref": ref, "sents": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ADR 评测基线套件 (§4.2/§4.3)")
    ap.add_argument("--ref", action="append", required=True,
                    help="参考音频 wav (可重复传多个条件)")
    ap.add_argument("--tag", default="default", help="报告标签 (文件名的一部分)")
    ap.add_argument("--cpu", action="store_true", help="引擎走 CPU")
    ap.add_argument("--threads", type=int, default=None,
                    help="限制 torch/OMP CPU 线程数 (§4.3)")
    ap.add_argument("--limit", type=int, default=None,
                    help="只跑前 N 句 (控制资源的小规模抽样)")
    ap.add_argument("--skip-stream", action="store_true", help="跳过流式 TTFB")
    ap.add_argument("--no-clip", action="store_true", help="不做 ref 裁剪")
    ap.add_argument("--keep-priority", action="store_true",
                    help="不降低进程优先级 (默认降低)")
    ap.add_argument("--dry-run", action="store_true",
                    help="只打印执行计划, 不加载引擎不合成")
    ap.add_argument("--out-dir", default=None,
                    help="产物目录 (默认 <repo>/output)")
    args = ap.parse_args(argv)

    out_root = Path(args.out_dir) if args.out_dir else REPO / "output"

    if args.no_clip:
        import adr.eval.probes as probes_mod
        probes_mod.clip_ref = lambda ref, tag: ref  # 干跑/信任输入时跳过

    plan = _plan(args)
    if args.dry_run:
        print(json.dumps({"plan": plan}, ensure_ascii=False, indent=2))
        return 0

    limits = {} if args.keep_priority else apply_resource_limits(args.threads)
    if args.threads and not args.keep_priority and not limits.get("threads"):
        # 优先级已降但线程没生效 (torch 未装等) — 记录即可, 不炸
        pass

    from adr.models.gsv_engine import GSVEngine, GSVEngineConfig
    eng = GSVEngine(GSVEngineConfig(device="cpu", half=False)) if args.cpu else GSVEngine()

    # 预热后再计量: 首句合成含 JIT/显存分配冷启动, 不预热会污染 RTF/TTFB 基线
    report_warmup = None
    if hasattr(eng, "warmup"):
        t0 = time.perf_counter()
        try:
            eng.warmup()
            report_warmup = round(time.perf_counter() - t0, 2)
            print(f"[eval] 引擎预热 {report_warmup}s", flush=True)
        except Exception as exc:
            print(f"[eval] 预热失败 (继续, 指标将含冷启动): {exc}", flush=True)

    from adr.eval.speaker_sim import similarity
    similarity_fn = similarity

    wav_root = out_root / "eval_baseline_wavs" / args.tag
    wav_root.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "schema": 1,
        "tag": args.tag,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "device": "cpu" if args.cpu else "cuda",
        "gpu": gpu_info(),
        "limits": limits,
        "sents_sha256_16": sents_hash([(k, t) for k, t in EVAL_SENTS]),
        "n_sents": len(EVAL_SENTS),
        "skip_stream": args.skip_stream,
        "warmup_s": report_warmup,
        "conditions": {},
    }
    try:
        import torch
        report["torch"] = torch.__version__
    except Exception:
        pass
    try:
        from adr.core import version as ver_mod
        report["adr_version"] = getattr(ver_mod, "VERSION", None) or "unknown"
    except Exception:
        report["adr_version"] = "unknown"

    for ref in args.ref:
        cond_name = Path(ref).stem
        print(f"[eval] 条件: {cond_name} ({ref})", flush=True)
        report["conditions"][cond_name] = run_condition(
            eng, ref, [(k, t) for k, t in EVAL_SENTS][: args.limit or None],
            wav_root, skip_stream=args.skip_stream, similarity_fn=similarity_fn)

    report["peaks"] = resource_peaks()
    # 汇总: 每条件 RTF/TTFB/SECS 均值, 供决策门直接比较
    for cond in report["conditions"].values():
        rtfs = [r["nonstream"]["rtf"] for r in cond["sents"]
                if r.get("nonstream", {}).get("rtf") is not None]
        secs = [r["nonstream"]["secs"] for r in cond["sents"]
                if r.get("nonstream", {}).get("secs") is not None]
        ttfbs = [r["stream"]["ttfb_s"] for r in cond["sents"]
                 if r.get("stream", {}).get("ttfb_s") is not None]
        import numpy as np
        cond["summary"] = {
            "rtf_mean": round(float(np.mean(rtfs)), 3) if rtfs else None,
            "secs_mean": round(float(np.mean(secs)), 4) if secs else None,
            "ttfb_mean_s": round(float(np.mean(ttfbs)), 3) if ttfbs else None,
        }

    out_json = out_root / f"eval_baseline_{args.tag}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"[eval] 报告: {out_json}  (wav: {wav_root})", flush=True)
    for name, cond in report["conditions"].items():
        s = cond.get("summary") or {}
        print(f"[eval] {name}: RTF={s.get('rtf_mean')} "
              f"SECS={s.get('secs_mean')} TTFB={s.get('ttfb_mean_s')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
