"""流式模式符号拖音诊断 (第二轮): 用户反馈拖音在流式复现, 且 nya~/en....
这类音译语气词也是嫌疑。

非流式矩阵 (probe_symbol_diag.py) 0/10 异常且符号被前端归一化 (—丢弃,
～→…), 故本轮全部走 synthesize_stream (流式切句路径不同)。
检测: 总音频时长 (2~4 字文本 >3s 即异常) + 首块 TTFB。
产物: 测试/symbol_diag/stream_report.json + wav
"""
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ["ADR_SEG_CACHE"] = "0"
os.environ["NUMBA_CACHE_DIR"] = str(REPO / ".numba_cache")

import numpy as np
import soundfile as sf
import torch

from adr.models.gsv_engine import GSVEngine

NORI_REF = r"F:\ADR_data\voices\nori\ref.wav"
VITS = str(REPO / "third_party" / "gpt_sovits" / "SoVITS_weights_v2" / "nori_e13_s325.pth")
OUT = REPO / "测试" / "symbol_diag"

TEXTS = [
    ("ctrl_hao", "好。"),
    ("ctrl_nya", "喵。"),
    ("nya_half", "nya~"),
    ("nya_full", "喵~"),
    ("en_dots5", "en....."),
    ("en_dots3", "嗯..."),
    ("wuwu_dash", "呜呜——"),
    ("hao_tilde", "好~"),
    ("wa_bang", "哇！好棒～"),
    ("en_ok", "OK~好的"),
]
SEEDS = (42, 7)


def main() -> int:
    report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
              "weights": "nori_e13_s325, cut3(流式), natural, streaming",
              "anomaly_threshold_s": 3.0, "rows": []}

    print("[sym2] 加载引擎...", flush=True)
    eng = GSVEngine()
    eng.warmup(vits_weights=VITS, ref_audio=NORI_REF)

    for tag, text in TEXTS:
        for seed in SEEDS:
            name = f"{tag}_s{seed}"
            wav_path = OUT / f"stream_{name}.wav"
            chunks, srs, t0, first_t = [], None, time.perf_counter(), None
            for chunk, sr in eng.synthesize_stream(
                    text, NORI_REF, vits_weights=VITS, head_seed=seed,
                    split_method="cut3", temperature=1.0, top_k=15,
                    speed_factor=1.0):
                if first_t is None:
                    first_t = time.perf_counter() - t0
                chunks.append(np.asarray(chunk))
                srs = sr
            audio = np.concatenate(chunks)
            dur = len(audio) / srs
            sf.write(str(wav_path), audio, srs)
            anomaly = dur > 3.0
            row = {"name": name, "text": text, "wav": str(wav_path),
                   "audio_s": round(dur, 2), "ttfb_s": round(first_t, 2),
                   "chunks": len(chunks), "anomaly": anomaly}
            report["rows"].append(row)
            print(f"  [{name}] {text!r} → {dur:.2f}s "
                  f"(ttfb {row['ttfb_s']}s, {len(chunks)}块) "
                  f"{'⚠异常' if anomaly else ''}", flush=True)

    rp = OUT / "stream_report.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    n_bad = sum(1 for r in report["rows"] if r["anomaly"])
    print(f"[sym2] 完成: {n_bad}/{len(report['rows'])} 异常, 报告: {rp}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
