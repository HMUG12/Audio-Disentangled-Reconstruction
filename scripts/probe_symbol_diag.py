"""特殊符号拖音诊断: 验证"呜呜——/喵~ 等符号导致单音拖 5s+"。

用户盲听发现: 特殊符号可致单音拖 5s+ 不停 (roadmap §7b)。
探针: 短文本 (2~6 字) × 符号矩阵, 同种子, 检测合成时长异常
(2 字正常应 0.5~1.5s; >3s 即异常拖音)。
产物: 测试/symbol_diag/*.wav + report.json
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

import soundfile as sf
import torch

from adr.models.gsv_engine import GSVEngine
from adr.models.style_presets import get_style

NORI_REF = r"F:\ADR_data\voices\nori\ref.wav"
VITS = str(REPO / "third_party" / "gpt_sovits" / "SoVITS_weights_v2" / "nori_e13_s325.pth")
OUT = REPO / "测试" / "symbol_diag"

TEXTS = [
    ("ctrl_好", "好。"),                     # 无符号对照
    ("ctrl_喵", "喵。"),                     # 无符号语气词对照
    ("tilde_half", "喵~"),                   # 半角波浪
    ("tilde_full", "喵～"),                  # 全角波浪
    ("dash_em2", "呜呜——"),                  # 双全角破折
    ("dash_em1", "呜呜—"),                   # 单全角破折
    ("dash_ascii2", "呜呜--"),               # 双半角连字
    ("ellipsis", "嗯……"),                    # 中文省略号
    ("dots3", "嗯..."),                      # 三半角点
    ("excl_tilde", "哇——！好棒～"),          # 组合符号
]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
              "weights": "nori_e13_s325, seed=42, cut0, natural",
              "anomaly_threshold_s": 3.0, "rows": []}
    p = get_style("natural")

    print("[sym] 加载引擎...", flush=True)
    eng = GSVEngine()
    eng.warmup(vits_weights=VITS, ref_audio=NORI_REF)

    for tag, text in TEXTS:
        wav, sr = eng.synthesize(text, ref_audio=NORI_REF, vits_weights=VITS,
                                 seed=42, split_method="cut0",
                                 temperature=p.temperature, top_k=p.top_k,
                                 speed_factor=p.speed)
        dur = len(wav) / sr
        wav_path = OUT / f"{tag}.wav"
        sf.write(str(wav_path), wav, sr)
        anomaly = dur > 3.0
        row = {"name": tag, "text": text, "wav": str(wav_path),
               "audio_s": round(dur, 2), "anomaly": anomaly}
        report["rows"].append(row)
        print(f"  [{tag}] {text!r} → {dur:.2f}s {'⚠异常' if anomaly else ''}",
              flush=True)

    rp = OUT / "report.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    n_bad = sum(1 for r in report["rows"] if r["anomaly"])
    print(f"[sym] 完成: {n_bad}/{len(report['rows'])} 异常, 报告: {rp}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
