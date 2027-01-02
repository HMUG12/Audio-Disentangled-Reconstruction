"""嘶哑诊断: 隔离"系统播报_routed_moss 劣化"(12.4s 嘶哑+音色偏离)的变量。

盲听反馈: routed_moss 长句嘶哑偏离, 其余条件正常 → 嫌疑集中在
长句连续 AR 生成 (cut0 12.4s) × 低温采样 (moss 参数) × V2 参考。
矩阵 (同文本同句):
  1. V2_moss_cut0_s42    复现基线 (坏例)
  2. V2_moss_cut5_s42    只换切句 (cut5 分句生成)
  3. V2_moss_cut0_s100   只换种子
  4. V2_natural_cut0_s42 只换采样参数 (参数隔离)
  5. V1_moss_cut0_s42    只换参考 (参考隔离)
判据: ASR 字符重合率 + 时长 (嘶哑/漂移通常伴随乱码或异常时长)。
产物: 测试/emotion_route/diag_hoarse/*.wav + report.json
"""
import json
import os
import re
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

V1 = r"F:\ADR_data\voices\我的声音\ref.wav"
V2 = r"F:\ADR_data\voices\我的声音V2\ref.wav"
OUT = REPO / "测试" / "emotion_route" / "diag_hoarse"
TEXT = "强大的量子计算机，将在跨越星海的征途中，为您提供全时段运算支持。"

MOSS = get_style("moss")       # 0.65 / 10 / 1.0
NATURAL = get_style("natural")  # 1.0 / 15 / 1.0

ROWS = [
    ("V2_moss_cut0_s42", V2, MOSS, "cut0", 42),
    ("V2_moss_cut5_s42", V2, MOSS, "cut5", 42),
    ("V2_moss_cut0_s100", V2, MOSS, "cut0", 100),
    ("V2_natural_cut0_s42", V2, NATURAL, "cut0", 42),
    ("V1_moss_cut0_s42", V1, MOSS, "cut0", 42),
]


def _char_overlap(ref_text: str, hyp: str) -> float:
    r = set(re.sub(r"[\s，。！？,.!?]", "", ref_text))
    h = set(re.sub(r"[\s，。！？,.!?]", "", hyp))
    return round(len(r & h) / len(r), 2) if r else 0.0


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
              "text": TEXT, "rows": []}

    print("[diag] 加载引擎 (预训练底模)...", flush=True)
    eng = GSVEngine()
    eng.warmup(ref_audio=V1)

    from adr.data.asr import ASR, ASRConfig
    asr = ASR(ASRConfig(language="zh", device="cpu", model_size="small"))

    for name, ref, style, split, seed in ROWS:
        wav_path = OUT / f"{name}.wav"
        t0 = time.perf_counter()
        wav, sr = eng.synthesize(
            TEXT, ref_audio=ref, seed=seed, split_method=split,
            temperature=style.temperature, top_k=style.top_k,
            speed_factor=style.speed)
        wall = time.perf_counter() - t0
        sf.write(str(wav_path), wav, sr)
        out_text = asr.transcribe(str(wav_path)).text
        row = {"name": name, "ref": Path(ref).parent.name, "style": style.key,
               "split": split, "seed": seed, "wav": str(wav_path),
               "wall_s": round(wall, 2), "audio_s": round(len(wav) / sr, 2),
               "asr_out": out_text, "char_overlap": _char_overlap(TEXT, out_text)}
        report["rows"].append(row)
        print(f"  [{name}] {row['audio_s']}s overlap={row['char_overlap']:.2f} "
              f"asr_out={out_text[:36]!r}", flush=True)

    rp = OUT / "report.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[diag] 完成, 报告: {rp}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
