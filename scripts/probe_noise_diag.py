"""噪音诊断: 定位交叉测试"全部噪音严重"的根因。

矩阵: ref ∈ {nori, V1, V2} × prompt ∈ {prompt-free, asr-small, asr-medium}
判据: 合成结果再用 ASR 转写 — 能认出原句 = 可懂(噪音轻); 乱码 = 噪音重。
产物: 测试/noise_diag/*.wav + noise_report.json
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

NORI = r"F:\ADR_data\voices\nori\ref.wav"
V1 = r"F:\ADR_data\voices\我的声音\ref.wav"
V2 = r"F:\ADR_data\voices\我的声音V2\ref.wav"
OUT = REPO / "测试" / "noise_diag"
TEXT = "今天下午三点有一个项目进度会，请各位准时参加。"


def asr_model(size: str):
    from adr.data.asr import ASR, ASRConfig
    return ASR(ASRConfig(language="zh", device="cpu", model_size=size))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "rows": []}

    print("[diag] ASR 转写 refs (small + medium)...", flush=True)
    transcripts = {}
    for tag, p in (("nori", NORI), ("V1", V1), ("V2", V2)):
        for size in ("small", "medium"):
            r = asr_model(size).transcribe(p)
            transcripts[(tag, size)] = r.text
            print(f"  {tag}[{size}]: {r.text!r} (conf={r.confidence:.2f})", flush=True)
    report["transcripts"] = {f"{k[0]}_{k[1]}": v for k, v in transcripts.items()}

    print("[diag] 加载引擎 (预训练底模)...", flush=True)
    eng = GSVEngine()
    eng.warmup()

    ref_asr = asr_model("small")   # 用于验证合成输出可懂度

    with eng._engine_lock():
        with eng._gsv_context():
            tts = eng._tts
            for tag, ref in (("nori", NORI), ("V1", V1), ("V2", V2)):
                for cond, prompt in (
                        ("free", ""),
                        ("asr_small", transcripts[(tag, "small")]),
                        ("asr_medium", transcripts[(tag, "medium")]),
                ):
                    name = f"{tag}_{cond}"
                    tts.set_ref_audio(ref)
                    inputs = {
                        "text": TEXT, "text_lang": "zh",
                        "ref_audio_path": ref,
                        "prompt_text": prompt, "prompt_lang": "zh",
                        "top_k": 15, "top_p": 1.0, "temperature": 1.0,
                        "seed": 42, "text_split_method": "cut0",
                        "streaming_mode": False, "parallel_infer": True,
                        "return_fragment": False, "fragment_interval": 0.3,
                    }
                    sr, audio = None, None
                    t0 = time.perf_counter()
                    for sr, audio in tts.run(inputs):
                        pass
                    wall = time.perf_counter() - t0
                    wav_path = OUT / f"{name}.wav"
                    a = np.asarray(audio, dtype=np.float32)
                    sf.write(str(wav_path), a, int(sr))
                    # 客观可懂度: 输出 ASR 后与原句的字符重合率
                    out_text = ref_asr.transcribe(str(wav_path)).text
                    overlap = _char_overlap(TEXT, out_text)
                    row = {"name": name, "wav": str(wav_path),
                           "prompt_len": len(prompt),
                           "audio_s": round(len(a) / sr, 2),
                           "wall_s": round(wall, 2),
                           "peak": round(float(np.abs(a).max()), 3),
                           "asr_out": out_text,
                           "char_overlap": overlap}
                    report["rows"].append(row)
                    print(f"  [{name}] overlap={overlap:.2f} "
                          f"asr_out={out_text[:40]!r}", flush=True)

    rp = OUT / "noise_report.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[diag] 完成, 报告: {rp}", flush=True)
    return 0


def _char_overlap(ref_text: str, hyp: str) -> float:
    """原句字符在 ASR 输出中的命中率 (粗可懂度)。"""
    import re
    r = set(re.sub(r"[\s，。！？,.!?]", "", ref_text))
    h = set(re.sub(r"[\s，。！？,.!?]", "", hyp))
    if not r:
        return 0.0
    return round(len(r & h) / len(r), 2)


if __name__ == "__main__":
    sys.exit(main())
