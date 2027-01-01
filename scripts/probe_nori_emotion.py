"""nori 情感表现力测试: 4 条情绪文本 × 3 采样条件 (同文本同种子)。

变量: 文本本身 (情绪标记词) + style_presets 采样参数 (temperature/top_k/speed)。
条件: natural(默认) / matched(匹配情绪的预设) / contrast(反差预设)。
产物: 测试/emotion_nori/{emotion}_{cond}.wav + report.json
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
OUT = REPO / "测试" / "emotion_nori"

# (标签, 文本, 匹配预设, 反差预设)
CASES = [
    ("元气兴奋",
     "诶嘿嘿～今天也要元气满满地出发咯！冲呀！",
     "energetic", "moss"),
    ("三无冷淡",
     "……知道了。资料放桌上。没事的话，我先走了。",
     "moss", "energetic"),
    ("委屈哭腔",
     "呜……明明人家已经很努力了……为什么还是不行嘛……",
     "gentle", "moss"),
    ("愤怒爆发",
     "够了！别再把别人的忍让当成理所当然啊！",
     "energetic", "moss"),
]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                    "weights": "nori_e13_s325 (微调), seed=42, cut0, prompt-free",
                    "rows": []}

    print("[nori] 加载引擎 + nori 微调权重...", flush=True)
    eng = GSVEngine()
    eng.warmup(vits_weights=VITS, ref_audio=NORI_REF)

    for tag, text, matched, contrast in CASES:
        for cond, style_key in (("natural", "natural"),
                                ("matched", matched),
                                ("contrast", contrast)):
            p = get_style(style_key)
            wav_path = OUT / f"{tag}_{cond}.wav"
            t0 = time.perf_counter()
            wav, sr = eng.synthesize(
                text, ref_audio=NORI_REF, vits_weights=VITS,
                seed=42, split_method="cut0",
                temperature=p.temperature, top_k=p.top_k,
                speed_factor=p.speed)
            wall = time.perf_counter() - t0
            sf.write(str(wav_path), wav, sr)
            row = {"name": f"{tag}_{cond}", "style": style_key,
                   "temp": p.temperature, "top_k": p.top_k, "speed": p.speed,
                   "wav": str(wav_path), "wall_s": round(wall, 2),
                   "audio_s": round(len(wav) / sr, 2)}
            report["rows"].append(row)
            print(f"  [{tag}_{cond}] {style_key} "
                  f"(t={p.temperature} k={p.top_k} s={p.speed}) "
                  f"{row['audio_s']}s", flush=True)

    rp = OUT / "report.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[nori] 完成, 报告: {rp}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
