"""实验 4 (调研§五): 批量造情绪参考候选, 韵律指标粗筛 (委屈/生气修复 0/4)。

靶子情绪: 委屈 (0/4) / 生气 (0/4) — 尺子基线暴露的自举桶不带情绪。
每情绪: 4 文本模板 × 4 seed × 2 参数档 = 16 候选 → ASR 可懂门 → 韵律指标
(响度/包络起伏/停顿占比/时长 — 纯 numpy, 免 parselmouth) 粗筛排序。
最终人耳定稿 (调研: 每类取前 2), 交用户盲听挑桶。
产物: 测试/emotion_select/{委屈,生气}/cand_*.wav + select_report.json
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

import numpy as np
import soundfile as sf
import torch

from adr.data.asr import ASR, ASRConfig
from adr.models.gsv_engine import GSVEngine

NORI_REF = r"F:\ADR_data\voices\nori\ref.wav"
VITS = str(REPO / "third_party" / "gpt_sovits" / "SoVITS_weights_v2" / "nori_e13_s325.pth")
OUT = REPO / "测试" / "emotion_select"

# 文本模板 × 参数档 (4×4×2 = 32 合成/情绪? 不对, 见下; 4模板×2档=8组×4seed=32)
# 控制总量: 每情绪 4 模板 × 4 参数档 × 1 seed? 调研说 16 条/情绪 → 4模板×4seed×1档
# 用已探明的参数档 + 4 文本模板 × 4 seed = 16 候选。
EMOTION_POOLS = {
    "委屈": {
        "params": dict(temperature=1.05, top_k=20, speed_factor=0.9),
        "texts": [
            "呜……真的很难过……明明已经很努力了，为什么还是不行……",
            "呜呜……人家已经尽力了，为什么还是这样对我……好委屈……",
            "呜……你知道吗，听到这句话，我真的很难受……",
            "为什么要这样……明明说好一起的……呜呜……",
        ],
    },
    "生气": {
        "params": dict(temperature=1.15, top_k=20, speed_factor=1.08),
        "texts": [
            "喂！你怎么又这样！都说多少次了！不要再惹我生气！",
            "够了！别再把别人的忍让当成理所当然！",
            "你到底想怎么样！一次两次三次，真当我没脾气吗！",
            "气死我了！你最好马上道歉，不然我真的要发火了！",
        ],
    },
}
SEEDS = (42, 100, 7, 1234)


def _char_overlap(ref_text: str, hyp: str) -> float:
    r = set(re.sub(r"[\s，。！？,.!?～～……]", "", ref_text))
    h = set(re.sub(r"[\s，。！？,.!?～～……]", "", hyp))
    return round(len(r & h) / len(r), 2) if r else 0.0


def _prosody(wav, sr: int) -> dict:
    """纯 numpy 韵律代理指标: 响度 / 包络起伏 / 停顿占比 (免 parselmouth)。"""
    frame = int(0.03 * sr)
    n = len(wav) // frame
    if n < 4:
        return {"rms": 0.0, "mod_idx": 0.0, "sil_ratio": 0.0}
    x = wav[: n * frame].reshape(n, frame).astype("float64")
    rms = np.sqrt((x ** 2).mean(axis=1))
    eps = 1e-9
    return {
        "rms": round(float(rms.mean()), 4),
        "mod_idx": round(float(rms.std() / (rms.mean() + eps)), 3),  # 起伏指数
        "sil_ratio": round(float((rms < rms.max() * 0.05).mean()), 3),  # 停顿占比
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
              "weights": "nori_e13_s325, cut0", "candidates": []}

    print("[sel] 加载引擎...", flush=True)
    eng = GSVEngine()
    eng.warmup(vits_weights=VITS, ref_audio=NORI_REF)
    asr = ASR(ASRConfig(language="zh", device="cpu", model_size="small"))

    for emo, pool in EMOTION_POOLS.items():
        odir = OUT / emo
        odir.mkdir(exist_ok=True)
        p = pool["params"]
        for ti, text in enumerate(pool["texts"], 1):
            for seed in SEEDS:
                wav, sr = eng.synthesize(text, ref_audio=NORI_REF,
                                         vits_weights=VITS, seed=seed,
                                         split_method="cut0",
                                         temperature=p["temperature"],
                                         top_k=p["top_k"],
                                         speed_factor=p["speed_factor"])
                if len(wav) > int(9.0 * sr):
                    wav = wav[: int(9.0 * sr)]
                name = f"cand_t{ti}_s{seed}"
                wav_path = odir / f"{name}.wav"
                sf.write(str(wav_path), wav, sr)
                dur = len(wav) / sr
                ov = _char_overlap(text, asr.transcribe(str(wav_path)).text)
                pass_gate = 3.0 <= dur <= 9.0 and ov >= 0.7
                pros = _prosody(wav, sr)
                row = {"emotion": emo, "name": name, "text_idx": ti,
                       "seed": seed, "audio_s": round(dur, 2),
                       "asr_overlap": ov, "pass_gate": pass_gate, **pros,
                       "wav": str(wav_path)}
                report["candidates"].append(row)
                print(f"  [{emo} {name}] {dur:.1f}s ov={ov:.2f} "
                      f"rms={pros['rms']:.3f} mod={pros['mod_idx']} "
                      f"sil={pros['sil_ratio']} {'✓' if pass_gate else '✗'}",
                      flush=True)

    # 粗筛: 过门是硬前提 (+10), 情绪特征做次级排序 (委屈→停顿多/轻,
    # 生气→起伏大), 时长只做弱惩罚 — 过门候选必须排在未过门之前。
    for emo in EMOTION_POOLS:
        cands = [c for c in report["candidates"] if c["emotion"] == emo]
        for c in cands:
            c["rank_score"] = round(
                (10.0 if c["pass_gate"] else 0.0)
                + ((3.0 * c["mod_idx"]) if emo == "生气"
                   else (2.0 * c["sil_ratio"] - 0.2 * c["audio_s"])),
                3)
        cands.sort(key=lambda c: -c["rank_score"])
        report[f"top_{emo}"] = [c["name"] + ("✓" if c["pass_gate"] else "✗")
                                for c in cands[:2]]
        print(f"[sel] {emo} top2(粗筛): "
              f"{', '.join(report[f'top_{emo}'])}", flush=True)

    rp = OUT / "select_report.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[sel] 完成, 报告: {rp}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())