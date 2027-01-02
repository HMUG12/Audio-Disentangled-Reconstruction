"""步骤 b' 自举实验: 用合成音频充当情绪参考 (零录音素材路线)。

前提 (用户约束): 无法录制情绪演绎参考, 也没有现成素材 — 参考路由的
"多条情绪 ref" 必须换来源。本实验验证: 用现有档案 + matched 参数 + 情绪
文本合成 3 条 6~8s 演绎音频 (元气/温柔/冷淡), 存为自举参考; 再用自举参考
合成同一句中性文本, 与原参考输出对比。

判定:
- 音色保持: 自举输出的 SECS(vs 原ref) 与基线 SECS 差 ≤0.05
- 可懂门: 自举参考本身 ASR 重合率须高 (嘶哑教训 — 拿劣化音频当 ref 会放大)
- 情感幅度: 盲听 (产物给出)
产物: 测试/emotion_bootstrap/ + report.json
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

NORI_REF = r"F:\ADR_data\voices\nori\ref.wav"
VITS = str(REPO / "third_party" / "gpt_sovits" / "SoVITS_weights_v2" / "nori_e13_s325.pth")
OUT = REPO / "测试" / "emotion_bootstrap"
TEST_TEXT = "明天上午十点在会议室有一场项目评审，请提前准备相关材料。"

# 3 条自举演绎: (标签, 匹配预设, 长情绪文本 — 本身就是情绪标记, nori 实验 2 已验证)
BOOTSTRAP = [
    ("元气", "energetic",
     "哇！今天天气超级棒呀！阳光暖暖的，风轻轻的，我们出去玩吧！诶嘿嘿～"),
    ("温柔", "gentle",
     "别担心，慢慢来。累了就好好休息一下，喝口热水，一切都会好起来的。"),
    ("冷淡", "moss",
     "任务已接收。按既定流程执行，预计三十分钟内完成。完毕。"),
]


def _char_overlap(ref_text: str, hyp: str) -> float:
    r = set(re.sub(r"[\s，。！？,.!?～～]", "", ref_text))
    h = set(re.sub(r"[\s，。！？,.!?～～]", "", hyp))
    return round(len(r & h) / len(r), 2) if r else 0.0


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
              "weights": "nori_e13_s325 (微调), seed=42, cut0", "rows": []}

    print("[boot] 加载引擎 + nori 微调权重...", flush=True)
    eng = GSVEngine()
    eng.warmup(vits_weights=VITS, ref_audio=NORI_REF)

    from adr.data.asr import ASR, ASRConfig
    from adr.eval.speaker_sim import similarity
    asr = ASR(ASRConfig(language="zh", device="cpu", model_size="small"))

    # ── 阶段 1: 合成自举参考 + 可懂门 ──
    boot_refs = {}
    for tag, style_key, text in BOOTSTRAP:
        p = get_style(style_key)
        wav, sr = eng.synthesize(text, ref_audio=NORI_REF, vits_weights=VITS,
                                 seed=42, split_method="cut0",
                                 temperature=p.temperature, top_k=p.top_k,
                                 speed_factor=p.speed)
        wav_path = OUT / f"boot_{tag}.wav"
        if len(wav) > int(8.0 * sr):   # GSV 限 3~10s, 取前 8s 留安全边
            wav = wav[: int(8.0 * sr)]
        sf.write(str(wav_path), wav, sr)
        dur = len(wav) / sr
        asr_out = asr.transcribe(str(wav_path)).text
        overlap = _char_overlap(text, asr_out)
        secs_vs_orig = similarity(str(wav_path), NORI_REF)
        ok = 3.0 <= dur <= 10.0 and overlap >= 0.8
        boot_refs[tag] = str(wav_path)
        row = {"stage": "bootstrap_ref", "tag": tag, "style": style_key,
               "wav": str(wav_path), "audio_s": round(dur, 2),
               "asr_overlap": overlap, "secs_vs_orig_ref": round(secs_vs_orig, 3),
               "gate_ok": ok}
        report["rows"].append(row)
        print(f"  [boot_{tag}] {dur:.1f}s overlap={overlap:.2f} "
              f"SECS(vs原ref)={secs_vs_orig:.3f} {'✓' if ok else '✗门禁'}",
              flush=True)

    # ── 阶段 2: 自举参考当 ref 合成同句, 对比基线 ──
    conds = [("baseline_orig_ref", NORI_REF, get_style("natural"))]
    conds += [(f"routed_{tag}", path, get_style("natural"))
              for tag, path in boot_refs.items()]
    for name, ref, p in conds:
        wav, sr = eng.synthesize(TEST_TEXT, ref_audio=ref, vits_weights=VITS,
                                 seed=42, split_method="cut0",
                                 temperature=p.temperature, top_k=p.top_k,
                                 speed_factor=p.speed)
        wav_path = OUT / f"test_{name}.wav"
        sf.write(str(wav_path), wav, sr)
        secs = similarity(str(wav_path), NORI_REF)
        asr_out = asr.transcribe(str(wav_path)).text
        row = {"stage": "test_synth", "name": name, "ref": Path(ref).name,
               "wav": str(wav_path), "audio_s": round(len(wav) / sr, 2),
               "secs_vs_orig_ref": round(secs, 3), "asr_out": asr_out[:40]}
        report["rows"].append(row)
        print(f"  [test_{name}] {row['audio_s']}s "
              f"SECS(vs原ref)={secs:.3f}", flush=True)

    rp = OUT / "report.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[boot] 完成, 报告: {rp}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
