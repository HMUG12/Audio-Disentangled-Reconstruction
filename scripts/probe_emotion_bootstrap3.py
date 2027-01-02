"""自举第三轮: 参考层×参数层组合拳 + 细节打磨。

二轮盲听 (用户): 区别度 30~40% (prompt_text 匹配杠杆确认); 哭腔 routed_prompt
读太快 (温柔桶不适合哭腔); 元气 routed_prompt 丢了"诶嘿嘿～"笑声; 冷淡电音
= 训练素材问题 (机制无关)。
本轮:
  1. 新自举"伤心"桶 (哭腔专属, 慢语速 0.9) — 桶细化
  2. routed_prompt + matched 参数叠加 (参考层+参数层组合拳; 短句低温漂移
     风险低 — 嘶哑教训只出现在长句)
  3. 元气多 seed 打磨 (42/100/7) — 笑声"诶嘿嘿～"把握
产物: 测试/emotion_bootstrap/round3_*.wav + round3_report.json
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

from adr.data.asr import ASR, ASRConfig
from adr.models.gsv_engine import GSVEngine
from adr.models.style_presets import get_style

NORI_REF = r"F:\ADR_data\voices\nori\ref.wav"
VITS = str(REPO / "third_party" / "gpt_sovits" / "SoVITS_weights_v2" / "nori_e13_s325.pth")
OUT = REPO / "测试" / "emotion_bootstrap"

# 伤心桶自举: 哭腔文本 + 慢速 (桶细化 — 温柔桶节奏不适合哭腔)
SAD_BOOT_TEXT = "呜……真的好难过……明明已经很努力了，为什么还是做不到……"
SAD_PARAMS = dict(temperature=1.05, top_k=20, speed_factor=0.9)

TESTS = [
    # (标签, 测试句, 自举ref, 自举转写, matched参数, seeds)
    ("元气", "诶嘿嘿～今天也要元气满满地出发咯！冲呀！",
     "boot_元气.wav",
     "哇！今天天气超级棒呀！阳光暖暖的，风轻轻的，我们出去玩吧！诶嘿嘿～",
     dict(temperature=1.1, top_k=20, speed_factor=1.05), [42, 100, 7]),
    ("哭腔", "呜……明明人家已经很努力了……为什么还是不行嘛……",
     "boot_伤心.wav", SAD_BOOT_TEXT,
     dict(temperature=1.05, top_k=20, speed_factor=0.9), [42]),
    ("冷淡", "……知道了。资料放桌上。没事的话，我先走了。",
     "boot_冷淡.wav",
     "任务已接收。按既定流程执行，预计三十分钟内完成。完毕。",
     dict(temperature=0.65, top_k=10, speed_factor=1.0), [42]),
]


def _char_overlap(ref_text: str, hyp: str) -> float:
    r = set(re.sub(r"[\s，。！？,.!?～～……]", "", ref_text))
    h = set(re.sub(r"[\s，。！？,.!?～～……]", "", hyp))
    return round(len(r & h) / len(r), 2) if r else 0.0


def main() -> int:
    report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
              "weights": "nori_e13_s325 (微调), cut0, prompt匹配+参数叠加", "rows": []}

    print("[r3] 加载引擎...", flush=True)
    eng = GSVEngine()
    eng.warmup(vits_weights=VITS, ref_audio=NORI_REF)
    asr = ASR(ASRConfig(language="zh", device="cpu", model_size="small"))

    # ── 阶段 1: 自举"伤心"桶 ──
    sad_ref = OUT / "boot_伤心.wav"
    wav, sr = eng.synthesize(SAD_BOOT_TEXT, ref_audio=NORI_REF, vits_weights=VITS,
                             seed=42, split_method="cut0", **SAD_PARAMS)
    if len(wav) > int(8.0 * sr):
        wav = wav[: int(8.0 * sr)]
    sf.write(str(sad_ref), wav, sr)
    dur = len(wav) / sr
    ov = _char_overlap(SAD_BOOT_TEXT, asr.transcribe(str(sad_ref)).text)
    report["rows"].append({"stage": "bootstrap_ref", "tag": "伤心",
                           "wav": str(sad_ref), "audio_s": round(dur, 2),
                           "asr_overlap": ov})
    print(f"  [boot_伤心] {dur:.1f}s overlap={ov:.2f}", flush=True)

    # ── 阶段 2: 组合拳测试 ──
    for tag, text, boot_name, boot_transcript, p, seeds in TESTS:
        boot_ref = str(OUT / boot_name)
        for seed in seeds:
            wav, sr = eng.synthesize(
                text, ref_audio=boot_ref, vits_weights=VITS,
                prompt_text=boot_transcript, seed=seed, split_method="cut0",
                temperature=p["temperature"], top_k=p["top_k"],
                speed_factor=p["speed_factor"])
            name = f"round3_{tag}_combo_s{seed}"
            wav_path = OUT / f"{name}.wav"
            sf.write(str(wav_path), wav, sr)
            spd = p["speed_factor"]
            row = {"name": name, "ref": boot_name, "seed": seed,
                   "temp": p["temperature"], "top_k": p["top_k"],
                   "speed": spd, "wav": str(wav_path),
                   "audio_s": round(len(wav) / sr, 2)}
            report["rows"].append(row)
            print(f"  [{name}] {row['audio_s']}s", flush=True)

    rp = OUT / "round3_report.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[r3] 完成, 报告: {rp}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
