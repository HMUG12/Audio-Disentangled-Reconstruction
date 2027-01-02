"""自举实验第二轮: 情绪文本 + prompt_text 匹配 双变量隔离。

第一轮盲听结论: boot 参考自身区分度 20~30%, 但路由到中性测试句后 <12%
(音准 95% 保持)。两个嫌疑变量:
  1. 中性测试句不激发情绪 (用户猜测 56% 概率)
  2. prompt-free 模式下 GPT 路不消费参考语义 (步骤 a 教训 1) — 自举参考
     的转写精确已知, 可零风险配 prompt_text
矩阵: 3 情绪测试句 × 3 条件 (baseline_orig / routed_free / routed_prompt),
同种子 seed=42, natural 参数 (隔离参考层效果, 不叠参数)。
产物: 测试/emotion_bootstrap/round2_*.wav + report.json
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
OUT = REPO / "测试" / "emotion_bootstrap"

# (情绪, 测试句, 自举参考, 自举参考转写 — 与 boot 参考逐字一致)
CASES = [
    ("元气", "诶嘿嘿～今天也要元气满满地出发咯！冲呀！",
     "boot_元气.wav",
     "哇！今天天气超级棒呀！阳光暖暖的，风轻轻的，我们出去玩吧！诶嘿嘿～"),
    ("哭腔", "呜……明明人家已经很努力了……为什么还是不行嘛……",
     "boot_温柔.wav",
     "别担心，慢慢来。累了就好好休息一下，喝口热水，一切都会好起来的。"),
    ("冷淡", "……知道了。资料放桌上。没事的话，我先走了。",
     "boot_冷淡.wav",
     "任务已接收。按既定流程执行，预计三十分钟内完成。完毕。"),
]


def main() -> int:
    report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
              "weights": "nori_e13_s325 (微调), seed=42, cut0, natural 参数", "rows": []}

    print("[r2] 加载引擎 + nori 微调权重...", flush=True)
    eng = GSVEngine()
    eng.warmup(vits_weights=VITS, ref_audio=NORI_REF)
    natural = get_style("natural")

    for tag, text, boot_name, boot_transcript in CASES:
        boot_ref = str(OUT / boot_name)
        for cond, ref, prompt in (
                ("baseline_orig", NORI_REF, ""),
                ("routed_free", boot_ref, ""),
                ("routed_prompt", boot_ref, boot_transcript),
        ):
            wav, sr = eng.synthesize(
                text, ref_audio=ref, vits_weights=VITS, prompt_text=prompt,
                seed=42, split_method="cut0",
                temperature=natural.temperature, top_k=natural.top_k,
                speed_factor=natural.speed)
            name = f"round2_{tag}_{cond}"
            wav_path = OUT / f"{name}.wav"
            sf.write(str(wav_path), wav, sr)
            row = {"name": name, "ref": Path(ref).name,
                   "prompt_len": len(prompt), "wav": str(wav_path),
                   "audio_s": round(len(wav) / sr, 2)}
            report["rows"].append(row)
            print(f"  [{name}] {row['audio_s']}s", flush=True)

    rp = OUT / "round2_report.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[r2] 完成, 报告: {rp}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
