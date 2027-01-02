"""生气 A/B: 桶 × 参数双变量 (用户诊断: 生气要快+重+反问感, 现版强度仅 1~2 分)。

变体:
  A: t4_s100 桶 + 现参数 (1.15/20/1.08) — 复测现状
  B: t4_s100 桶 + 加强参数 (1.20/20/1.15) — 更快更冲
  C: t1_s1234 桶 + 现参数 — 质问体文本 (反问感)
  D: t1_s1234 桶 + 加强参数 — 组合拳
× 2 seed (42/100) = 8 条匿名 a01~a08。
盲听: 每条打"生气感"1~5 分, 按均分排名。
产物: 测试/emotion_ruler2/angry_ab/a01..a08.wav + 生气AB记录表.md + ab_report.json
"""
import json
import os
import random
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

NORI_REF = r"F:\ADR_data\voices\nori\ref.wav"
VITS = str(REPO / "third_party" / "gpt_sovits" / "SoVITS_weights_v2" / "nori_e13_s325.pth")
OUT = REPO / "测试" / "emotion_ruler2" / "angry_ab"
TEST_TEXT = "真的，真的吗？"

T4 = r"E:\新创意构思\新建文件夹\ADR\测试\emotion_select\生气\cand_t4_s100.wav"
T4_TEXT = "气死我了！你最好马上道歉，不然我真的要发火了！"
T1 = r"E:\新创意构思\新建文件夹\ADR\测试\emotion_select\生气\cand_t1_s1234.wav"
T1_TEXT = "喂！你怎么又这样！都说多少次了！不要再惹我生气！"

VARIANTS = {
    "A": dict(ref=T4, prompt_text=T4_TEXT,
              params=dict(temperature=1.15, top_k=20, speed_factor=1.08)),
    "B": dict(ref=T4, prompt_text=T4_TEXT,
              params=dict(temperature=1.20, top_k=20, speed_factor=1.15)),
    "C": dict(ref=T1, prompt_text=T1_TEXT,
              params=dict(temperature=1.15, top_k=20, speed_factor=1.08)),
    "D": dict(ref=T1, prompt_text=T1_TEXT,
              params=dict(temperature=1.20, top_k=20, speed_factor=1.15)),
}
SEEDS = (42, 100)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
              "test_text": TEST_TEXT, "key": []}

    print("[ab] 加载引擎...", flush=True)
    eng = GSVEngine()
    eng.warmup(vits_weights=VITS, ref_audio=NORI_REF)

    items = []
    for vk, cfg in VARIANTS.items():
        for seed in SEEDS:
            wav, sr = eng.synthesize(
                TEST_TEXT, ref_audio=cfg["ref"], vits_weights=VITS,
                prompt_text=cfg["prompt_text"], seed=seed, split_method="cut0",
                temperature=cfg["params"]["temperature"],
                top_k=cfg["params"]["top_k"],
                speed_factor=cfg["params"]["speed_factor"])
            tmp = OUT / f"_tmp_{vk}_{seed}.wav"
            sf.write(str(tmp), wav, sr)
            items.append({"variant": vk, "seed": seed,
                          "audio_s": round(len(wav) / sr, 2)})
            print(f"  [{vk}_s{seed}] {len(wav)/sr:.2f}s", flush=True)

    order = list(range(len(items)))
    random.Random(20270102).shuffle(order)
    codes = [None] * len(items)
    for i, item_i in enumerate(order, 1):
        codes[item_i] = f"a{i:02d}"
    for item, code in zip(items, codes):
        (OUT / f"_tmp_{item['variant']}_{item['seed']}.wav").replace(
            OUT / f"{code}.wav")
        item["code"] = code
        report["key"].append({"code": code, "variant": item["variant"],
                              "seed": item["seed"]})

    rp = OUT / "ab_report.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    sheet = ["# 生气 A/B 记录表 — 「真的，真的吗？」",
             "",
             "8 条音频 (a01~a08)，4 种生气配方的盲听对比。",
             "每条打 **生气感 1~5 分**（1=完全没生气感，5=非常愤怒）。", "",
             "| 编号 | 生气感 (1-5) | 备注(可选) |", "|------|------|------|"]
    sheet += [f"| {k['code']} | | |"
              for k in sorted(report["key"], key=lambda x: x["code"])]
    (OUT / "生气AB记录表.md").write_text("\n".join(sheet), encoding="utf-8")

    print(f"[ab] 完成: 8 条匿名落盘, 记录表: {OUT / '生气AB记录表.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
