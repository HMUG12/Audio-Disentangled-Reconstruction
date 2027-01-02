"""实验 4 收尾: 新桶替换后重测委屈/生气 (8 条匿名, 对照 0/4 基线)。

定稿 (用户人耳 ∩ 可懂门): 委屈=emotion_select/委屈/cand_t1_s42 (ov 0.95),
生气=emotion_select/生气/cand_t4_s100 (ov 0.89, t1_s100 用户标电音排除)。
合成「真的，真的吗？」× 2 情绪 × 4 种子 = 8 条, 匿名 r01~r08。
判定: 委屈/生气能否从 0/4 爬起; 总正确率对照 45% 基线 (±4 条新数据并入
旧 12 条情绪未变项可估新总基线, 但严格对照用本轮 8 条独立算)。
产物: 测试/emotion_ruler2/r01..r08.wav + 盲听记录表2.md + ruler2_report.json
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
OUT = REPO / "测试" / "emotion_ruler2"
TEST_TEXT = "真的，真的吗？"
SEEDS = (42, 100, 7, 1234)

EMOTIONS = {
    "委屈": {
        "ref": r"E:\新创意构思\新建文件夹\ADR\测试\emotion_select\委屈\cand_t1_s42.wav",
        "prompt_text": "呜……真的很难过……明明已经很努力了，为什么还是不行……",
        "params": dict(temperature=1.05, top_k=20, speed_factor=0.9),
    },
    "生气": {
        "ref": r"E:\新创意构思\新建文件夹\ADR\测试\emotion_select\生气\cand_t4_s100.wav",
        "prompt_text": "气死我了！你最好马上道歉，不然我真的要发火了！",
        "params": dict(temperature=1.15, top_k=20, speed_factor=1.08),
    },
}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
              "weights": "nori_e13_s325, cut0, 定稿自举参考+prompt匹配+matched参数",
              "test_text": TEST_TEXT, "items": [], "key": []}

    print("[r2] 加载引擎...", flush=True)
    eng = GSVEngine()
    eng.warmup(vits_weights=VITS, ref_audio=NORI_REF)

    items = []
    for tag, cfg in EMOTIONS.items():
        for seed in SEEDS:
            wav, sr = eng.synthesize(
                TEST_TEXT, ref_audio=cfg["ref"], vits_weights=VITS,
                prompt_text=cfg["prompt_text"], seed=seed, split_method="cut0",
                temperature=cfg["params"]["temperature"],
                top_k=cfg["params"]["top_k"],
                speed_factor=cfg["params"]["speed_factor"])
            tmp = OUT / f"_tmp_{tag}_{seed}.wav"
            sf.write(str(tmp), wav, sr)
            items.append({"emotion": tag, "seed": seed,
                          "audio_s": round(len(wav) / sr, 2)})
            print(f"  [{tag}_s{seed}] {len(wav)/sr:.2f}s", flush=True)

    order = list(range(len(items)))
    random.Random(20270102).shuffle(order)
    codes = [None] * len(items)
    for i, item_i in enumerate(order, 1):
        codes[item_i] = f"r{i:02d}"
    for item, code in zip(items, codes):
        (OUT / f"_tmp_{item['emotion']}_{item['seed']}.wav").replace(
            OUT / f"{code}.wav")
        item["code"] = code
        report["key"].append({"code": code, "emotion": item["emotion"],
                              "seed": item["seed"]})
    report["items"] = items

    rp = OUT / "ruler2_report.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    sheet = ["# 盲听记录表 2 — 新桶复测（真的，真的吗？）",
             "",
             "8 条音频 (r01~r08) 只有 **委屈 / 生气** 两种情绪，二选一。",
             "每条: 二选一 + 强烈程度 1~5 分。", "",
             "| 编号 | 情绪 (委屈/生气) | 强烈度 (1-5) |", "|------|------|------|"]
    sheet += [f"| {k['code']} | | |" for k in sorted(report["key"],
                                                     key=lambda x: x["code"])]
    (OUT / "盲听记录表2.md").write_text("\n".join(sheet), encoding="utf-8")

    print(f"[r2] 完成: 8 条匿名落盘, 记录表: {OUT / '盲听记录表2.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
