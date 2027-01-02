"""实验 1 (调研§五): 同文本多情绪盲听基线尺子。

协议: 固定句"真的，真的吗？" × 5 情绪(惊喜/怀疑/委屈/冷淡/生气) × 4 种子
= 20 条, 当前最优方案合成 (自举参考+精确prompt_text+matched参数)。
盲听匿名化: 确定性打乱 → t01..t20.wav; 答案 key 只进 ruler_report.json,
盲听记录表不带情绪信息。
判定 (调研): 瞎猜 20%; 目标安静组 55%+; 记录谁和谁总混。
产物: 测试/emotion_ruler/t01..t20.wav + 盲听记录表.md + ruler_report.json
"""
import json
import os
import random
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

NORI_REF = r"F:\ADR_data\voices\nori\ref.wav"
VITS = str(REPO / "third_party" / "gpt_sovits" / "SoVITS_weights_v2" / "nori_e13_s325.pth")
OUT = REPO / "测试" / "emotion_ruler"
TEST_TEXT = "真的，真的吗？"
SEEDS = (42, 100, 7, 1234)

# 缺失情绪的自举 (25~32 字, 与测试参数同款)
BOOT_NEW = [
    ("惊喜", "哇！居然是真的！太让人惊喜了，完全没想到会是这样，太棒了吧！",
     dict(temperature=1.15, top_k=20, speed_factor=1.05)),
    ("怀疑", "哈？真的假的？我怎么一点都不信呢，你再好好想想是不是搞错了？",
     dict(temperature=0.95, top_k=15, speed_factor=0.92)),
    ("生气", "喂！你怎么又迟到了！都说多少次了！下次真的不能再这样了！",
     dict(temperature=1.15, top_k=20, speed_factor=1.08)),
]

# 已有自举参考 (前三轮产物)
EXISTING = {
    "委屈": ("boot_伤心.wav",
             "呜……真的好难过……明明已经很努力了，为什么还是做不到……",
             dict(temperature=1.05, top_k=20, speed_factor=0.9)),
    "冷淡": ("boot_冷淡.wav",
             "任务已接收。按既定流程执行，预计三十分钟内完成。完毕。",
             dict(temperature=0.65, top_k=10, speed_factor=1.0)),
}


def _char_overlap(ref_text: str, hyp: str) -> float:
    r = set(re.sub(r"[\s，。！？,.!?～～……]", "", ref_text))
    h = set(re.sub(r"[\s，。！？,.!?～～……]", "", hyp))
    return round(len(r & h) / len(r), 2) if r else 0.0


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
              "weights": "nori_e13_s325, cut0, 自举参考+prompt匹配+matched参数",
              "test_text": TEST_TEXT, "boot_rows": [], "items": []}

    print("[ruler] 加载引擎...", flush=True)
    eng = GSVEngine()
    eng.warmup(vits_weights=VITS, ref_audio=NORI_REF)
    asr = ASR(ASRConfig(language="zh", device="cpu", model_size="small"))

    # ── 补齐缺失情绪的自举参考 (可懂门, 多 seed 择优) ──
    refs = {}
    for tag, text, p in BOOT_NEW:
        best = None
        for bs in (42, 7, 100):
            wav, sr = eng.synthesize(text, ref_audio=NORI_REF, vits_weights=VITS,
                                     seed=bs, split_method="cut0",
                                     temperature=p["temperature"],
                                     top_k=p["top_k"],
                                     speed_factor=p["speed_factor"])
            if len(wav) > int(8.0 * sr):
                wav = wav[: int(8.0 * sr)]
            ref_path = OUT / f"boot_{tag}.wav"
            sf.write(str(ref_path), wav, sr)
            ov = _char_overlap(text, asr.transcribe(str(ref_path)).text)
            if best is None or ov > best[0]:
                best = (ov, len(wav) / sr)
            if ov >= 0.75:
                break   # 足够好, 不再烧 seed
        ok = 3.0 <= best[1] <= 10.0 and best[0] >= 0.7
        refs[tag] = {"ref": str(ref_path), "prompt_text": text, "params": p}
        report["boot_rows"].append({"tag": tag, "audio_s": round(best[1], 2),
                                    "asr_overlap": best[0], "gate_ok": ok})
        print(f"  [boot_{tag}] {best[1]:.1f}s overlap={best[0]:.2f} "
              f"{'✓' if ok else '✗门禁'}", flush=True)
    for tag, (fname, text, p) in EXISTING.items():
        refs[tag] = {"ref": str(REPO / "测试" / "emotion_bootstrap" / fname),
                     "prompt_text": text, "params": p}

    # ── 合成 20 条 (5 情绪 × 4 种子) ──
    items = []
    for tag in ("惊喜", "怀疑", "委屈", "冷淡", "生气"):
        r = refs[tag]
        for seed in SEEDS:
            wav, sr = eng.synthesize(
                TEST_TEXT, ref_audio=r["ref"], vits_weights=VITS,
                prompt_text=r["prompt_text"], seed=seed, split_method="cut0",
                temperature=r["params"]["temperature"],
                top_k=r["params"]["top_k"],
                speed_factor=r["params"]["speed_factor"])
            sf.write(str(OUT / f"_tmp_{tag}_{seed}.wav"), wav, sr)
            items.append({"emotion": tag, "seed": seed,
                          "audio_s": round(len(wav) / sr, 2)})
            print(f"  [{tag}_s{seed}] {len(wav)/sr:.2f}s", flush=True)

    # ── 确定性打乱 → 匿名文件 t01..t20 (乱序与合成顺序解耦, 重跑同码) ──
    order = list(range(len(items)))
    random.Random(20270102).shuffle(order)
    codes = [None] * len(items)
    for code_i, item_i in enumerate(order, 1):
        codes[item_i] = f"t{code_i:02d}"
    key = []
    for item, code in zip(items, codes):
        item["code"] = code
        key.append({"code": code, "emotion": item["emotion"], "seed": item["seed"]})

    # 重新按 code 顺序逐条写盘需要重合成 (音频未保存) — 改为: 上面循环里
    # 先落盘到临时名, 这里重命名。为免重合成, 直接在合成循环里以 items
    # 顺序存 tmp, 此处 rename。
    for item, code in zip(items, codes):
        src = OUT / f"_tmp_{item['emotion']}_{item['seed']}.wav"
        src.replace(OUT / f"{code}.wav")   # 覆盖式: 重跑不留旧产物
        item["wav"] = str(OUT / f"{code}.wav")

    report["items"] = items
    report["key"] = key
    rp = OUT / "ruler_report.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    sheet = ["# 实验 1 盲听记录表 — 「真的，真的吗？」",
             "",
             "20 条音频 (t01~t20) 共 5 种情绪：**惊喜 / 怀疑 / 委屈 / 冷淡 / 生气**。",
             "每条: 五选一 (听不出就选最接近的) + 强烈程度 1~5 分。",
             "", "| 编号 | 情绪 (五选一) | 强烈度 (1-5) |", "|------|------|------|"]
    sheet += [f"| {code} | | |" for code in sorted(k["code"] for k in key)]
    (OUT / "盲听记录表.md").write_text("\n".join(sheet), encoding="utf-8")

    print(f"[ruler] 完成: 20 条已匿名化落盘, 记录表: {OUT / '盲听记录表.md'}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
