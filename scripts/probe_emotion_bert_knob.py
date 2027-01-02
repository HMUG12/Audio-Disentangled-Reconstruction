"""实验 3+2 (调研§五): BERT 语义旋钮 × 停顿结构 — 攻"真的吗=好奇感"。

A/B 结论: 桶/参数杠杆到顶 (最佳 2.0/5, 全部"偏向好奇感") — BERT 字面语义
通道在赢 (调研§二.2: 中文 BERT 特征直通 GPT)。
条件 (配方 A: t4_s100 桶 + 1.15/20/1.08):
  base  「真的，真的吗？」      bert ×1.0 (复刻 a07 现状)
  pause 「真的？……真的吗？」   bert ×1.0 (停顿结构, 零代码)
  half  「真的，真的吗？」      bert ×0.5 (语义减半)
  zero  「真的，真的吗？」      bert ×0.0 (语义归零 — 参考全权)
  combo 「真的？……真的吗？」   bert ×0.0 (停顿+归零组合)
× 2 seed = 10 条匿名 b01~b10。盲听: 生气感 1~5 + 备注。
实现: 实例级 monkeypatch tts.text_preprocessor.get_bert_feature (探针内,
不动产品代码); ADR_SEG_CACHE=0 防缓存串味。
产物: 测试/emotion_bert/b01..b10.wav + bert_sheet.md + bert_report.json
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

NORI_REF = r"F:\ADR_data\voices\nori\ref.wav"
VITS = str(REPO / "third_party" / "gpt_sovits" / "SoVITS_weights_v2" / "nori_e13_s325.pth")
OUT = REPO / "测试" / "emotion_bert"

REF = r"E:\新创意构思\新建文件夹\ADR\测试\emotion_select\生气\cand_t4_s100.wav"
REF_TEXT = "气死我了！你最好马上道歉，不然我真的要发火了！"
PARAMS = dict(temperature=1.15, top_k=20, speed_factor=1.08)

CONDS = [
    ("base", "真的，真的吗？", 1.0),
    ("pause", "真的？……真的吗？", 1.0),
    ("half", "真的，真的吗？", 0.5),
    ("zero", "真的，真的吗？", 0.0),
    ("combo", "真的？……真的吗？", 0.0),
]
SEEDS = (42, 100)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
              "recipe": "t4_s100 + 1.15/20/1.08", "key": []}

    print("[bert] 加载引擎...", flush=True)
    eng = GSVEngine()
    eng.warmup(vits_weights=VITS, ref_audio=NORI_REF)

    tp = eng._tts.text_preprocessor
    orig_feat = tp.get_bert_feature

    def scaled(text, word2ph, _k=1.0):
        f = orig_feat(text, word2ph)
        return f * _k if _k else torch.zeros_like(f)

    items = []
    for name, text, k in CONDS:
        tp.get_bert_feature = (lambda t, w, _k=k: scaled(t, w, _k))
        for seed in SEEDS:
            wav, sr = eng.synthesize(text, ref_audio=REF, vits_weights=VITS,
                                     prompt_text=REF_TEXT, seed=seed,
                                     split_method="cut0", **PARAMS)
            tmp = OUT / f"_tmp_{name}_{seed}.wav"
            sf.write(str(tmp), wav, sr)
            items.append({"cond": name, "bert_scale": k, "seed": seed,
                          "audio_s": round(len(wav) / sr, 2)})
            print(f"  [{name}_s{seed}] bert×{k} {len(wav)/sr:.2f}s", flush=True)
    tp.get_bert_feature = orig_feat   # 还原, 不留补丁

    order = list(range(len(items)))
    import random
    random.Random(20270102).shuffle(order)
    codes = [None] * len(items)
    for i, item_i in enumerate(order, 1):
        codes[item_i] = f"b{i:02d}"
    for item, code in zip(items, codes):
        (OUT / f"_tmp_{item['cond']}_{item['seed']}.wav").replace(
            OUT / f"{code}.wav")
        item["code"] = code
        report["key"].append({"code": code, **item})

    rp = OUT / "bert_report.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    sheet = ["# BERT 旋钮盲听 — 生气感对比",
             "",
             "10 条音频 (b01~b10)，同一配方不同语义强度。",
             "每条打 **生气感 1~5 分** + 一句话备注 (听到什么感觉)。", "",
             "| 编号 | 生气感 (1-5) | 备注 |", "|------|------|------|"]
    sheet += [f"| {k['code']} | | |"
              for k in sorted(report["key"], key=lambda x: x["code"])]
    (OUT / "bert_sheet.md").write_text("\n".join(sheet), encoding="utf-8")

    print(f"[bert] 完成: 10 条匿名落盘, 记录表: {OUT / 'bert_sheet.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
