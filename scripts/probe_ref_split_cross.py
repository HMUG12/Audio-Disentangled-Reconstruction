"""步骤 a 决定性交叉测试: GPT 路与 SoVITS 路参考拆分 (emotion-steering-gsv-spec.md §二.a)。

设计: 预训练底模 (权重恒定), 同一人两条演绎 ref —
  V1 = F:/ADR_data/voices/我的声音/ref.wav    (自然演绎)
  V2 = F:/ADR_data/voices/我的声音V2/ref.wav  (冷淡: 无感情/绝对理性)
4 组合 × 3 句中性文本, seed=42:
  C1 GPT=V1 SoVITS=V1 (基线自然) / C2 GPT=V2 SoVITS=V2 (基线冷淡)
  C3 GPT=V2 SoVITS=V1 (拆) / C4 GPT=V1 SoVITS=V2 (拆)
判读: SECS(输出 vs V1/V2) 定量音色归属; 盲听判情绪/语调归属。

产物: 测试/emotion_cross/*.wav + 测试/emotion_cross/cross_report.json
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

V1 = r"F:\ADR_data\voices\我的声音\ref.wav"
V2 = r"F:\ADR_data\voices\我的声音V2\ref.wav"
OUT = REPO / "测试" / "emotion_cross"

# 中性信息文本 (情绪只能来自参考, 不能来自字面)
SENTS = [
    "今天下午三点有一个项目进度会，请各位准时参加。",
    "我们把参数调好之后，整体效果会稳定很多。",
    "这个方案的优势是成本低，而且后续容易维护。",
]
COMBOS = [
    ("C1_gptV1_sovV1", V1, V1),
    ("C2_gptV2_sovV2", V2, V2),
    ("C3_gptV2_sovV1", V2, V1),   # GPT 吃冷淡, SoVITS 吃自然
    ("C4_gptV1_sovV2", V1, V2),   # GPT 吃自然, SoVITS 吃冷淡
]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
              "weights": "pretrained base (零样本), seed=42, cut0",
              "combos": {}}

    # prompt_text 必须与 ref 音频内容匹配 (错配→杂音/截断, 见 noise_diag)。
    # ASR 转写仅作底稿, 这里人工校正 (V2 繁体/错字修正, ASR-medium 底稿)。
    transcripts = {
        "V1": "强大的量子计算机，将在跨越星海的征途中，为您提供全时段运算支持。",
        "V2": "人类迄今为止算力最强大的量子计算机，将在跨越星海的征途中。",
    }
    print(f"[cross] 校正后转写: {transcripts}", flush=True)
    report["transcripts"] = transcripts

    print("[cross] 加载引擎 (预训练底模)...", flush=True)
    eng = GSVEngine()
    eng.warmup()

    from adr.eval.speaker_sim import similarity

    # 偏置为全局状态 (_set_ref_spec 改 prompt_cache) — 全程持引擎锁
    with eng._engine_lock():
        with eng._gsv_context():
            tts = eng._tts
            for name, gpt_ref, sov_ref in COMBOS:
                gpt_key = "V1" if gpt_ref == V1 else "V2"
                prompt_text = transcripts[gpt_key]
                rows = []
                print(f"[cross] {name}: GPT={Path(gpt_ref).parent.name} "
                      f"SoVITS={Path(sov_ref).parent.name}", flush=True)
                tts.set_ref_audio(gpt_ref)
                if sov_ref != gpt_ref:
                    tts._set_ref_spec(sov_ref)    # 只换 SoVITS 路
                try:
                    for i, text in enumerate(SENTS):
                        inputs = {
                            "text": text, "text_lang": "zh",
                            "ref_audio_path": gpt_ref,
                            "prompt_text": prompt_text, "prompt_lang": "zh",
                            "top_k": 15, "top_p": 1.0, "temperature": 1.0,
                            "seed": 42, "text_split_method": "cut0",
                            "streaming_mode": False, "parallel_infer": True,
                            "return_fragment": False, "fragment_interval": 0.3,
                        }
                        t0 = time.perf_counter()
                        sr, audio = None, None
                        for sr, audio in tts.run(inputs):
                            pass
                        wall = time.perf_counter() - t0
                        a = np.asarray(audio, dtype=np.float32)
                        # 与引擎同款归一化 (gsv_engine 流式 worker): run() 原始
                        # 输出是 int16 刻度, 不归一化写 float wav 会整体削波
                        if np.abs(a).max() > 1.5:
                            a = a / 32768.0
                        wav_path = OUT / f"{name}_s{i + 1}.wav"
                        sf.write(str(wav_path), a, int(sr))
                        row = {"wav": str(wav_path), "wall_s": round(wall, 2),
                               "audio_s": round(len(a) / sr, 2)}
                        # 音色归属: 输出与两条 ref 的 SECS
                        row["secs_vs_V1"] = round(similarity(V1, str(wav_path)), 4)
                        row["secs_vs_V2"] = round(similarity(V2, str(wav_path)), 4)
                        rows.append(row)
                        print(f"  s{i + 1}: wall={row['wall_s']}s "
                              f"SECS V1={row['secs_vs_V1']} V2={row['secs_vs_V2']}",
                              flush=True)
                finally:
                    if sov_ref != gpt_ref:
                        tts._set_ref_spec(gpt_ref)   # 还原 SoVITS 路
                s1 = sum(r["secs_vs_V1"] for r in rows) / len(rows)
                s2 = sum(r["secs_vs_V2"] for r in rows) / len(rows)
                report["combos"][name] = {"prompt_text": prompt_text,
                                          "rows": rows,
                                          "mean_secs_vs_V1": round(s1, 4),
                                          "mean_secs_vs_V2": round(s2, 4)}
                print(f"  -> 均值 SECS V1={s1:.4f} V2={s2:.4f}", flush=True)

    rp = OUT / "cross_report.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[cross] 完成, 报告: {rp}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
