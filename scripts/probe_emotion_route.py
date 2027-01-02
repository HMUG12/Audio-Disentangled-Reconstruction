"""步骤 b 最小验证: 多情绪参考自动路由 (V1 自然 / V2 冷淡 成对参考)。

不写用户档案库 (不动 F:\\ADR_data) — 手工构造与 load_voice 同构的 meta dict,
直接走 route_emotion_ref 真实路由逻辑 + style_presets 采样参数 (两个杠杆叠加)。
每条文本 3 条件:
- default_v1:      无意图 (基线)            → V1 + natural 参数
- routed_natural:  意图"自然 日常聊天"      → 路由 V1 + natural 参数
- routed_moss:     意图"冷淡 理性 一本正经" → 路由 V2 + moss 参数
预训练底模, seed=42, cut0, prompt-free。
产物: 测试/emotion_route/{text}_{cond}.wav + report.json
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

from adr.models.emotion_router import route_emotion_ref
from adr.models.gsv_engine import GSVEngine
from adr.models.style_presets import get_style

V1 = r"F:\ADR_data\voices\我的声音\ref.wav"       # 自然演绎
V2 = r"F:\ADR_data\voices\我的声音V2\ref.wav"     # 冷淡/果断演绎 (同人同文案)
META = {
    "ref_audio": V1,
    "prompt_text": "",
    "emotion_refs": {
        "natural": {"ref": V1, "keywords": ["自然", "日常", "聊天"]},
        "moss": {"ref": V2, "keywords": ["冷淡", "理性", "机械", "无感情", "严肃"]},
    },
}

# (标签, 文本) — moss 人设 (AI 助手) 语气的两句
CASES = [
    ("系统播报", "强大的量子计算机，将在跨越星海的征途中，为您提供全时段运算支持。"),
    ("日程助手", "系统自检完成，所有模块运行正常。需要我为您安排今天的日程吗？"),
]


def main() -> int:
    OUT = REPO / "测试" / "emotion_route"
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
              "weights": "pretrained base (零样本), seed=42, cut0, prompt-free",
              "rows": []}

    print("[route] 加载引擎 + 预训练底模...", flush=True)
    eng = GSVEngine()
    eng.warmup(ref_audio=V1)

    ok_route = True
    for tag, text in CASES:
        for cond, intent in (("default_v1", ""),
                             ("routed_natural", "自然 日常聊天"),
                             ("routed_moss", "冷淡 理性 一本正经")):
            ent = route_emotion_ref(META, intent=intent) if intent else None
            routed_tag = None
            if ent:
                routed_tag = next(k for k, v in META["emotion_refs"].items()
                                  if v["ref"] == ent["ref"])
            ref = ent["ref"] if ent else META["ref_audio"]
            # 路由断言: 自然意图→V1, 冷淡意图→V2
            if intent and intent.startswith("自然") and routed_tag != "natural":
                ok_route = False
            if intent and intent.startswith("冷淡") and routed_tag != "moss":
                ok_route = False
            style = get_style("moss" if routed_tag == "moss" else "natural")
            wav_path = OUT / f"{tag}_{cond}.wav"
            t0 = time.perf_counter()
            wav, sr = eng.synthesize(
                text, ref_audio=ref, seed=42, split_method="cut0",
                temperature=style.temperature, top_k=style.top_k,
                speed_factor=style.speed)
            wall = time.perf_counter() - t0
            sf.write(str(wav_path), wav, sr)
            row = {"name": f"{tag}_{cond}", "intent": intent,
                   "routed": routed_tag or "(默认)", "ref": Path(ref).parent.name,
                   "style": style.key, "wav": str(wav_path),
                   "wall_s": round(wall, 2), "audio_s": round(len(wav) / sr, 2)}
            report["rows"].append(row)
            print(f"  [{tag}_{cond}] 路由→{row['routed']} {style.key} "
                  f"{row['audio_s']}s", flush=True)

    report["routing_ok"] = ok_route
    rp = OUT / "report.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[route] 完成, 路由断言 {'✓' if ok_route else '✗'}, 报告: {rp}", flush=True)
    return 0 if ok_route else 1


if __name__ == "__main__":
    sys.exit(main())
