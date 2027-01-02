"""情绪参考路由 (规范步骤 b) — 档案绑定多条带情绪标签的 ref, 按意图自动路由。

定位 (emotion-steering-gsv-spec.md §五): style_presets 管分档风格 (采样参数,
+30% 已盲听验证), 本模块管"参考带动情绪" (换底子, 上限最高), 引导向量补
"连续强度旋钮" (步骤 c, 未做)。

路由信号是单个意图串, 两级匹配:
1. 显式 tag 精确命中 (大小写不敏感) — "moss" 这类确定指令
2. 关键词子串计数打分 — "冷淡 理性一点" 这类自然语言描述, 对每条 entry 的
   keywords + 标签名计分, 最高分胜出

路由是增强不是硬依赖: 未绑定 emotion_refs / 空意图 / 未命中一律返回 None,
调用方回退档案默认参考, 既有链路零破坏。零样本路由在两次 set_ref_audio
间会触发重载 (prompt_cache 按路径缓存), 多参考交替是已知成本。
"""
from __future__ import annotations


def route_emotion_ref(meta: dict | None, intent: str = "") -> dict | None:
    """意图 → 命中的 emotion_refs 条目 (含 ref 绝对路径) 或 None。

    meta 是 load_voice 返回的档案 dict (emotion_refs 已解析为绝对路径、
    丢失文件已剔除); 探针/测试可直接传手工构造的同构 dict。
    """
    refs = (meta or {}).get("emotion_refs")
    if not isinstance(refs, dict) or not refs:
        return None
    it = (intent or "").strip().lower()
    if not it:
        return None
    # 1) 显式 tag 精确命中
    for k, ent in refs.items():
        if str(k).lower() == it:
            return ent if isinstance(ent, dict) else None
    # 2) 关键词打分 (标签名参与计分, 无 keywords 的条目也能被点名命中)
    best, best_score = None, 0
    for k, ent in refs.items():
        if not isinstance(ent, dict):
            continue
        kws = [str(k)] + [str(kw) for kw in (ent.get("keywords") or [])]
        score = sum(1 for kw in kws if kw and kw.lower() in it)
        if score > best_score:
            best, best_score = ent, score
    return best
