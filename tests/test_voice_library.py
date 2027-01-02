"""测试 adr.models.voice_library (批次 8 档案绑定风格)。"""

import numpy as np
import pytest
import soundfile as sf


def _mk_wav(tmp_path, name="ref.wav"):
    # 4s 正弦波: 建档防护要求 3~10s 且全零静音会被去静音裁空
    p = tmp_path / name
    t = np.linspace(0, 4, 64000, endpoint=False, dtype="float32")
    sf.write(str(p), (0.3 * np.sin(2 * np.pi * 440 * t)).astype("float32"), 16000)
    return str(p)


def test_save_load_roundtrip(tmp_path, monkeypatch):
    """建档 → 加载往返, style 字段保留。"""
    import adr.models.voice_library as vl
    monkeypatch.setattr(vl, "VOICES_DIR", tmp_path / "voices")
    ref = _mk_wav(tmp_path)
    vl.save_voice("测试音", ref, prompt_text="你好", style="冷淡 果断")
    prof = vl.load_voice("测试音")
    assert prof["prompt_text"] == "你好"
    assert prof["style"] == "冷淡 果断"
    assert prof["ref_audio"].endswith("ref.wav")
    assert "测试音" in vl.list_voices()


def test_save_voice_language_field(tmp_path, monkeypatch):
    """批次53: 档案 language 标记落 meta, 大写归一小写, 缺省 zh。"""
    import adr.models.voice_library as vl
    monkeypatch.setattr(vl, "VOICES_DIR", tmp_path / "voices")
    ref = _mk_wav(tmp_path)
    vl.save_voice("英文档", ref, language="EN")
    prof = vl.load_voice("英文档")
    assert prof["language"] == "en"
    vl.save_voice("默认档", ref)
    assert vl.load_voice("默认档")["language"] == "zh"


def test_save_voice_empty_name_rejected(tmp_path, monkeypatch):
    """空音色名拒绝。"""
    import adr.models.voice_library as vl
    monkeypatch.setattr(vl, "VOICES_DIR", tmp_path / "voices")
    ref = _mk_wav(tmp_path)
    try:
        vl.save_voice("  ", ref)
        assert False, "应抛 ValueError"
    except ValueError:
        pass


def test_archive_style_resolves_to_preset(tmp_path, monkeypatch):
    """档案 style 描述 → 风格预设解析 (绑定链路)。"""
    import adr.models.voice_library as vl
    from adr.models.style_presets import resolve_style
    monkeypatch.setattr(vl, "VOICES_DIR", tmp_path / "voices")
    ref = _mk_wav(tmp_path)
    vl.save_voice("moss音", ref, style="无感情 冷淡 绝对理性")
    style, hit = resolve_style(vl.load_voice("moss音").get("style", ""))
    assert hit and style.key == "moss"


# ============================================================
# 批次50 (m10 E 节): 权重版本化 — bind 入史 / 回滚 / 退化门结算
# ============================================================

import json


def _meta(vl_root, name):
    return json.loads((vl_root / name / "meta.json").read_text(encoding="utf-8"))


def test_bind_weights_pushes_history(tmp_path, monkeypatch):
    """绑定新权重: 旧绑定入 weights_history, last_sim/绑定时间刷新。"""
    import adr.models.voice_library as vl
    monkeypatch.setattr(vl, "VOICES_DIR", tmp_path / "voices")
    ref = _mk_wav(tmp_path)
    vl.save_voice("版本音", ref, vits_weights="SoVITS_weights_v2/v1.pth")
    vl.bind_weights("版本音", "SoVITS_weights_v2/v2.pth", sim=0.82,
                    note="续训新版本")
    meta = _meta(tmp_path / "voices", "版本音")
    assert meta["vits_weights"] == "SoVITS_weights_v2/v2.pth"
    assert meta["last_sim"] == 0.82
    assert [h["vits"] for h in meta["weights_history"]] == ["SoVITS_weights_v2/v1.pth"]
    assert meta["weights_history"][0]["note"] == "续训新版本"
    assert meta["weights_bound_at"]


def test_bind_weights_requires_existing_binding(tmp_path, monkeypatch):
    """档案不存在 / 无既有绑定权重 → 拒绝 (首绑走 save_voice)。"""
    import adr.models.voice_library as vl
    monkeypatch.setattr(vl, "VOICES_DIR", tmp_path / "voices")
    ref = _mk_wav(tmp_path)
    with pytest.raises(ValueError, match="档案不存在"):
        vl.bind_weights("幽灵", "w.pth")
    vl.save_voice("裸档", ref)  # 未绑权重
    with pytest.raises(ValueError, match="无既有绑定"):
        vl.bind_weights("裸档", "w.pth")


def test_rollback_voice_roundtrip(tmp_path, monkeypatch):
    """v1→v2→v3 连续绑定后回滚: v3 现行入史(redo), v2 恢复现行;
    再回滚逐版回退到 v1 (redo 条目不被当作"上一版"弹回)。"""
    import adr.models.voice_library as vl
    monkeypatch.setattr(vl, "VOICES_DIR", tmp_path / "voices")
    ref = _mk_wav(tmp_path)
    vl.save_voice("版本音", ref, vits_weights="w1.pth")
    vl.bind_weights("版本音", "w2.pth", sim=0.82)
    vl.bind_weights("版本音", "w3.pth", sim=0.80)

    meta = vl.rollback_voice("版本音")
    assert meta["vits_weights"] == "w2.pth"
    assert meta["last_sim"] == 0.82
    assert [h["vits"] for h in meta["weights_history"]] == ["w1.pth", "w3.pth"]
    assert meta["weights_history"][-1]["note"] == "回滚前版本"

    meta = vl.rollback_voice("版本音")
    assert meta["vits_weights"] == "w1.pth"
    assert [h["vits"] for h in meta["weights_history"]] == ["w2.pth", "w3.pth"]

    # 回滚到底后再训新版权重: redo 条目不妨碍 "回到训练前的现行版"
    vl.bind_weights("版本音", "w4.pth", sim=0.90)
    meta = vl.rollback_voice("版本音")
    assert meta["vits_weights"] == "w1.pth"
    assert meta["last_sim"] is None  # w1 从未有门禁结算值


def test_rollback_empty_history_raises(tmp_path, monkeypatch):
    """无历史版本 / 档案不存在 → ValueError。"""
    import adr.models.voice_library as vl
    monkeypatch.setattr(vl, "VOICES_DIR", tmp_path / "voices")
    ref = _mk_wav(tmp_path)
    vl.save_voice("新档", ref)
    with pytest.raises(ValueError, match="无历史版本"):
        vl.rollback_voice("新档")
    with pytest.raises(ValueError, match="档案不存在"):
        vl.rollback_voice("幽灵")


def test_finalize_bind_sim_degraded_gate(tmp_path, monkeypatch):
    """退化门: 新 sim 比上一版 (history 末条 sim) 低 0.05+ → 置 degraded;
    恰好 0.05 边界不触发; 换版重置标记。"""
    import adr.models.voice_library as vl
    monkeypatch.setattr(vl, "VOICES_DIR", tmp_path / "voices")
    ref = _mk_wav(tmp_path)
    vl.save_voice("版本音", ref, vits_weights="w1.pth")
    assert vl.finalize_bind_sim("版本音", 0.85) is None  # 首训结算: 无基线只写 last_sim
    vl.bind_weights("版本音", "w2.pth")  # 续训绑定: w1 (sim=0.85) 随之入史

    deg = vl.finalize_bind_sim("版本音", 0.75)
    assert deg == {"new_sim": 0.75, "old_sim": 0.85}
    assert _meta(tmp_path / "voices", "版本音")["degraded"] == deg

    # 边界: 恰差 0.05 不算退化; 换版重置退化标记
    vl.bind_weights("版本音", "w3.pth")
    assert "degraded" not in _meta(tmp_path / "voices", "版本音")
    assert vl.finalize_bind_sim("版本音", 0.70) is None  # 0.70 == 0.75 - 0.05
    assert _meta(tmp_path / "voices", "版本音")["last_sim"] == 0.70


def test_finalize_bind_sim_first_train_no_baseline(tmp_path, monkeypatch):
    """首训无历史基线 → 返回 None, last_sim 照写。"""
    import adr.models.voice_library as vl
    monkeypatch.setattr(vl, "VOICES_DIR", tmp_path / "voices")
    ref = _mk_wav(tmp_path)
    vl.save_voice("新档", ref, vits_weights="w1.pth")
    assert vl.finalize_bind_sim("新档", 0.77) is None
    assert _meta(tmp_path / "voices", "新档")["last_sim"] == 0.77


def test_voice_history_old_meta_compat(tmp_path, monkeypatch):
    """旧 meta (无 weights_history 字段) → voice_history 返回空列表不报错。"""
    import adr.models.voice_library as vl
    monkeypatch.setattr(vl, "VOICES_DIR", tmp_path / "voices")
    ref = _mk_wav(tmp_path)
    vl.save_voice("老档", ref)
    assert vl.voice_history("老档") == []


# ============================================================
# 损坏/残缺档案扫描与删除 (坏模型可管理/清理)
# ============================================================


def test_inspect_voices_classifies_broken(tmp_path, monkeypatch):
    """inspect_voices: 好档案进 valid, 残缺目录按原因进 broken; 隐藏/临时目录忽略。"""
    import adr.models.voice_library as vl
    vd = tmp_path / "voices"
    monkeypatch.setattr(vl, "VOICES_DIR", vd)
    ref = _mk_wav(tmp_path)
    vl.save_voice("好档", ref)

    d = vd / "无信息"
    d.mkdir(); (d / "ref.wav").write_bytes(b"x")
    d = vd / "坏信息"
    d.mkdir(); (d / "ref.wav").write_bytes(b"x")
    (d / "meta.json").write_text("{not json", encoding="utf-8")
    d = vd / "缺录音"
    d.mkdir(); (d / "meta.json").write_text("{}", encoding="utf-8")
    d = vd / "非对象"
    d.mkdir(); (d / "ref.wav").write_bytes(b"x")
    (d / "meta.json").write_text("[]", encoding="utf-8")
    (vd / ".hidden").mkdir()
    (vd / "_sweep_tmp1").mkdir()
    (vd / "stray.txt").write_text("x", encoding="utf-8")

    res = vl.inspect_voices()
    assert res["valid"] == ["好档"]
    assert {b["name"]: b["reason"] for b in res["broken"]} == {
        "无信息": "missing_meta",
        "坏信息": "meta_corrupt",
        "缺录音": "missing_ref",
        "非对象": "meta_corrupt",
    }
    # list_voices 保持旧口径 (只按文件存在过滤, 不解析内容)
    lv = vl.list_voices()
    assert "好档" in lv and "无信息" not in lv and "缺录音" not in lv


def test_delete_voice_basic_and_errors(tmp_path, monkeypatch):
    """delete_voice: 可删好档案与损坏目录; 非法名/不存在报错。"""
    import adr.models.voice_library as vl
    vd = tmp_path / "voices"
    monkeypatch.setattr(vl, "VOICES_DIR", vd)
    ref = _mk_wav(tmp_path)
    vl.save_voice("好档", ref)
    (vd / "残缺").mkdir(); (vd / "残缺" / "ref.wav").write_bytes(b"x")

    res = vl.delete_voice("残缺")
    assert res == {"deleted": "残缺", "removed_weights": [], "kept_weights": []}
    assert not (vd / "残缺").exists()
    assert "残缺" not in vl.list_voices()

    res = vl.delete_voice("好档")
    assert res["deleted"] == "好档"
    assert not (vd / "好档").exists()
    assert vl.list_voices() == []

    with pytest.raises(FileNotFoundError):
        vl.delete_voice("好档")
    with pytest.raises(ValueError):
        vl.delete_voice("..")
    with pytest.raises(ValueError):
        vl.delete_voice("CON")


def test_delete_voice_weights_rules(tmp_path, monkeypatch):
    """delete_weights: 独占权重删除; 共用/预训练底模/缺失保留并标原因。"""
    import adr.models.voice_library as vl
    vd = tmp_path / "voices"
    wdir = tmp_path / "weights"; wdir.mkdir()
    pre = tmp_path / "pretrained_models"; pre.mkdir()
    monkeypatch.setattr(vl, "VOICES_DIR", vd)
    monkeypatch.setattr(vl, "_weight_roots", lambda: [wdir, pre])
    ref = _mk_wav(tmp_path)
    (wdir / "own.pth").write_bytes(b"1")
    (wdir / "shared.pth").write_bytes(b"1")
    (pre / "base.pth").write_bytes(b"1")

    vl.save_voice("甲", ref, t2s_weights=str(wdir / "own.pth"),
                  vits_weights=str(wdir / "shared.pth"))
    vl.save_voice("乙", ref, vits_weights=str(wdir / "shared.pth"))
    res = vl.delete_voice("甲", delete_weights=True)
    assert res["deleted"] == "甲"
    assert res["removed_weights"] == ["own.pth"]
    assert res["kept_weights"] == [{"name": "shared.pth", "reason": "shared"}]
    assert not (wdir / "own.pth").exists()
    assert (wdir / "shared.pth").exists()
    assert not (vd / "甲").exists() and (vd / "乙").exists()

    vl.save_voice("丙", ref, t2s_weights=str(pre / "base.pth"),
                  vits_weights=str(wdir / "ghost.pth"))
    res = vl.delete_voice("丙", delete_weights=True)
    assert res["removed_weights"] == []
    assert {k["name"]: k["reason"] for k in res["kept_weights"]} == {
        "base.pth": "protected", "ghost.pth": "missing"}
    assert (pre / "base.pth").exists()

    # 还有其它档案 (丁) 引用 shared.pth → 删乙时保留
    vl.save_voice("丁", ref, vits_weights=str(wdir / "shared.pth"))
    res = vl.delete_voice("乙", delete_weights=True)
    assert res["kept_weights"] == [{"name": "shared.pth", "reason": "shared"}]
    assert (wdir / "shared.pth").exists()


def test_delete_voice_cleans_sibling_checkpoints(tmp_path, monkeypatch):
    """删权重时一并清理同一轮训练的旧 epoch 检查点; 其它前缀/共用检查点保留。"""
    import adr.models.voice_library as vl
    vd = tmp_path / "voices"
    wdir = tmp_path / "weights"; wdir.mkdir()
    monkeypatch.setattr(vl, "VOICES_DIR", vd)
    monkeypatch.setattr(vl, "_weight_roots", lambda: [wdir])
    ref = _mk_wav(tmp_path)
    for fn in ("H_e1_s25.pth", "H_e2_s50.pth", "H_e3_s75.pth",
               "H2_e1_s25.pth", "K_e1_s25.pth"):
        (wdir / fn).write_bytes(b"1")
    vl.save_voice("H", ref, vits_weights=str(wdir / "H_e3_s75.pth"))
    vl.save_voice("K", ref, vits_weights=str(wdir / "K_e1_s25.pth"))

    res = vl.delete_voice("H", delete_weights=True)
    assert sorted(res["removed_weights"]) == ["H_e1_s25.pth", "H_e2_s50.pth", "H_e3_s75.pth"]
    assert res["kept_weights"] == []
    assert not any((wdir / f).exists() for f in ("H_e1_s25.pth", "H_e2_s50.pth", "H_e3_s75.pth"))
    assert (wdir / "H2_e1_s25.pth").exists() and (wdir / "K_e1_s25.pth").exists()

    # 其它档案引用的旧检查点 (shared) 保留, 独占检查点照常清理
    (wdir / "A_e1_s25.pth").write_bytes(b"1")
    (wdir / "A_e2_s50.pth").write_bytes(b"1")
    vl.save_voice("A", ref, vits_weights=str(wdir / "A_e2_s50.pth"))
    vl.save_voice("B", ref, vits_weights=str(wdir / "A_e1_s25.pth"))
    res = vl.delete_voice("A", delete_weights=True)
    assert res["removed_weights"] == ["A_e2_s50.pth"]
    assert res["kept_weights"] == [{"name": "A_e1_s25.pth", "reason": "shared"}]
    assert (wdir / "A_e1_s25.pth").exists() and not (wdir / "A_e2_s50.pth").exists()


def test_save_failure_cleans_new_dir(tmp_path, monkeypatch):
    """新建档案中途失败不留残缺目录 (此前残留目录既看不到也删不掉)。"""
    import adr.models.voice_library as vl
    vd = tmp_path / "voices"
    monkeypatch.setattr(vl, "VOICES_DIR", vd)

    def boom(src, dst):
        dst.write_bytes(b"partial")
        raise RuntimeError("boom")

    monkeypatch.setattr(vl, "_materialize_ref", boom)
    with pytest.raises(RuntimeError):
        vl.save_voice("半成品", _mk_wav(tmp_path))
    assert not (vd / "半成品").exists()
    assert vl.inspect_voices()["broken"] == []


# ============================================================
# 规范步骤 b: 多情绪参考自动路由 — bind/remove/load 解析
# ============================================================

from pathlib import Path


def test_bind_emotion_ref_roundtrip(tmp_path, monkeypatch):
    """绑定情绪参考 → meta 落盘 → load_voice 解析为绝对路径; 路由命中。"""
    import adr.models.voice_library as vl
    from adr.models.emotion_router import route_emotion_ref
    monkeypatch.setattr(vl, "VOICES_DIR", tmp_path / "voices")
    ref = _mk_wav(tmp_path)
    vl.save_voice("多情绪音", ref, prompt_text="默认转写")
    vl.bind_emotion_ref("多情绪音", "moss", _mk_wav(tmp_path, "moss_ref.wav"),
                        keywords=["冷淡", "理性"], prompt_text="冷淡参考转写")
    vl.bind_emotion_ref("多情绪音", "natural", _mk_wav(tmp_path, "nat_ref.wav"),
                        keywords=["自然", "日常"])

    prof = vl.load_voice("多情绪音")
    er = prof["emotion_refs"]
    assert set(er) == {"moss", "natural"}
    assert er["moss"]["ref"].endswith("moss.wav")
    assert Path(er["moss"]["ref"]).parent.name == "refs"
    assert er["moss"]["keywords"] == ["冷淡", "理性"]  # 小写归一
    assert er["moss"]["prompt_text"] == "冷淡参考转写"
    assert er["natural"]["prompt_text"] == ""

    hit = route_emotion_ref(prof, "冷淡 理性一点")
    assert hit["ref"] == er["moss"]["ref"]
    assert route_emotion_ref(prof, "MOSS")["ref"] == er["moss"]["ref"]  # tag 精确
    assert route_emotion_ref(prof, "日常聊天")["ref"] == er["natural"]["ref"]
    assert route_emotion_ref(prof, "完全无关") is None
    assert route_emotion_ref(prof, "") is None


def test_bind_emotion_ref_validation(tmp_path, monkeypatch):
    """非法 tag / 档案不存在 / 锁定档案 → ValueError。"""
    import adr.models.voice_library as vl
    monkeypatch.setattr(vl, "VOICES_DIR", tmp_path / "voices")
    ref = _mk_wav(tmp_path)
    vl.save_voice("有档", ref)
    with pytest.raises(ValueError, match="情绪标签非法"):
        vl.bind_emotion_ref("有档", "../escape", ref)
    with pytest.raises(ValueError, match="情绪标签非法"):
        vl.bind_emotion_ref("有档", "  ", ref)
    with pytest.raises(ValueError, match="档案不存在"):
        vl.bind_emotion_ref("幽灵", "moss", ref)

    vl.save_voice("锁定档", ref)
    m = _meta(tmp_path / "voices", "锁定档")
    m["locked"] = True
    (tmp_path / "voices" / "锁定档" / "meta.json").write_text(
        json.dumps(m, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="分发式锁定"):
        vl.bind_emotion_ref("锁定档", "moss", ref)


def test_remove_emotion_ref(tmp_path, monkeypatch):
    """移除: meta 条目 + refs/<tag>.wav 一并清理; 未绑定 tag 报错。"""
    import adr.models.voice_library as vl
    vd = tmp_path / "voices"
    monkeypatch.setattr(vl, "VOICES_DIR", vd)
    ref = _mk_wav(tmp_path)
    vl.save_voice("多情绪音", ref)
    vl.bind_emotion_ref("多情绪音", "moss", _mk_wav(tmp_path, "m.wav"))
    vl.bind_emotion_ref("多情绪音", "gentle", _mk_wav(tmp_path, "g.wav"))

    rest = vl.remove_emotion_ref("多情绪音", "moss")
    assert set(rest) == {"gentle"}
    assert not (vd / "多情绪音" / "refs" / "moss.wav").exists()
    assert set(vl.load_voice("多情绪音")["emotion_refs"]) == {"gentle"}

    with pytest.raises(ValueError, match="未绑定情绪参考"):
        vl.remove_emotion_ref("多情绪音", "moss")


def test_load_voice_drops_missing_emotion_files(tmp_path, monkeypatch):
    """refs/<tag>.wav 文件丢失的条目在 load_voice 剔除, 不让档案加载失败。"""
    import adr.models.voice_library as vl
    vd = tmp_path / "voices"
    monkeypatch.setattr(vl, "VOICES_DIR", vd)
    ref = _mk_wav(tmp_path)
    vl.save_voice("残缺档", ref)
    vl.bind_emotion_ref("残缺档", "moss", _mk_wav(tmp_path, "m.wav"))
    (vd / "残缺档" / "refs" / "moss.wav").unlink()
    assert vl.load_voice("残缺档")["emotion_refs"] == {}
