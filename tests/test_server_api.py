"""批次11: adr.server 服务层测试 (FakeEngine, 不加载真模型)。

覆盖:
- /api/v2/tts GET+POST: 参数校验 400 / 非流式 WAV / 流式首块 WAV 头+裸 PCM
- streaming_mode 分支语义 (含 bool True == 1)
- set_gpt/set_sovits_weights 端点与错误格式
- profile/voice 档案解析 + ADR_TTS_DEFAULT_PROFILE 回退
- /api/adr/v1 原生端点 (health/profiles/ref/tts)
- ADR_TTS_API_KEY 鉴权 (Bearer/X-API-Key/query 三通道 + 豁免 health + 默认关闭)
- /v1/audio/speech + /v1/models OpenAI 兼容面 (批次21, N.E.KO OpenAI provider)
- TTS LRU 缓存: 命中/关闭/media_type 入 key/seed 不入 key (批次21)
"""
import json
import shutil
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from adr.server import create_app, tts_cache


class FakeEngine:
    """记录调用参数的假引擎 (签名对齐 GSVEngine)。"""

    def __init__(self, sr=32000):
        self.sr = sr
        self.synth_calls = []
        self.stream_calls = []
        self.warmup_calls = []
        self.fail = False

    def synthesize(self, text, ref_audio, prompt_text="", text_lang="zh",
                   prompt_lang="zh", speed_factor=1.0, seed=-1,
                   t2s_weights=None, vits_weights=None, split_method="cut1",
                   top_k=15, top_p=1.0, temperature=1.0,
                   fragment_interval=None):
        self.synth_calls.append(dict(
            text=text, ref_audio=ref_audio, prompt_text=prompt_text,
            text_lang=text_lang, prompt_lang=prompt_lang,
            speed_factor=speed_factor, seed=seed, t2s_weights=t2s_weights,
            vits_weights=vits_weights, split_method=split_method,
            fragment_interval=fragment_interval))
        if self.fail:
            raise RuntimeError("boom")
        return np.full(self.sr // 10, 0.1, np.float32), self.sr

    def synthesize_stream(self, text, ref_audio, prompt_text="", text_lang="zh",
                          prompt_lang="zh", t2s_weights=None, vits_weights=None,
                          split_method="cut3", head_seed=-1,
                          top_k=15, top_p=1.0, temperature=1.0,
                          speed_factor=1.0, fragment_interval=None):
        self.stream_calls.append(dict(
            text=text, ref_audio=ref_audio, prompt_text=prompt_text,
            t2s_weights=t2s_weights, vits_weights=vits_weights,
            split_method=split_method, head_seed=head_seed,
            top_k=top_k, top_p=top_p, temperature=temperature,
            speed_factor=speed_factor, fragment_interval=fragment_interval))
        if self.fail:
            raise RuntimeError("boom")
        for _ in range(3):
            yield np.full(160, 0.1, np.float32), self.sr

    def warmup(self, vits_weights=None, t2s_weights=None):
        self.warmup_calls.append((vits_weights, t2s_weights))


@pytest.fixture(autouse=True)
def _clean_tts_cache(monkeypatch, tmp_path):
    """tts_cache 是模块级全局: 每用例前清空 + 落盘目录隔离防跨用例泄漏 (批次21/22)。"""
    monkeypatch.delenv("ADR_TTS_CACHE", raising=False)
    monkeypatch.setenv("ADR_TTS_CACHE_DIR", str(tmp_path / "tts_cache"))
    tts_cache.clear()
    yield
    tts_cache.clear()


@pytest.fixture
def engine():
    return FakeEngine()


@pytest.fixture
def client(engine, monkeypatch):
    # 防鉴权用例的环境变量泄漏到默认 client
    monkeypatch.delenv("ADR_TTS_API_KEY", raising=False)
    return TestClient(create_app(engine=engine))


@pytest.fixture
def voice_dir(tmp_path, monkeypatch):
    """假档案库: demo 档案 (ref.wav + meta.json), monkeypatch VOICES_DIR。

    meta 里保持真实档案的相对名写法 (SoVITS_weights_v2/demo.pth), 并把
    _weight_roots 指到 tmp 使其可解析 — 档案权重缺失现在会在入口被拦截为
    中文 400 (v2_compat._resolve_profile), 夹具必须提供真实存在的权重文件。
    """
    from adr.models import voice_library
    vd = tmp_path / "voices"
    (vd / "demo").mkdir(parents=True)
    (vd / "demo" / "ref.wav").write_bytes(b"RIFF0000WAVEfmt ")  # 内容不校验
    (vd / "demo.pth").write_bytes(b"stub")
    (vd / "demo" / "meta.json").write_text(json.dumps({
        "name": "demo", "prompt_text": "参考文本",
        "t2s_weights": None, "vits_weights": "SoVITS_weights_v2/demo.pth",
        "rvc_weights": None, "rvc_index": None, "style": "平静",
        "created_at": "2026-01-01 00:00:00"}), encoding="utf-8")
    monkeypatch.setattr(voice_library, "VOICES_DIR", vd)
    monkeypatch.setattr(voice_library, "_weight_roots", lambda: [vd])
    return vd


# ─── /api/v2/tts 校验 ───

def test_v2_missing_text_400(client):
    r = client.post("/api/v2/tts", json={"ref_audio_path": "a.wav"})
    assert r.status_code == 400
    assert r.json()["message"] == "text is required"


def test_v2_missing_ref_400(client):
    r = client.post("/api/v2/tts", json={"text": "hi"})
    assert r.status_code == 400
    assert "ref_audio_path" in r.json()["message"]


def test_v2_bad_media_type_400(client):
    r = client.post("/api/v2/tts",
                    json={"text": "hi", "ref_audio_path": "a.wav", "media_type": "flac"})
    assert r.status_code == 400
    assert "media_type" in r.json()["message"]


def test_v2_bad_streaming_mode_400(client):
    r = client.post("/api/v2/tts",
                    json={"text": "hi", "ref_audio_path": "a.wav", "streaming_mode": 9})
    assert r.status_code == 400
    assert "streaming_mode" in r.json()["message"]


# ─── /api/v2/tts 非流式 ───

def test_v2_post_nonstream_wav(client, engine):
    r = client.post("/api/v2/tts", json={
        "text": "你好", "ref_audio_path": "a.wav", "text_lang": "ZH"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("audio/wav")
    assert r.content[:4] == b"RIFF"
    call = engine.synth_calls[0]
    assert call["text"] == "你好"
    assert call["text_lang"] == "zh"          # GET/POST 均转小写
    # 3200 样本 * 2 字节 + 44 头 + 批次62 LIST/INFO (AI 生成标注)
    assert len(r.content) > 44 + 3200 * 2
    assert b"AI-generated voice cloning output" in r.content


def test_v2_get_nonstream(client, engine):
    r = client.get("/api/v2/tts",
                   params={"text": "hi", "ref_audio_path": "a.wav",
                           "prompt_lang": "EN", "speed_factor": 1.2})
    assert r.status_code == 200
    call = engine.synth_calls[0]
    assert call["prompt_lang"] == "en"         # lower() 生效
    assert call["speed_factor"] == 1.2


def test_v2_nonstream_raw(client, engine):
    r = client.post("/api/v2/tts",
                    json={"text": "hi", "ref_audio_path": "a.wav", "media_type": "raw"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("audio/raw")
    assert len(r.content) == 3200 * 2          # 裸 s16le, 无头
    assert r.content[:4] != b"RIFF"


def test_v2_tts_failed_500(client, engine):
    engine.fail = True
    r = client.post("/api/v2/tts", json={"text": "hi", "ref_audio_path": "a.wav"})
    # 批次84 (#12): 未预期内部故障不再伪装成 400 参数错误
    assert r.status_code == 500
    body = r.json()
    assert body["message"] == "tts failed"
    assert "boom" in body["Exception"]


# ─── /api/v2/tts 流式 ───

def _assert_stream_wav(body: bytes):
    """首块 44B WAV 头 + 3 块 * 160 样本 * 2 字节裸 PCM。"""
    assert body[:4] == b"RIFF"
    assert b"WAVE" in body[:44]
    assert len(body) == 44 + 3 * 160 * 2


def test_v2_stream_mode1(client, engine):
    r = client.post("/api/v2/tts", json={
        "text": "hi", "ref_audio_path": "a.wav", "streaming_mode": 1})
    assert r.status_code == 200
    _assert_stream_wav(r.content)
    assert len(engine.stream_calls) == 1
    assert engine.synth_calls == []


def test_v2_stream_bool_true_is_branch1(client, engine):
    """bool True == 1 → 分支 1 (分段流) — 与 GSV api_v2 行为一致。"""
    r = client.post("/api/v2/tts", json={
        "text": "hi", "ref_audio_path": "a.wav", "streaming_mode": True})
    assert r.status_code == 200
    _assert_stream_wav(r.content)


def test_v2_stream_mode2_and_3(client, engine):
    for mode in (2, 3):
        r = client.post("/api/v2/tts", json={
            "text": "hi", "ref_audio_path": "a.wav", "streaming_mode": mode})
        assert r.status_code == 200
        _assert_stream_wav(r.content)


# ─── 权重切换端点 ───

def test_v2_set_gpt_weights(client, engine, tmp_path):
    # Track B: 端点先做 weights_only 安全预检, 须传合法张量字典文件
    import torch

    w = tmp_path / "g.ckpt"
    torch.save({"w": torch.zeros(1)}, w)
    r = client.get("/api/v2/set_gpt_weights", params={"weights_path": str(w)})
    assert r.status_code == 200
    assert r.json() == {"message": "success"}
    assert engine.warmup_calls == [(None, str(w))]   # (vits, t2s)


def test_v2_set_sovits_weights(client, engine, tmp_path):
    import torch

    w = tmp_path / "s.pth"
    torch.save({"w": torch.zeros(1)}, w)
    r = client.get("/api/v2/set_sovits_weights", params={"weights_path": str(w)})
    assert r.status_code == 200
    assert engine.warmup_calls == [(str(w), None)]


def test_v2_set_weights_rejects_malicious_pickle(client, engine, tmp_path):
    """Track B: 恶意/非法 pickle 在安全预检即被拒 (400), 不进入引擎。"""
    import pickle

    class _Payload:
        def __reduce__(self):  # 若被 pickle.load 会执行任意代码
            return (print, ("pwned",))

    w = tmp_path / "evil.pth"
    w.write_bytes(pickle.dumps({"x": _Payload()}))
    for ep in ("set_gpt_weights", "set_sovits_weights"):
        r = client.get(f"/api/v2/{ep}", params={"weights_path": str(w)})
        assert r.status_code == 400
        assert engine.warmup_calls == []


def test_v2_set_weights_load_fail(tmp_path):
    import torch

    class _Boom:
        def warmup(self, vits_weights=None, t2s_weights=None):
            raise RuntimeError("bad ckpt")

    w = tmp_path / "x.ckpt"
    torch.save({"w": torch.zeros(1)}, w)
    c2 = TestClient(create_app(engine=_Boom()))
    r = c2.get("/api/v2/set_gpt_weights", params={"weights_path": str(w)})
    # 批次84 (#12): 权重预检通过后的加载故障是服务端问题 → 500
    assert r.status_code == 500
    assert r.json()["message"] == "change gpt weight failed"


def test_v2_set_weights_missing_path(client):
    for ep, msg in [("set_gpt_weights", "gpt weight path is required"),
                    ("set_sovits_weights", "sovits weight path is required")]:
        r = client.get(f"/api/v2/{ep}")
        assert r.status_code == 400
        assert r.json()["message"] == msg


# ─── profile 档案扩展 ───

def test_v2_profile_resolution(client, engine, voice_dir):
    r = client.post("/api/v2/tts", json={"text": "hi", "profile": "demo"})
    assert r.status_code == 200
    call = engine.synth_calls[0]
    assert call["ref_audio"].endswith("demo\\ref.wav") or \
           call["ref_audio"].endswith("demo/ref.wav")
    assert call["prompt_text"] == "参考文本"
    # 档案里的相对权重名被 resolve_weights 解析为绝对路径 (夹具 _weight_roots=[vd]);
    # 解析不到时保留原名并在入口报中文 400 (缺失拦截), 不再带病进引擎。
    assert call["vits_weights"].endswith("demo.pth")
    assert call["t2s_weights"] is None


def test_v2_voice_alias_and_explicit_override(client, engine, voice_dir, tmp_path):
    # 批次38: 显式权重先过安全预检, 必须是真实 torch.save 张量 dict 文件
    import torch

    w = tmp_path / "explicit.pth"
    torch.save({"w": torch.zeros(3)}, w)
    r = client.post("/api/v2/tts", json={
        "text": "hi", "voice": "demo",
        "prompt_text": "显式覆盖", "vits_weights": str(w)})
    assert r.status_code == 200
    call = engine.synth_calls[0]
    assert call["prompt_text"] == "显式覆盖"       # 显式值优先于档案
    assert call["vits_weights"] == str(w)


def test_v2_unknown_profile_400(client, engine, voice_dir):
    r = client.post("/api/v2/tts", json={"text": "hi", "profile": "ghost"})
    assert r.status_code == 400
    assert r.json()["message"] == "unknown profile: ghost"


def test_v2_default_profile_env(engine, voice_dir, monkeypatch):
    monkeypatch.setenv("ADR_TTS_DEFAULT_PROFILE", "demo")
    client = TestClient(create_app(engine=engine))
    r = client.post("/api/v2/tts", json={"text": "hi"})
    assert r.status_code == 200
    assert engine.synth_calls[0]["ref_audio"].endswith(("demo\\ref.wav", "demo/ref.wav"))


def test_v2_profile_stream(client, engine, voice_dir):
    r = client.post("/api/v2/tts", json={
        "text": "hi", "profile": "demo", "streaming_mode": 1})
    assert r.status_code == 200
    _assert_stream_wav(r.content)
    assert engine.stream_calls[0]["ref_audio"].endswith(("demo\\ref.wav", "demo/ref.wav"))


# ─── /api/adr/v1 原生 API ───

def test_native_health(client):
    r = client.get("/api/adr/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["service"] == "adr-tts"
    # 批次23: 并发排队可视化字段 (测试进程 _ENGINE 未初始化 → 0)
    assert isinstance(body["queue_depth"], int) and body["queue_depth"] >= 0
    assert isinstance(body["synth_busy"], int) and body["synth_busy"] >= 0


def test_native_readyz_reflects_engine_state(client, monkeypatch):
    """批次90 (R3-OBS-01): /readyz 是就绪探针 — 未就绪或永久降级一律 503;
    /health 仍是 liveness (恒 200), 两者语义不得混用。"""
    from adr.models import gsv_engine

    monkeypatch.setattr(gsv_engine, "is_ready", lambda: True)
    monkeypatch.setattr(gsv_engine, "is_stalled", lambda: False)
    r = client.get("/api/adr/v1/readyz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["engine_ready"] is True
    assert body["engine_stalled"] is False

    # 卡死降级 → 503 (编排层据此重启/摘流量)
    monkeypatch.setattr(gsv_engine, "is_stalled", lambda: True)
    r = client.get("/api/adr/v1/readyz")
    assert r.status_code == 503
    assert r.json()["status"] == "unavailable"

    # 预热中未就绪 → 同样 503; liveness 不受影响
    monkeypatch.setattr(gsv_engine, "is_stalled", lambda: False)
    monkeypatch.setattr(gsv_engine, "is_ready", lambda: False)
    assert client.get("/api/adr/v1/readyz").status_code == 503
    assert client.get("/api/adr/v1/health").status_code == 200


def test_engine_restart_endpoint(client, monkeypatch):
    """批次103: 手动重启引擎 — 丢弃模型 + 后台重预热; 预热中 409; 卡死 503。"""
    from adr.core.exceptions import EngineStalledError
    from adr.models import gsv_engine

    called = {}
    monkeypatch.setattr(gsv_engine, "is_loading", lambda: False)
    monkeypatch.setattr(
        gsv_engine, "reset_engine",
        lambda reason="manual", wait_sec=55.0: called.setdefault("reset", reason))
    monkeypatch.setattr(
        gsv_engine, "prewarm",
        lambda prof=None: called.setdefault("prewarm", prof))
    r = client.post("/api/adr/v1/engine/restart")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True and body["reloading"] is True
    assert called.get("reset") == "manual"
    for _ in range(60):          # 后台线程异步预热, 等调度
        if "prewarm" in called:
            break
        time.sleep(0.05)
    assert "prewarm" in called

    monkeypatch.setattr(gsv_engine, "is_loading", lambda: True)
    assert client.post("/api/adr/v1/engine/restart").status_code == 409

    monkeypatch.setattr(gsv_engine, "is_loading", lambda: False)

    def _stalled(reason="manual", wait_sec=55.0):
        raise EngineStalledError("引擎锁超时")

    monkeypatch.setattr(gsv_engine, "reset_engine", _stalled)
    r = client.post("/api/adr/v1/engine/restart")
    assert r.status_code == 503
    assert r.json()["code"] == "engine_stalled"


def test_native_profiles(client, voice_dir):
    r = client.get("/api/adr/v1/profiles")
    assert r.status_code == 200
    names = [p["name"] for p in r.json()["profiles"]]
    assert names == ["demo"]


def test_native_profile_ref(client, voice_dir):
    r = client.get("/api/adr/v1/profiles/demo/ref")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("audio/wav")
    assert r.content.startswith(b"RIFF")


def test_native_profile_ref_404(client, voice_dir):
    r = client.get("/api/adr/v1/profiles/ghost/ref")
    assert r.status_code == 404


# ─── 批次50: 版本化端点 (history / rollback / profiles 新字段) ───

def test_native_profiles_version_fields(client, voice_dir):
    """批次50: profiles 输出版本面 — 新档案 versions=1, 无 sim/退化。"""
    r = client.get("/api/adr/v1/profiles")
    p = r.json()["profiles"][0]
    assert p["versions"] == 1
    assert p["last_sim"] is None
    assert p["degraded"] is None


def test_native_profiles_broken_and_weights_missing(client, voice_dir):
    """profiles: 损坏目录进 broken; 权重文件缺失在档案上标注。"""
    (voice_dir / "broken1").mkdir()
    (voice_dir / "broken1" / "ref.wav").write_bytes(b"x")
    (voice_dir / "demo.pth").unlink()
    r = client.get("/api/adr/v1/profiles")
    assert r.status_code == 200
    d = r.json()
    assert [p["name"] for p in d["profiles"]] == ["demo"]
    assert d["profiles"][0]["vits_weights_missing"] is True
    assert d["profiles"][0]["t2s_weights_missing"] is False
    assert d["broken"] == [{"name": "broken1", "reason": "missing_meta"}]


def test_native_profile_delete(client, voice_dir):
    """DELETE /profiles/{name}: 损坏目录清理 + weights=true 同步删独占权重。"""
    (voice_dir / "broken1").mkdir()
    r = client.delete("/api/adr/v1/profiles/broken1")
    assert r.status_code == 200
    assert r.json()["deleted"] == "broken1"
    assert not (voice_dir / "broken1").exists()

    r = client.delete("/api/adr/v1/profiles/demo?weights=true")
    assert r.status_code == 200
    body = r.json()
    assert body["deleted"] == "demo"
    assert body["removed_weights"] == ["demo.pth"]
    assert body["kept_weights"] == []
    assert not (voice_dir / "demo").exists()
    assert not (voice_dir / "demo.pth").exists()
    assert client.get("/api/adr/v1/profiles").json()["profiles"] == []

    r = client.delete("/api/adr/v1/profiles/demo")
    assert r.status_code == 404
    assert r.json()["code"] == "profile_not_found"


def test_native_profile_delete_bad_name_and_busy(client, voice_dir, monkeypatch):
    """非法档案名 400; 训练/建档占用中 409。"""
    r = client.delete("/api/adr/v1/profiles/CON")
    assert r.status_code == 400
    assert r.json()["code"] == "invalid_name"

    from adr.server import console as cons
    monkeypatch.setattr(cons, "profile_busy", lambda name: name == "demo")
    r = client.delete("/api/adr/v1/profiles/demo")
    assert r.status_code == 409
    assert r.json()["code"] == "busy"
    assert (voice_dir / "demo").exists()


def test_native_profile_history_empty(client, voice_dir):
    r = client.get("/api/adr/v1/profiles/demo/history")
    assert r.status_code == 200
    assert r.json() == {"name": "demo", "history": []}


def test_native_profile_history_bad_name_400(client, voice_dir):
    # %2e%2e 编码穿越名 → is_safe_name 拦截 (400 + code)
    r = client.get("/api/adr/v1/profiles/%2e%2e/history")
    assert r.status_code == 400
    assert r.json()["code"] == "invalid_name"


def test_native_profile_rollback_no_history_400(client, voice_dir):
    r = client.post("/api/adr/v1/profiles/demo/rollback")
    assert r.status_code == 400
    assert r.json()["code"] == "rollback_failed"


def test_native_profile_rollback_roundtrip(client, voice_dir):
    """写一版历史 → 回滚恢复上一版权重, 现行版本入史。"""
    mp = voice_dir / "demo" / "meta.json"
    meta = json.loads(mp.read_text(encoding="utf-8"))
    meta["weights_history"] = [{
        "vits": "SoVITS_weights_v2/old.pth", "t2s": None, "sim": 0.81,
        "bound_at": "2026-01-01 00:00:00", "note": "被新版本替换"}]
    mp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    r = client.post("/api/adr/v1/profiles/demo/rollback")
    assert r.status_code == 200
    prof = r.json()["profile"]
    assert prof["vits_weights"] == "SoVITS_weights_v2/old.pth"
    assert prof["last_sim"] == 0.81
    # 回滚后历史里留着回滚前的 demo.pth (raw meta 无 versions 计算字段)
    assert len(prof["weights_history"]) == 1
    # 现行 (回滚前) 版本已入史
    hist = client.get("/api/adr/v1/profiles/demo/history").json()["history"]
    assert hist[-1]["vits"] == "SoVITS_weights_v2/demo.pth"
    assert hist[-1]["note"] == "回滚前版本"


def test_native_tts_post(client, engine, voice_dir):
    r = client.post("/api/adr/v1/tts",
                    json={"text": "hi", "profile": "demo", "seed": 7})
    assert r.status_code == 200
    call = engine.synth_calls[0]
    assert call["ref_audio"].endswith(("demo\\ref.wav", "demo/ref.wav"))
    assert call["seed"] == 7


def test_native_tts_get_and_stream(client, engine, voice_dir):
    r = client.get("/api/adr/v1/tts",
                   params={"text": "hi", "profile": "demo", "streaming_mode": "true"})
    assert r.status_code == 200
    _assert_stream_wav(r.content)
    assert len(engine.stream_calls) == 1


# ─── 规范步骤 b: 情绪参考路由 (native 端点) ───

def _bind_emotion(vd, tag, prompt_text=""):
    """demo 档案绑一条情绪参考 (直写文件+meta, 免 bind_emotion_ref 的时长校验)。"""
    refs = vd / "demo" / "refs"
    refs.mkdir(exist_ok=True)
    (refs / f"{tag}.wav").write_bytes(b"RIFF0000WAVEfmt ")
    mp = vd / "demo" / "meta.json"
    meta = json.loads(mp.read_text(encoding="utf-8"))
    er = dict(meta.get("emotion_refs") or {})
    er[tag] = {"ref": f"refs/{tag}.wav", "keywords": [tag],
               "prompt_text": prompt_text}
    meta["emotion_refs"] = er
    mp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def test_native_tts_emotion_routes_ref(client, engine, voice_dir):
    """emotion=tag → 合成走路由参考 + 条目转写; 无 emotion → 默认参考+档案转写。"""
    _bind_emotion(voice_dir, "moss", prompt_text="冷淡转写")
    r = client.post("/api/adr/v1/tts",
                    json={"text": "hi", "profile": "demo", "emotion": "moss"})
    assert r.status_code == 200
    call = engine.synth_calls[0]
    assert call["ref_audio"].endswith(("demo\\refs\\moss.wav", "demo/refs/moss.wav"))
    assert call["prompt_text"] == "冷淡转写"

    r = client.post("/api/adr/v1/tts", json={"text": "hi", "profile": "demo"})
    assert r.status_code == 200
    call = engine.synth_calls[1]
    assert call["ref_audio"].endswith(("demo\\ref.wav", "demo/ref.wav"))
    assert call["prompt_text"] == "参考文本"


def test_profiles_emotion_tags(client, voice_dir):
    """/profiles 暴露 emotion_tags 供 WebUI 情绪下拉填充; 未绑定为空表。"""
    assert client.get("/api/adr/v1/profiles").json()["profiles"][0]["emotion_tags"] == []
    _bind_emotion(voice_dir, "moss")
    assert client.get("/api/adr/v1/profiles").json()["profiles"][0]["emotion_tags"] == ["moss"]


# ─── 批次53: 语言标记与档案语种默认联动 ───

def test_native_tts_language_from_profile(client, engine, voice_dir):
    """text_lang/prompt_lang 省略 → 按档案 language 回填 (英文档案说英文)。"""
    (voice_dir / "demo" / "meta.json").write_text(json.dumps({
        "name": "demo", "prompt_text": "ref", "language": "en",
        "t2s_weights": None, "vits_weights": None, "style": "",
        "created_at": ""}), encoding="utf-8")
    r = client.post("/api/adr/v1/tts", json={"text": "hello", "profile": "demo"})
    assert r.status_code == 200
    call = engine.synth_calls[0]
    assert call["text_lang"] == "en"
    assert call["prompt_lang"] == "en"


def test_native_tts_language_explicit_overrides(client, engine, voice_dir):
    """显式 text_lang 不被档案语种覆盖 (中文档案说英文); prompt_lang 兜底档案语种。"""
    r = client.post("/api/adr/v1/tts",
                    json={"text": "hi", "profile": "demo", "text_lang": "EN"})
    assert r.status_code == 200
    call = engine.synth_calls[0]
    assert call["text_lang"] == "en"
    assert call["prompt_lang"] == "zh"     # 旧档案无 language 键 → 兜底 zh


def test_native_tts_language_default_zh(client, engine, voice_dir):
    """旧档案 (无 language 键) + 语言全省 → wire 兼容, 默认 zh。"""
    r = client.post("/api/adr/v1/tts", json={"text": "hi", "profile": "demo"})
    assert r.status_code == 200
    call = engine.synth_calls[0]
    assert call["text_lang"] == "zh"
    assert call["prompt_lang"] == "zh"


def test_native_profiles_language_field(client, voice_dir):
    """档案清单暴露 language 标记 (旧档案缺省 zh)。"""
    r = client.get("/api/adr/v1/profiles")
    assert r.status_code == 200
    assert r.json()["profiles"][0]["language"] == "zh"


# ─── 鉴权 (ADR_TTS_API_KEY) ───

@pytest.fixture
def auth_client(engine, monkeypatch):
    """双 key 配置: k1 / k2 (逗号分隔 + 空格, 验证解析健壮性)。

    缓存关闭: 三通道用例同 body 连发 3 次, 命中缓存会吞掉第 2/3 次合成。
    """
    monkeypatch.delenv("ADR_TTS_API_KEY", raising=False)
    monkeypatch.setenv("ADR_TTS_API_KEY", "k1, k2")
    monkeypatch.setenv("ADR_TTS_CACHE", "0")
    return TestClient(create_app(engine=engine))


def test_auth_open_by_default(engine, monkeypatch):
    """未配置 key → 完全放行 (N.E.K.O 零改造兼容)。"""
    monkeypatch.delenv("ADR_TTS_API_KEY", raising=False)
    c = TestClient(create_app(engine=engine))
    assert c.get("/api/adr/v1/health").status_code == 200
    r = c.post("/api/v2/tts", json={"text": "hi", "ref_audio_path": "a.wav"})
    assert r.status_code == 200


def test_auth_missing_key_401(auth_client):
    r = auth_client.post("/api/v2/tts", json={"text": "hi", "ref_audio_path": "a.wav"})
    assert r.status_code == 401
    # 批次84 (#13): 401 补齐 detail/code, 与全站 {"detail","message","code"} 契约一致
    assert r.json() == {"detail": "unauthorized", "message": "unauthorized",
                        "code": "unauthorized"}


def test_auth_static_pages_exempt(auth_client):
    """静态控制台页豁免 (/ /pro /easy /call): 页面无数据, 设 key 后壳导航不被拦 (批次26)。"""
    for path in ("/", "/pro", "/easy", "/call"):
        r = auth_client.get(path)
        assert r.status_code == 200, path


def test_auth_i18n_assets_exempt(auth_client):
    """i18n 运行时脚本必须随页面一起豁免: 页面 <script src="/i18n.js"> 不带凭据,
    设 key 后若 401 则全局 I 未定义 → I.init 抛错 → 四个控制台整体瘫痪 (回归防护)。"""
    assert auth_client.get("/i18n.js").status_code == 200
    for page in ("index", "pro", "easy", "call"):
        r = auth_client.get(f"/i18n-{page}.js")
        assert r.status_code == 200, page


def test_auth_health_has_engine_stage_for_desktop(auth_client):
    """桌面壳预热轮询改读 /health (而非需鉴权的 /system/stats): /health 必须豁免
    且带 engine_stage/engine_stage_text, 否则壳轮询 401 → 永久卡预热页 (回归防护)。"""
    r = auth_client.get("/api/adr/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert "engine_stage" in body and "engine_stage_text" in body
    # 批次73: 失败原因摘要随 /health 下发 (壳预热页展开区)
    assert "engine_error" in body


def test_auth_system_stats_still_requires_key(auth_client):
    """反向锁定: 修复 i18n/health 豁免时不得顺手放开带硬件+业务数据的
    /system/stats — 它仍须鉴权, 页面 JS 经 ?api_key 透传访问。"""
    r = auth_client.get("/api/adr/v1/system/stats")
    assert r.status_code == 401


def test_theme_js_served_and_pages_reference_it(client):
    """主题层: /theme.js 同源提供; 四个控制台页在 <head> 引用; 桌面壳副本与服务端一致。"""
    from pathlib import Path
    r = client.get("/theme.js")
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"]
    assert "adrTheme" in r.text and "adr.theme" in r.text
    for path in ("/", "/pro", "/easy", "/call"):
        html = client.get(path).text
        head = html.split("</head>", 1)[0]
        # 允许带版本查询 (?v=...) 破除升级后的 WebView 旧缓存
        assert '<script src="/theme.js' in head and '</script>' in head, path
    root = Path(__file__).resolve().parents[1]
    srv = (root / "adr/server/static/theme.js").read_bytes()
    assert (root / "desktop/src/theme.js").read_bytes() == srv
    i18n = (root / "adr/server/static/i18n.js").read_text(encoding="utf-8")
    for key in ("common.theme_default", "common.theme_classic", "common.theme_title"):
        assert key in i18n, key


def test_easy_console_voice_pack_wiring(client):
    """批次91: 新手控制台音色包导入/导出入口存在且接线正确, i18n 键齐全。"""
    from pathlib import Path

    html = client.get("/easy").text
    for el in ("vExportBtn", "vImportBtn", "vImportFile"):
        assert el in html, el
    assert "/export" in html and "/profiles/import" in html
    root = Path(__file__).resolve().parents[1]
    dict_js = (root / "adr/server/static/i18n-easy.js").read_text(encoding="utf-8")
    for key in ("easy.pkg_export", "easy.pkg_import", "easy.pkg_hint",
                "easy.pkg_pick_first", "easy.pkg_export_confirm",
                "easy.pkg_exporting", "easy.pkg_export_done",
                "easy.pkg_export_fail", "easy.pkg_importing",
                "easy.pkg_import_ok", "easy.pkg_import_fail",
                "easy.pkg_import_fail_msg", "easy.pkg_confirm_overwrite",
                "easy.pkg_confirm_shared"):
        assert f'"{key}"' in dict_js, key


def test_auth_wrong_key_401(auth_client):
    r = auth_client.get("/api/v2/tts",
                        params={"text": "hi", "ref_audio_path": "a.wav"},
                        headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401


def test_auth_three_credential_channels(auth_client, engine, monkeypatch):
    """Bearer 头 / X-API-Key 头 / 查询参数 三通道。

    批次127: ``?api_key=`` 默认关闭 (防凭据进历史/Referer/反代日志);
    头部两通道恒可用, 查询参数通道需 ADR_ALLOW_QUERY_API_KEY=1 才放行。
    """
    for kwargs in (
        {"headers": {"Authorization": "Bearer k1"}},
        {"headers": {"X-API-Key": "k2"}},
    ):
        r = auth_client.post("/api/v2/tts",
                             json={"text": "hi", "ref_audio_path": "a.wav"}, **kwargs)
        assert r.status_code == 200, kwargs
    assert len(engine.synth_calls) == 2

    monkeypatch.delenv("ADR_ALLOW_QUERY_API_KEY", raising=False)
    r = auth_client.post("/api/v2/tts",
                         json={"text": "hi", "ref_audio_path": "a.wav"},
                         params={"api_key": "k1"})
    assert r.status_code == 401
    assert len(engine.synth_calls) == 2

    monkeypatch.setenv("ADR_ALLOW_QUERY_API_KEY", "1")
    r = auth_client.post("/api/v2/tts",
                         json={"text": "hi", "ref_audio_path": "a.wav"},
                         params={"api_key": "k1"})
    assert r.status_code == 200
    assert len(engine.synth_calls) == 3


def test_auth_keys_exact_match(auth_client):
    """key 大小写敏感; 逗号+空格分隔解析出的 k1/k2 都可用。"""
    assert auth_client.get("/api/adr/v1/profiles",
                           headers={"X-API-Key": "K1"}).status_code == 401
    assert auth_client.get("/api/adr/v1/profiles",
                           headers={"X-API-Key": "k2"}).status_code == 200


def test_auth_health_exempt(auth_client):
    """监控探活免凭据。"""
    assert auth_client.get("/api/adr/v1/health").status_code == 200


def test_auth_readyz_exempt(auth_client, monkeypatch):
    """批次90: 容器 HEALTHCHECK 不带 key — /readyz 必须与 /health 同样豁免。"""
    from adr.models import gsv_engine

    monkeypatch.setattr(gsv_engine, "is_ready", lambda: True)
    monkeypatch.setattr(gsv_engine, "is_stalled", lambda: False)
    assert auth_client.get("/api/adr/v1/readyz").status_code == 200


def test_auth_empty_value_means_off(engine, monkeypatch):
    """ADR_TTS_API_KEY 置空串 = 未配置 → 放行。"""
    monkeypatch.setenv("ADR_TTS_API_KEY", "")
    c = TestClient(create_app(engine=engine))
    assert c.post("/api/v2/tts",
                  json={"text": "hi", "ref_audio_path": "a.wav"}).status_code == 200


# ─── 路径穿越 (Track B: pathsafe) ───

def test_v2_profile_name_traversal_rejected(client, engine):
    """profile/voice 含路径成分一律 400, 不触达引擎。"""
    for bad in ("../demo", "a/b", "..\\demo"):
        r = client.post("/api/v2/tts", json={"text": "hi", "profile": bad})
        assert r.status_code == 400, bad
        assert "invalid profile name" in r.json()["message"], bad
    assert engine.synth_calls == []
    assert engine.stream_calls == []


# ─── OpenAI 兼容面 (/v1/audio/speech + /v1/models, 批次21) ───

def test_openai_speech_wav_nonstream(client, engine, voice_dir):
    """model=档案名 + stream=false → 与 /api/v2 非流式完全同路径。"""
    r = client.post("/v1/audio/speech", json={
        "model": "demo", "input": "你好", "response_format": "wav",
        "stream": False})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("audio/wav")
    assert r.content[:4] == b"RIFF"
    call = engine.synth_calls[0]
    assert call["ref_audio"].endswith(("demo\\ref.wav", "demo/ref.wav"))
    assert call["prompt_text"] == "参考文本"          # 档案回填 prompt_text
    assert call["speed_factor"] == 1.0


def test_openai_voice_alias_fallback(client, engine, voice_dir):
    """voice 字段 (OpenAI 语义) 无 model 时作档案别名回退。"""
    r = client.post("/v1/audio/speech", json={
        "input": "hi", "voice": "demo", "response_format": "wav", "stream": False})
    assert r.status_code == 200
    assert engine.synth_calls[0]["ref_audio"].endswith(
        ("demo\\ref.wav", "demo/ref.wav"))


def test_openai_speed_passthrough(client, engine, voice_dir):
    r = client.post("/v1/audio/speech", json={
        "model": "demo", "input": "hi", "response_format": "wav",
        "stream": False, "speed": 1.3})
    assert r.status_code == 200
    assert engine.synth_calls[0]["speed_factor"] == 1.3


def test_openai_stream_wav(client, engine, voice_dir):
    """stream=true → 流式 WAV, 首块 44B 头 + 裸 PCM (默认 false, 与官方一致)。"""
    r = client.post("/v1/audio/speech", json={
        "model": "demo", "input": "hi", "response_format": "wav", "stream": True})
    assert r.status_code == 200
    _assert_stream_wav(r.content)
    assert len(engine.stream_calls) == 1
    assert engine.synth_calls == []


def test_openai_stream_speed_passthrough(client, engine, voice_dir):
    """流式 speed 透传到引擎 (批次21 补齐)。"""
    r = client.post("/v1/audio/speech", json={
        "model": "demo", "input": "hi", "response_format": "wav",
        "stream": True, "speed": 1.2})
    assert r.status_code == 200
    assert engine.stream_calls[0]["speed_factor"] == 1.2


def test_openai_unknown_model_openai_error(client, engine, voice_dir):
    """未知档案 → 400 + OpenAI 风格错误壳 (error.type / error.message)。"""
    r = client.post("/v1/audio/speech", json={
        "model": "ghost", "input": "hi", "response_format": "wav", "stream": False})
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["type"] == "invalid_request_error"
    assert "unknown profile: ghost" in err["message"]


def test_openai_bad_response_format_400(client):
    r = client.post("/v1/audio/speech", json={
        "input": "hi", "response_format": "flac"})
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["type"] == "invalid_request_error"
    assert "response_format" in err["message"]


def test_openai_models_list(client, voice_dir):
    r = client.get("/v1/models")
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "list"
    assert [m["id"] for m in body["data"]] == ["demo"]
    assert body["data"][0]["object"] == "model"
    assert body["data"][0]["owned_by"] == "adr"


def test_openai_default_format_is_mp3(client, engine, voice_dir):
    """不传 response_format → mp3 (OpenAI 官方默认); 需 ffmpeg。"""
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not on PATH")
    r = client.post("/v1/audio/speech", json={
        "model": "demo", "input": "hi", "stream": False})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("audio/mp3")


def test_openai_explicit_null_model_uses_voice(client, engine, voice_dir):
    """显式 null model (N.E.KO 可能发) + voice 别名 → 不炸。"""
    r = client.post("/v1/audio/speech", json={
        "model": None, "voice": "demo", "input": "hi",
        "response_format": "wav", "stream": False})
    assert r.status_code == 200
    assert engine.synth_calls[0]["ref_audio"].endswith(
        ("demo\\ref.wav", "demo/ref.wav"))


# ─── TTS LRU 缓存 (批次21) ───

def test_cache_hit_skips_synth(client, engine):
    """同 body 二次 POST → 命中缓存, 引擎只跑一次。"""
    body = {"text": "hi", "ref_audio_path": "a.wav"}
    r1 = client.post("/api/v2/tts", json=body)
    r2 = client.post("/api/v2/tts", json=body)
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.content == r2.content
    assert len(engine.synth_calls) == 1


def test_cache_disabled_via_env(client, engine, monkeypatch):
    """ADR_TTS_CACHE=0 → 完全旁路。"""
    monkeypatch.setenv("ADR_TTS_CACHE", "0")
    body = {"text": "hi", "ref_audio_path": "a.wav"}
    client.post("/api/v2/tts", json=body)
    client.post("/api/v2/tts", json=body)
    assert len(engine.synth_calls) == 2


def test_cache_key_includes_media_type(client, engine):
    """wav 与 raw 缓存不同条目 (key 含 media_type)。"""
    client.post("/api/v2/tts", json={"text": "hi", "ref_audio_path": "a.wav",
                                     "media_type": "wav"})
    client.post("/api/v2/tts", json={"text": "hi", "ref_audio_path": "a.wav",
                                     "media_type": "raw"})
    assert len(engine.synth_calls) == 2


def test_cache_key_includes_seed(client, engine):
    """批次88 (API-02): seed 入 key — 显式不同 seed 不再互相命中。"""
    client.post("/api/v2/tts", json={"text": "hi", "ref_audio_path": "a.wav",
                                     "seed": 1})
    client.post("/api/v2/tts", json={"text": "hi", "ref_audio_path": "a.wav",
                                     "seed": 2})
    assert len(engine.synth_calls) == 2


def test_cache_stream_bypassed(client, engine):
    """流式路径不缓存: 同 body 两次流式 → 引擎跑两次。"""
    body = {"text": "hi", "ref_audio_path": "a.wav", "streaming_mode": 1}
    client.post("/api/v2/tts", json=body)
    client.post("/api/v2/tts", json=body)
    assert len(engine.stream_calls) == 2


def test_cache_failed_synth_not_stored(client, engine):
    """合成失败不写缓存: 失败后修好, 同 body 重试会真正再合成 (共 2 次调用)。"""
    body = {"text": "hi", "ref_audio_path": "a.wav"}
    engine.fail = True
    assert client.post("/api/v2/tts", json=body).status_code == 500  # 批次84: 内部故障
    engine.fail = False
    assert client.post("/api/v2/tts", json=body).status_code == 200
    assert len(engine.synth_calls) == 2


def test_cache_persists_across_restart(client, engine):
    """落盘持久化 (批次22): 合成结果写盘; 模拟重启 (内存态清零) 后仍命中。"""
    body = {"text": "hi", "ref_audio_path": "a.wav"}
    r1 = client.post("/api/v2/tts", json=body)
    assert r1.status_code == 200
    files = list(tts_cache._dir().iterdir())
    assert len(files) == 1 and files[0].suffix == ".wav"
    # 模拟进程重启: 内存态清零, _loaded 复位, 盘上副本保留
    with tts_cache._lock:
        tts_cache._cache.clear()
        tts_cache._total_bytes = 0
        tts_cache._loaded = False
    r2 = client.post("/api/v2/tts", json=body)
    assert r2.status_code == 200
    assert r1.content == r2.content
    assert len(engine.synth_calls) == 1  # 引擎没有重跑


def test_cache_persist_evict_removes_file(client, engine, monkeypatch):
    """LRU 逐出同步删盘上副本 (限额 1 条, 盘上只剩最新)。"""
    monkeypatch.setenv("ADR_TTS_CACHE_MAX", "1")
    client.post("/api/v2/tts", json={"text": "hi", "ref_audio_path": "a.wav"})
    client.post("/api/v2/tts", json={"text": "yo", "ref_audio_path": "a.wav"})
    names = [p.name for p in tts_cache._dir().iterdir()]
    assert len(names) == 1


def test_v2_stream_speed_factor_passthrough(client, engine):
    """v2 流式 speed_factor 透传 (批次21 补齐; ==1.0 也照传, 引擎自行短路)。"""
    r = client.post("/api/v2/tts", json={
        "text": "hi", "ref_audio_path": "a.wav",
        "streaming_mode": 1, "speed_factor": 1.2})
    assert r.status_code == 200
    _assert_stream_wav(r.content)
    assert engine.stream_calls[0]["speed_factor"] == 1.2


# ─── 批次50: console 续训校验 (train/start resume_from 透传前置检查) ───

def _mk_train_audio(tmp_path, monkeypatch):
    """批次78 (#11): 训练音频须落在 UPLOAD_DIR 内, 用例内把上传目录指向 tmp_path。"""
    from adr.server import console
    monkeypatch.setattr(console, "UPLOAD_DIR", tmp_path)
    p = tmp_path / "in.wav"
    p.write_bytes(b"RIFF0000WAVEfmt ")  # 只过存在性检查, 不会真起训练
    return str(p)


def test_train_resume_ghost_profile_400(client, tmp_path, monkeypatch):
    """续训档案不存在 → 400, 不起任何子进程。"""
    from adr.models import voice_library
    monkeypatch.setattr(voice_library, "VOICES_DIR", tmp_path / "voices")
    r = client.post("/api/adr/v1/train/start", json={
        "audio_path": _mk_train_audio(tmp_path, monkeypatch),
        "gate_on": False, "resume_from": "幽灵"})
    assert r.status_code == 400
    assert "续训档案不存在" in r.json()["detail"]
    assert client.get("/api/adr/v1/train/status").json()["state"] != "running"


def test_train_resume_profile_without_weights_400(client, tmp_path, monkeypatch):
    """档案无微调权重 (纯零样本建档) → 400 提示先完成一次普通微调。"""
    from adr.models import voice_library
    vd = tmp_path / "voices"
    (vd / "裸档").mkdir(parents=True)
    (vd / "裸档" / "meta.json").write_text(json.dumps(
        {"name": "裸档", "prompt_text": "", "vits_weights": None}),
        encoding="utf-8")
    monkeypatch.setattr(voice_library, "VOICES_DIR", vd)
    r = client.post("/api/adr/v1/train/start", json={
        "audio_path": _mk_train_audio(tmp_path, monkeypatch),
        "gate_on": False, "resume_from": "裸档"})
    assert r.status_code == 400
    assert "无微调权重" in r.json()["detail"]
    assert client.get("/api/adr/v1/train/status").json()["state"] != "running"
