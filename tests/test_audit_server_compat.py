"""批次66: server_compat 审计修复回归 (#20 #23 #24 #25 #26 #27 #37 #38 #39 #40 #41 #42)。

FakeEngine 不加载真模型; 档案库 / 缓存目录全部 tmp_path 隔离。
"""
import asyncio
import json
import logging

import numpy as np
import pytest
from fastapi.testclient import TestClient

from adr.core.audit import text_fp
from adr.server import create_app, tts_cache


class FakeEngine:
    def __init__(self):
        self.fail = None          # 待抛异常 (None = 正常)
        self.waiting = 0          # 模拟排队数
        self.synth_calls = 0
        self.stream_kw = []       # 批次69: 记录 synthesize_stream 实参

    def queue_depth(self):
        return self.waiting

    def synthesize(self, text, ref_audio, **kw):
        self.synth_calls += 1
        if self.fail:
            raise self.fail
        return np.full(320, 0.1, np.float32), 32000

    def synthesize_stream(self, text, ref_audio, **kw):
        self.stream_kw.append(dict(kw))
        yield np.full(160, 0.1, np.float32), 32000
        if self.fail:
            raise self.fail
        yield np.full(160, 0.1, np.float32), 32000

    def warmup(self, vits_weights=None, t2s_weights=None):
        if self.fail:
            raise self.fail


@pytest.fixture(autouse=True)
def _iso(monkeypatch, tmp_path):
    monkeypatch.delenv("ADR_TTS_API_KEY", raising=False)
    monkeypatch.setenv("ADR_TTS_CACHE", "0")
    monkeypatch.setenv("ADR_TTS_CACHE_DIR", str(tmp_path / "tts_cache"))
    tts_cache.clear()
    yield
    tts_cache.clear()


@pytest.fixture
def engine():
    return FakeEngine()


@pytest.fixture
def client(engine):
    return TestClient(create_app(engine=engine))


@pytest.fixture
def voice_dir(tmp_path, monkeypatch):
    from adr.models import voice_library
    vd = tmp_path / "voices"
    (vd / "demo").mkdir(parents=True)
    (vd / "demo" / "ref.wav").write_bytes(b"RIFF0000WAVEfmt ")
    (vd / "demo" / "meta.json").write_text(json.dumps({
        "name": "demo", "prompt_text": "参考", "t2s_weights": None,
        "vits_weights": None}), encoding="utf-8")
    (vd / "bad").mkdir()
    (vd / "bad" / "meta.json").write_text("{not json", encoding="utf-8")
    (vd / "bad" / "ref.wav").write_bytes(b"RIFF")
    monkeypatch.setattr(voice_library, "VOICES_DIR", vd)
    return vd


def _oom():
    import torch
    return torch.cuda.OutOfMemoryError("CUDA out of memory")


BODY = {"text": "hi", "ref_audio_path": "a.wav"}


# ─── 批次88 (PERF-04): v3 文本累积器 ───

def test_text_buffer_accumulates_and_splits():
    """list 累积 + 惰性 join 后语义不变: 整句切分/残留/flush。"""
    from adr.server.v3_compat import _TextBuffer

    buf = _TextBuffer()
    for piece in ["你", "好。", "世界", "！", "尾巴"]:
        buf.append(piece)
    assert buf.content == "你好。世界！尾巴"
    assert buf.extract_sentences() == ["你好。", "世界！"]
    assert buf.content == "尾巴"
    assert buf.extract_sentences() == []      # 无标点 → 不提前切
    buf.append("结束。")
    assert buf.flush() == "尾巴结束。"
    assert buf.content == ""


# ─── #23 / #25 服务端日志 (wire 不变) ───

def test_v2_failure_logs_traceback_keeps_500(client, engine, caplog):
    engine.fail = RuntimeError("boom")
    with caplog.at_level(logging.ERROR, logger="adr.server.v2_compat"):
        r = client.post("/api/v2/tts", json=BODY)
    # 批次84 (#12): 未预期内部故障从 400 改为 500, code/wire 字段不变
    assert r.status_code == 500 and r.json()["code"] == "internal_error"
    assert any(rec.exc_info for rec in caplog.records)


def test_v2_stream_oom_logged(client, engine, caplog):
    engine.fail = _oom()
    with caplog.at_level(logging.WARNING, logger="adr.server.v2_compat"):
        r = client.post("/api/v2/tts", json=dict(BODY, streaming_mode=1))
    assert r.status_code == 200          # GSV parity: 截断不改状态码
    assert any("OOM" in rec.getMessage() for rec in caplog.records
               if rec.name == "adr.server.v2_compat")


# ─── #24 热换权重 OOM ───

@pytest.mark.parametrize("ep", ["set_gpt_weights", "set_sovits_weights"])
def test_set_weights_oom_503(client, engine, tmp_path, ep, monkeypatch):
    from adr.server import v2_compat
    monkeypatch.setattr(v2_compat, "_validate_weights_file", lambda p: None)
    engine.fail = _oom()
    r = client.get(f"/api/v2/{ep}", params={"weights_path": str(tmp_path / "w.pth")})
    assert r.status_code == 503 and r.json()["code"] == "cuda_oom"


# ─── 批次99 (R4-API-01): 相对权重路径统一按 GSV_DIR 解析 ───

def test_relative_weights_resolved_against_gsv_dir(client, engine, monkeypatch, tmp_path):
    """文档化写法 GPT_weights_v2/xxx.ckpt 不再依赖进程 cwd。

    预检与加载此前基准不同: 预检按 GSV_DIR 找到文件放行, 引擎按 cwd 解析
    → not found。这里断言 v2 层回填的是 GSV_DIR 下的绝对路径。
    """
    from adr.models import gsv_engine
    from adr.server import v2_compat

    gsv = tmp_path / "gsv"
    wdir = gsv / "GPT_weights_v2"
    wdir.mkdir(parents=True)
    (wdir / "demo.ckpt").write_bytes(b"x")
    monkeypatch.setattr(gsv_engine, "GSV_DIR", gsv)
    # 真校验会 torch.load 这个 1 字节假权重, 这里只测路径解析链路
    monkeypatch.setattr(v2_compat, "_validate_weights_file", lambda p: None)

    seen = {}

    def _synth(text, ref_audio, **kw):
        seen.update(kw)
        return np.full(160, 0.1, np.float32), 32000

    monkeypatch.setattr(engine, "synthesize", _synth)
    r = client.post("/api/v2/tts",
                    json=dict(BODY, t2s_weights="GPT_weights_v2/demo.ckpt"))
    assert r.status_code == 200
    assert seen["t2s_weights"] == str((wdir / "demo.ckpt").resolve())


# ─── #40 文本长度 / 数值边界 ───

def test_text_too_long_413(client, engine, monkeypatch):
    monkeypatch.setenv("ADR_TTS_MAX_TEXT_CHARS", "10")
    r = client.post("/api/v2/tts", json=dict(BODY, text="a" * 11))
    assert r.status_code == 413 and r.json()["code"] == "payload_too_large"
    assert engine.synth_calls == 0
    assert client.post("/api/v2/tts", json=dict(BODY, text="a" * 10)).status_code == 200


@pytest.mark.parametrize("field, val", [
    ("speed_factor", 0), ("speed_factor", -1), ("speed_factor", 100),
    ("top_k", 0), ("top_p", 1.5), ("temperature", -0.1),
])
def test_numeric_bounds_400(client, engine, field, val):
    r = client.post("/api/v2/tts", json=dict(BODY, **{field: val}))
    assert r.status_code == 400 and r.json()["code"] == "invalid_params"
    assert engine.synth_calls == 0


def test_openai_speed_bound(client, voice_dir):
    r = client.post("/v1/audio/speech", json={"input": "hi", "model": "demo",
                                              "speed": 0, "stream": False})
    assert r.status_code == 400
    assert "speed_factor out of range" in r.json()["error"]["message"]


def test_normal_params_pass(client):
    r = client.post("/api/v2/tts", json=dict(
        BODY, speed_factor=1.5, top_k=15, top_p=1, temperature=1))
    assert r.status_code == 200


# ─── 批次69: 语言入口白名单 (此前非法值穿到合批层 assert, 同组连坐) ───

@pytest.mark.parametrize("field", ["text_lang", "prompt_lang"])
def test_v2_unsupported_lang_400(client, engine, field):
    r = client.post("/api/v2/tts", json=dict(BODY, **{field: "klingon"}))
    assert r.status_code == 400 and r.json()["code"] == "invalid_params"
    assert field in r.json()["message"]
    assert engine.synth_calls == 0
    # 合法语种 (v2_languages 全集内) 照常放行
    assert client.post("/api/v2/tts",
                       json=dict(BODY, **{field: "yue"})).status_code == 200


# ─── #42 ref_audio_path 普通文件 + 大小上限 ───

def test_ref_audio_dir_rejected(client, engine, tmp_path):
    r = client.post("/api/v2/tts", json=dict(BODY, ref_audio_path=str(tmp_path)))
    assert r.status_code == 400 and r.json()["code"] == "invalid_params"
    assert engine.synth_calls == 0


def test_ref_audio_size_cap(client, engine, tmp_path, monkeypatch):
    monkeypatch.setenv("ADR_TTS_REF_MAX_MB", "1")
    big = tmp_path / "big.wav"
    big.write_bytes(b"\0" * (1024 * 1024 + 1))
    r = client.post("/api/v2/tts", json=dict(BODY, ref_audio_path=str(big)))
    assert r.status_code == 400 and r.json()["code"] == "invalid_params"
    small = tmp_path / "s.wav"
    small.write_bytes(b"RIFF")
    assert client.post("/api/v2/tts", json=dict(
        BODY, ref_audio_path=str(small))).status_code == 200


# ─── #41 排队上限 → 503 busy ───

@pytest.mark.parametrize("mode", [0, 1])
def test_queue_cap_busy(client, engine, monkeypatch, mode):
    monkeypatch.setenv("ADR_TTS_MAX_QUEUE", "2")
    engine.waiting = 2
    r = client.post("/api/v2/tts", json=dict(BODY, streaming_mode=mode))
    assert r.status_code == 503 and r.json()["code"] == "busy"
    engine.waiting = 1
    assert client.post("/api/v2/tts", json=dict(BODY, streaming_mode=mode)).status_code == 200


# ─── #26 / #39 / #41 v3 WS ───

def _ws(client):
    return client.websocket_connect("/api/v3/tts/stream-input")


@pytest.mark.parametrize("frame", ["not json", "[1, 2]", "42"])
def test_v3_bad_frame_keeps_session(client, voice_dir, frame):
    with _ws(client) as ws:
        ws.send_text(frame)
        msg = ws.receive_json()
        assert msg["type"] == "error" and msg["code"] == "invalid_params"
        ws.send_json({"cmd": "init", "voice_id": "demo"})   # 会话仍可用
        assert ws.receive_json() == {"type": "ready", "voice_id": "demo"}


def test_v3_append_buffer_cap(client, voice_dir, monkeypatch):
    monkeypatch.setenv("ADR_TTS_MAX_TEXT_CHARS", "10")
    with _ws(client) as ws:
        ws.send_json({"cmd": "init", "voice_id": "demo"})
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({"cmd": "append", "data": "a" * 6})
        ws.send_json({"cmd": "append", "data": "b" * 6})   # 累计 12 > 10
        msg = ws.receive_json()
        assert msg["code"] == "payload_too_large"
        ws.send_json({"cmd": "text", "data": "c" * 11})
        assert ws.receive_json()["code"] == "payload_too_large"


def test_v3_busy_when_queue_full(client, engine, voice_dir, monkeypatch):
    monkeypatch.setenv("ADR_TTS_MAX_QUEUE", "1")
    engine.waiting = 1
    with _ws(client) as ws:
        ws.send_json({"cmd": "init", "voice_id": "demo"})
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({"cmd": "text", "data": "你好"})
        assert ws.receive_json() == {"type": "error", "code": "busy",
                                     "message": "busy: synthesis queue full"}


def _drain_sentence(ws) -> int:
    """读到 sentence_done 为止 (跳过二进制音频帧), 返回音频帧数。"""
    assert ws.receive_json()["type"] == "sentence"
    n = 0
    while True:
        m = ws.receive()
        if m.get("bytes") is not None:
            n += 1
            continue
        msg = json.loads(m["text"])
        assert msg["type"] != "error", msg
        if msg["type"] == "sentence_done":
            return n


# ─── 批次69: v3 overrides 采样叠加 + 非法值错误帧 ───

def test_v3_overrides_applied_to_engine(client, engine, voice_dir):
    with _ws(client) as ws:
        ws.send_json({"cmd": "init", "voice_id": "demo",
                      "top_k": 5, "top_p": 0.8, "temperature": 0.9,
                      "speed_factor": 1.2, "seed": 7})
        assert ws.receive_json() == {"type": "ready", "voice_id": "demo"}
        ws.send_json({"cmd": "text", "data": "你好"})
        assert _drain_sentence(ws) == 2          # FakeEngine 两帧
    kw = engine.stream_kw[0]
    assert (kw["top_k"], kw["top_p"], kw["temperature"]) == (5, 0.8, 0.9)
    assert kw["speed_factor"] == 1.2 and kw["head_seed"] == 7


@pytest.mark.parametrize("overrides, needle", [
    ({"top_k": 0}, "top_k"),
    ({"text_lang": "klingon"}, "text_lang"),
    ({"speed_factor": 0}, "speed_factor"),
])
def test_v3_invalid_overrides_error_frame(client, voice_dir, overrides, needle):
    # 非法 overrides 回错误帧 (不静默忽略), 会话保持可用
    with _ws(client) as ws:
        ws.send_json({"cmd": "init", "voice_id": "demo", **overrides})
        msg = ws.receive_json()
        assert msg["type"] == "error" and msg["code"] == "invalid_params"
        assert needle in msg["message"]
        ws.send_json({"cmd": "init", "voice_id": "demo"})
        assert ws.receive_json() == {"type": "ready", "voice_id": "demo"}


def test_v3_voices_logs_bad_profile(client, voice_dir, caplog):
    with caplog.at_level(logging.WARNING, logger="adr.server.v3_compat"):
        ids = [v["id"] for v in client.get("/api/v3/voices").json()]
    assert "bad" in ids                     # 行为不变: 坏档案仍列出
    # S6: 档案名可能是人名, 日志只留指纹
    assert any(f"fp={text_fp('bad')}" in rec.getMessage()
               for rec in caplog.records)


# ─── #27 / #37 / #20 / #38 native ───

def test_native_profiles_logs_bad_profile(client, voice_dir, caplog):
    with caplog.at_level(logging.WARNING, logger="adr.server.native"):
        names = [p["name"] for p in client.get("/api/adr/v1/profiles").json()["profiles"]]
    assert names == ["demo"]
    # S6: 档案名可能是人名, 日志只留指纹
    assert any(f"fp={text_fp('bad')}" in rec.getMessage()
               for rec in caplog.records)


def test_health_no_absolute_paths(client, tmp_path):
    w = str(tmp_path / "secret_user" / "GPT_weights_v2" / "x.ckpt")
    client.app.state.t2s_weights = w
    client.app.state.vits_weights = w
    body = client.get("/api/adr/v1/health").json()
    assert body["weights"] == {"t2s": "x.ckpt", "vits": "x.ckpt"}
    assert "secret_user" not in json.dumps(body)
    for k in ("engine_ready", "engine_stage", "engine_stage_text", "engine_error",
              "queue_depth", "synth_busy"):
        assert k in body


def test_export_missing_profile_404(client, voice_dir):
    r = client.get("/api/adr/v1/profiles/ghost/export")
    assert r.status_code == 404 and r.json()["code"] == "export_failed"


def test_export_other_valueerror_400(client, voice_dir, monkeypatch):
    from adr.models import voice_package
    from adr.server import local_account

    def _raise(name, out, *a, **k):
        raise ValueError("权重文件不存在: x.pth")   # 文案含"不存在"也不再误判 404
    monkeypatch.setattr(voice_package, "export_voice", _raise)
    monkeypatch.setattr(local_account, "verify_password", lambda p: p == "pw")
    r = client.get("/api/adr/v1/profiles/demo/export",
                   headers={"x-adr-password": "pw"})
    assert r.status_code == 400 and r.json()["code"] == "export_failed"


def test_import_upload_cap_413(client, monkeypatch, tmp_path):
    from adr.models import voice_package
    monkeypatch.setenv("ADR_PROFILE_IMPORT_MAX_MB", "1")
    called = []
    monkeypatch.setattr(voice_package, "import_voice",
                        lambda *a, **k: called.append(a))
    r = client.post("/api/adr/v1/profiles/import",
                    files={"package": ("x.adrvoice", b"\0" * (2 << 20))})
    assert r.status_code == 413 and r.json()["code"] == "payload_too_large"
    assert called == []


@pytest.fixture
def parse_spy(monkeypatch):
    # 批次66: 记录 multipart 解析器是否真正吃进了文件数据
    import python_multipart
    fed = []
    real_write = python_multipart.MultipartParser.write

    def spy(self, data):
        fed.append(len(data))
        return real_write(self, data)
    monkeypatch.setattr(python_multipart.MultipartParser, "write", spy)
    return fed


def test_import_cap_rejects_before_parse_content_length(client, monkeypatch,
                                                        parse_spy):
    # #38: Content-Length 超限 → 解析前 413, 一字节都不进解析器/临时盘
    monkeypatch.setenv("ADR_PROFILE_IMPORT_MAX_MB", "1")
    r = client.post("/api/adr/v1/profiles/import",
                    files={"package": ("x.adrvoice", b"\0" * (2 << 20))})
    assert r.status_code == 413 and r.json()["code"] == "payload_too_large"
    assert parse_spy == []


def test_import_cap_rejects_chunked_without_length(client, monkeypatch,
                                                   parse_spy):
    # #38: 无 Content-Length (chunked) 也在计数越限时中断, 不喂给解析器
    monkeypatch.setenv("ADR_PROFILE_IMPORT_MAX_MB", "1")
    b = "XBOUND"
    head = (f"--{b}\r\nContent-Disposition: form-data; name=\"package\"; "
            f"filename=\"x.adrvoice\"\r\n\r\n").encode()

    def gen():
        yield head
        for _ in range(4):
            yield b"\0" * (1 << 20)
        yield f"\r\n--{b}--\r\n".encode()
    r = client.post("/api/adr/v1/profiles/import", content=gen(),
                    headers={"content-type": f"multipart/form-data; boundary={b}"})
    assert r.status_code == 413 and r.json()["code"] == "payload_too_large"
    assert sum(parse_spy) <= (1 << 20) + len(head)


def test_import_under_cap_still_works(client, monkeypatch):
    from adr.models import gsv_engine, voice_package
    monkeypatch.setenv("ADR_PROFILE_IMPORT_MAX_MB", "1")
    got = []
    monkeypatch.setattr(
        voice_package, "import_voice",
        lambda tmp, name, ow, progress=None, force=False:
            got.append((name, ow, force)) or {"name": "v"})
    monkeypatch.setattr(gsv_engine, "try_schedule_profile", lambda: None)
    r = client.post("/api/adr/v1/profiles/import",
                    files={"package": ("x.adrvoice", b"PK" * 1000)},
                    data={"name": "v", "overwrite": "true"})
    assert r.status_code == 200 and r.json() == {"imported": {"name": "v"}}
    assert got == [("v", True, False)]


# ─── P0-2 OpenAI 兼容层与官方 SDK 对齐 ───

def test_openai_standard_model_voice_uses_default_profile(client, voice_dir):
    # tts-1 / alloy 是 OpenAI 标准名, 不当作 ADR 档案, 回退默认档案
    client.app.state.default_profile = "demo"
    r = client.post("/v1/audio/speech", json={
        "model": "tts-1", "voice": "alloy", "input": "hi",
        "response_format": "wav"})
    assert r.status_code == 200
    assert r.content[:4] == b"RIFF"


def test_openai_stream_default_false(client, voice_dir):
    # 官方 SDK 默认非流式: 整段音频 (有 Content-Length); stream=true 才流式
    body = {"input": "hi", "model": "demo", "response_format": "wav"}
    r = client.post("/v1/audio/speech", json=body)
    assert r.status_code == 200 and "content-length" in r.headers
    r2 = client.post("/v1/audio/speech", json=dict(body, stream=True))
    assert r2.status_code == 200
    assert "content-length" not in {k.lower() for k in r2.headers}


def test_openai_custom_profile_still_resolves(client, voice_dir):
    r = client.post("/v1/audio/speech", json={
        "model": "demo", "input": "hi", "response_format": "wav"})
    assert r.status_code == 200
    assert r.content[:4] == b"RIFF"


def test_openai_unknown_profile_keeps_error(client, voice_dir):
    # 自定义档案名笔误不能被静默换成默认人声
    client.app.state.default_profile = "demo"
    r = client.post("/v1/audio/speech", json={
        "model": "typo-voice", "input": "hi", "response_format": "wav"})
    assert r.status_code == 400
    assert "error" in r.json()


# ─── 批次70: OpenAI 官方 SDK 端到端 (不再只手搓 HTTP 请求体) ───

def _sdk_call(app, call):
    """用 openai 官方 SDK 打 ASGI 应用 (不占端口), 返回 call(sdk) 的结果。"""
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")

    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport,
                                     base_url="http://test") as hc:
            async with openai.AsyncOpenAI(api_key="sk-test",
                                          base_url="http://test/v1",
                                          http_client=hc) as sdk:
                return await call(sdk)

    return asyncio.run(run())


def test_openai_sdk_non_streaming_default(client, engine, voice_dir):
    """官方 SDK 默认参数 (model=tts-1 / voice=alloy / 不传 stream):
    回退默认档案 + 整段 WAV (非流式)。"""
    client.app.state.default_profile = "demo"

    async def call(sdk):
        return await sdk.audio.speech.create(
            model="tts-1", voice="alloy", input="hi", response_format="wav")

    resp = _sdk_call(client.app, call)
    audio = resp.content
    assert audio[:4] == b"RIFF"
    # 完整 WAV: data 段长度 == 总长 - 8 字节头 (流式则是首块 + 裸 PCM)
    assert int.from_bytes(audio[4:8], "little") == len(audio) - 8
    assert engine.synth_calls == 1


def test_openai_sdk_error_shell(client, voice_dir):
    """标准 SDK 的 BadRequestError 外壳: 错误体可被官方异常正常解析。"""
    openai = pytest.importorskip("openai")
    client.app.state.default_profile = "demo"

    async def call(sdk):
        return await sdk.audio.speech.create(
            model="tts-1", voice="alloy", input="hi",
            response_format="wav", speed=0)

    with pytest.raises(openai.BadRequestError) as ei:
        _sdk_call(client.app, call)
    assert "speed_factor out of range" in str(ei.value)


# ─── M1 (批次129): Q7 回归 — 编码/落盘不得在事件循环线程 ───

def test_encode_and_cache_runs_off_event_loop(client, engine, voice_dir, monkeypatch):
    """非流式响应的 ffmpeg 编码 + 缓存落盘必须在工作线程执行。

    判据: 在工作线程里 ``asyncio.get_running_loop()`` 必然抛 RuntimeError;
    若实现退回事件循环内同步调用, 这里会拿到 running loop 而失败。
    (Q7 原问题: 单请求即可阻塞 /health 与流式首包)
    """
    import asyncio
    import threading

    from adr.server import v2_compat

    real = v2_compat._encode_and_cache
    seen: dict = {}

    def spy(*args, **kw):
        try:
            asyncio.get_running_loop()
            seen["in_loop"] = True
        except RuntimeError:
            seen["in_loop"] = False
        seen["thread"] = threading.current_thread().name
        return real(*args, **kw)

    monkeypatch.setattr(v2_compat, "_encode_and_cache", spy)

    r = client.post("/api/v2/tts", json=dict(BODY, media_type="wav"))
    assert r.status_code == 200
    assert r.content[:4] == b"RIFF"
    assert seen.get("in_loop") is False, (
        f"编码/落盘发生在事件循环线程 ({seen.get('thread')}), Q7 回归"
    )
    assert engine.synth_calls == 1


# ─── 批次100 (P3-03): 错误原文不泄漏本机绝对路径 ───

def test_wire_exc_redacts_absolute_paths():
    from adr.server.v2_compat import _wire_exc

    win = RuntimeError(r"load failed: C:\Users\alice\AppData\Local\ADR\w\voice.pth")
    out = _wire_exc(win)
    assert "Users" not in out and "voice.pth" in out

    posix = RuntimeError("open /home/alice/adr/weights/voice.pth failed")
    out = _wire_exc(posix)
    assert "alice" not in out and "voice.pth" in out
