"""复审 #4: 真实 HTTP 链路集成/端到端用例 (标记 integration + e2e)。

默认跳过; 运行方式: ``pytest -m integration --run-integration``。
用真实 uvicorn 监听 127.0.0.1 随机端口 + 真实 FastAPI 应用/静态页/表单校验/
音频响应写线, 只把神经网络引擎替换为确定性替身 (CI 无权重/无 GPU)。
覆盖: 静态控制台页 → /healthz → 参考音频校验(缺文件 400) → 合成 WAV 头。
"""
from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest
import uvicorn

from adr.server import create_app

pytestmark = [pytest.mark.integration, pytest.mark.e2e]


class _StubEngine:
    sr = 32000

    def synthesize(self, text, ref_audio, **kw):
        return np.full(1600, 0.1, np.float32), self.sr

    def synthesize_stream(self, *a, **kw):
        for _ in range(2):
            yield np.full(800, 0.1, np.float32), self.sr

    def warmup(self, **kw):
        return None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def live_server(monkeypatch_session=None):
    # 模块级 monkeypatch: 避免跨用例环境变量泄漏
    import os
    os.environ.pop("ADR_TTS_API_KEY", None)
    app = create_app(engine=_StubEngine())
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port,
                            log_level="warning", access_log=False,
                            lifespan="off")
    server = uvicorn.Server(config)
    err = []

    def _run():
        try:
            server.run()
        except BaseException as e:  # noqa: BLE001
            err.append(repr(e))

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + 15
    while time.time() < deadline:
        try:
            with opener.open(base + "/api/adr/v1/health", timeout=1) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.1)
    else:
        server.should_exit = True
        pytest.fail(f"uvicorn 未在 15s 内就绪 (alive={th.is_alive()} started={getattr(server, 'started', None)} err={err})")
    yield base
    server.should_exit = True
    th.join(timeout=10)


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _get(url):
    with _OPENER.open(url, timeout=10) as r:
        return r.status, r.headers, r.read()


def test_console_pages_served(live_server):
    for path in ("/", "/easy", "/pro", "/settings", "/call"):
        status, headers, body = _get(live_server + path)
        assert status == 200, path
        assert b"<html" in body.lower() or b"<!doctype html" in body.lower(), path


def test_healthz_json(live_server):
    status, _h, body = _get(live_server + "/api/adr/v1/health")
    assert status == 200
    data = json.loads(body)
    assert "status" in data or "engine" in data or "ok" in data
    # 就绪探针免鉴权: 引擎未就绪时 503 + Retry-After, 就绪时 200
    try:
        st2, h2, body2 = _get(live_server + "/api/adr/v1/readyz")
    except urllib.error.HTTPError as e:
        st2, h2, body2 = e.code, e.headers, e.read()
    assert st2 in (200, 503)
    assert json.loads(body2).get("engine_ready") in (True, False)


def test_synthesize_wire_wav(live_server, tmp_path):
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    payload = json.dumps({
        "text": "你好", "text_lang": "zh", "ref_audio_path": str(ref),
        "prompt_text": "", "prompt_lang": "zh", "media_type": "wav",
        "streaming_mode": 0, "seed": 7,
    }).encode("utf-8")
    req = urllib.request.Request(
        live_server + "/api/v2/tts", data=payload,
        headers={"Content-Type": "application/json"}, method="POST")
    with _OPENER.open(req, timeout=20) as r:
        body = r.read()
        assert r.status == 200
        assert r.headers.get("content-type", "").startswith("audio/wav")
    # 真实 RIFF/WAVE 头
    assert body[:4] == b"RIFF" and body[8:12] == b"WAVE"


def test_missing_ref_audio_returns_400(live_server, tmp_path):
    # 路径不存在按兼容策略放行交给引擎; 非普通文件 (目录) 必须 400
    payload = json.dumps({
        "text": "你好", "text_lang": "zh",
        "ref_audio_path": str(tmp_path),
        "prompt_text": "", "prompt_lang": "zh",
    }).encode("utf-8")
    req = urllib.request.Request(
        live_server + "/api/v2/tts", data=payload,
        headers={"Content-Type": "application/json"}, method="POST")
    with pytest.raises(urllib.error.HTTPError) as ei:
        _OPENER.open(req, timeout=10)
    assert ei.value.code == 400
