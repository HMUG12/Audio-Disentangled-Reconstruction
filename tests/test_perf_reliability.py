"""复审 #6: 轻量性能回归 + 可靠性(故障注入/恢复)用例。

带 slow marker 的性能用例默认跳过 (--run-slow 运行)。
"""
from __future__ import annotations

import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from adr.server import create_app


class _Fake:
    sr = 32000

    def synthesize(self, text, ref_audio, **kw):
        return np.full(self.sr // 10, 0.1, np.float32), self.sr

    def synthesize_stream(self, *a, **kw):
        for _ in range(2):
            yield np.full(800, 0.1, np.float32), self.sr

    def warmup(self, **kw):
        return None


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("ADR_TTS_API_KEY", raising=False)
    monkeypatch.delenv("ADR_TTS_CACHE", raising=False)
    monkeypatch.setenv("ADR_TTS_CACHE_DIR", str(tmp_path / "cache"))
    from adr.server import tts_cache
    tts_cache.clear()
    yield TestClient(create_app(engine=_Fake()))
    tts_cache.clear()


@pytest.mark.slow
def test_synth_latency_p95_under_1500ms(client, tmp_path):
    """性能回归: 20 次合成请求 (缓存关闭) p95 应 < 1.5s (stub 引擎, CI 安全余量)。"""
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    body = {"text": "你好", "text_lang": "zh", "ref_audio_path": str(ref),
            "prompt_text": "", "prompt_lang": "zh", "media_type": "wav",
            "streaming_mode": 0, "seed": 7}
    lat = []
    for i in range(20):
        body["seed"] = i
        t0 = time.perf_counter()
        r = client.post("/api/v2/tts", json=body)
        lat.append((time.perf_counter() - t0) * 1000.0)
        assert r.status_code == 200
    lat.sort()
    p95 = lat[int(0.95 * (len(lat) - 1))]
    assert p95 < 1500.0, f"p95={p95:.1f}ms"


def test_engine_exception_is_isolated_and_next_request_ok(client, tmp_path):
    """故障注入: 引擎单次抛异常后, 下一请求仍正常 (错误映射 + 无残留状态)。"""
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    body = {"text": "你好", "text_lang": "zh", "ref_audio_path": str(ref),
            "prompt_text": "", "prompt_lang": "zh", "media_type": "wav",
            "streaming_mode": 0, "seed": 7}
    engine = client.app.state.engine
    orig = engine.synthesize

    def boom(*a, **k):
        raise RuntimeError("injected failure")
    engine.synthesize = boom
    r1 = client.post("/api/v2/tts", json=body)
    assert r1.status_code >= 500 or r1.status_code == 400
    engine.synthesize = orig
    r2 = client.post("/api/v2/tts", json=body)
    assert r2.status_code == 200 and r2.content[:4] == b"RIFF"
