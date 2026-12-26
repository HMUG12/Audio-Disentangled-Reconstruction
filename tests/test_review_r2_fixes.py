"""第二轮复审 (#1/#2/#6/#7/#9/#10/#11/#12) 修复的回归测试。

只覆盖本轮能确定性验证的行为面; Shell/Rust 侧对应测试在
desktop/src-tauri/src/tests.rs。
"""
import json
import os

import pytest
from fastapi.responses import JSONResponse


# ---------------------------------------------------------------------------
# #9 OpenAI 兼容层错误映射 + Retry-After 保留
# ---------------------------------------------------------------------------

def _rewrite(status: int, body: dict, headers: dict | None = None):
    from adr.server import openai_compat
    resp = JSONResponse(status_code=status, content=body, headers=headers)
    return openai_compat._rewrite(resp)


def test_openai_error_types_by_status():
    from adr.server import openai_compat

    assert openai_compat._error_type(400) == "invalid_request_error"
    assert openai_compat._error_type(401) == "authentication_error"
    assert openai_compat._error_type(403) == "authentication_error"
    assert openai_compat._error_type(404) == "not_found_error"
    assert openai_compat._error_type(429) == "rate_limit_error"
    assert openai_compat._error_type(503) == "server_error"
    assert openai_compat._error_type(500) == "server_error"


def test_openai_503_preserves_retry_after_and_server_error():
    resp = _rewrite(503, {"message": "引擎预热中", "code": "engine_loading"},
                    headers={"Retry-After": "5"})
    assert resp.status_code == 503
    assert resp.headers.get("retry-after") == "5"
    err = json.loads(resp.body)["error"]
    assert err["type"] == "server_error"
    assert err["code"] == "engine_loading"
    assert "预热" in err["message"]


def test_openai_429_is_rate_limit_error():
    resp = _rewrite(429, {"message": "队列已满", "code": "busy"})
    err = json.loads(resp.body)["error"]
    assert resp.status_code == 429
    assert err["type"] == "rate_limit_error"
    assert err["code"] == "busy"


# ---------------------------------------------------------------------------
# #10 导出保护默认开启 / 旧 schema 迁移 见 test_settings_api.py
#     这里补: 旧版无 schema_version 的配置也迁移
# ---------------------------------------------------------------------------

def test_schema_v0_without_version_migrates(tmp_path, monkeypatch):
    from adr.core import settings_store

    monkeypatch.setattr(settings_store, "adr_data_dir", lambda: tmp_path / "data")
    d = tmp_path / "data"
    d.mkdir(parents=True, exist_ok=True)
    (d / "settings.json").write_text(json.dumps({
        "security": {"protect_export": False},
    }), encoding="utf-8")
    assert settings_store.get_settings()["security"]["protect_export"] is True


# ---------------------------------------------------------------------------
# #7 对比度: 浅色主题次级文字不再使用低对比灰色
# ---------------------------------------------------------------------------

def test_light_theme_dim_contrast_tokens():
    from pathlib import Path
    static = Path(__file__).resolve().parent.parent / "adr" / "server" / "static"
    easy = (static / "easy.html").read_text(encoding="utf-8")
    assert "--dim: #9ca3af" not in easy and "--dim: #7A8AA0" not in easy
    assert "--dim: #6b7280" in easy and "--dim: #5A6B80" in easy
    # 模态焦点陷阱 + Esc 关闭已接入
    shell = (static / "app-shell.js").read_text(encoding="utf-8")
    assert "function _focusables()" in shell
    assert 'ev.key !== "Tab"' in shell and 'ev.key === "Escape"' in shell


# ---------------------------------------------------------------------------
# #2 壳导航凭据不再进查询串 (壳用 #adr_k= 片段, 页面兼容读取)
# ---------------------------------------------------------------------------

def test_console_pages_read_fragment_key():
    from pathlib import Path
    static = Path(__file__).resolve().parent.parent / "adr" / "server" / "static"
    for name in ("easy.html", "pro.html", "settings.html", "call.html"):
        txt = (static / name).read_text(encoding="utf-8")
        assert "adr_k=" in txt, name
        assert 'location.hash.indexOf("adr_k=")' in txt, name
    shell = (static / "app-shell.js").read_text(encoding="utf-8")
    assert "adr_k=" in shell


# ---------------------------------------------------------------------------
# #6 合批队列有界: 满队列时 submit 快速失败 (不阻塞请求线程)
# ---------------------------------------------------------------------------

def test_coalescer_queue_bounded_rejects_when_full(monkeypatch):
    from adr.core.exceptions import EngineStalledError
    from adr.models import gsv_coalescer

    monkeypatch.setenv("ADR_TTS_COALESCE_QUEUE_MAX", "1")
    c = gsv_coalescer._Coalescer(engine=object())
    assert c._queue.maxsize == 1
    # 手动占满队列 (不启 worker 线程)
    c._queue.put_nowait(object())
    fut = c.submit({"text": "x"})
    assert fut.done()
    with pytest.raises(EngineStalledError):
        fut.result(timeout=0.01)
    assert os.environ["ADR_TTS_COALESCE_QUEUE_MAX"] == "1"


# ---------------------------------------------------------------------------
# #9 OpenAPI 契约: 四套协议面关键路径存在
# ---------------------------------------------------------------------------

def test_openapi_contract_has_core_paths():
    from adr.server import create_app
    schema = create_app(engine=object()).openapi()
    paths = schema.get("paths", {})
    for p in ("/v1/audio/speech", "/v1/models", "/api/v2/tts"):
        assert p in paths, p
    speech = paths["/v1/audio/speech"]
    assert "post" in speech
    # 请求体 schema 存在 (防止未来删字段/改路由导致契约静默破坏)
    ref = speech["post"]["requestBody"]["content"]["application/json"]["schema"]["$ref"]
    assert ref.startswith("#/components/schemas/")
