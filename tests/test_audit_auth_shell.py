"""批次66 审计回归: auth_shell 组 (P2 / P23 / P24 壳与 call 页 key 透传)。"""
import re
from pathlib import Path

import pytest

from adr.core import settings
from adr.server import __main__ as server_main

REPO = Path(__file__).resolve().parents[1]
CALL_HTML = REPO / "adr" / "server" / "static" / "call.html"
LIB_RS = REPO / "desktop" / "src-tauri" / "src" / "lib.rs"
# M2 壳层模块化: 预热轮询 / 导航 key 透传已拆出 lib.rs
LIFECYCLE_RS = REPO / "desktop" / "src-tauri" / "src" / "lifecycle.rs"
SIDECAR_RS = REPO / "desktop" / "src-tauri" / "src" / "sidecar.rs"
COMMANDS_RS = REPO / "desktop" / "src-tauri" / "src" / "commands.rs"
LAUNCHER = REPO / "desktop" / "src" / "launcher.html"


# ===== P2: has_api_key 与 api_keys 同口径, 全空 key 时 0.0.0.0 警告必须打 =====
@pytest.mark.parametrize("raw", [" , ", ",", " ,, , ", "   "])
def test_has_api_key_agrees_with_api_keys_blank(monkeypatch, raw):
    monkeypatch.setenv("ADR_TTS_API_KEY", raw)
    assert settings.api_keys() == []
    assert settings.has_api_key() is False


def test_refuses_unauthenticated_expose(monkeypatch, capsys):
    """批次87 (SEC-04): 对外监听 + 无 key → 默认拒绝启动。"""
    monkeypatch.delenv("ADR_ALLOW_UNAUTHENTICATED", raising=False)
    monkeypatch.setenv("ADR_TTS_API_KEY", " , ")
    with pytest.raises(SystemExit) as ei:
        server_main._warn_unauthenticated_listen("0.0.0.0")
    assert ei.value.code == 2
    assert "拒绝启动" in capsys.readouterr().err


def test_warn_fires_when_explicit_opt_out(monkeypatch, capsys):
    """显式 ADR_ALLOW_UNAUTHENTICATED=1 (容器场景) → 保留告警。"""
    monkeypatch.setenv("ADR_ALLOW_UNAUTHENTICATED", "1")
    monkeypatch.setenv("ADR_TTS_API_KEY", " , ")
    server_main._warn_unauthenticated_listen("0.0.0.0")
    assert "安全警告" in capsys.readouterr().err


def test_warn_fires_from_shell(monkeypatch, capsys):
    """桌面壳的局域网开关是显式用户操作 → 保留告警。"""
    monkeypatch.delenv("ADR_ALLOW_UNAUTHENTICATED", raising=False)
    monkeypatch.setenv("ADR_TTS_API_KEY", "")
    server_main._warn_unauthenticated_listen("0.0.0.0", from_shell=True)
    assert "安全警告" in capsys.readouterr().err


def test_warn_silent_with_real_key(monkeypatch, capsys):
    monkeypatch.setenv("ADR_TTS_API_KEY", " , k1")
    assert settings.has_api_key() is True
    server_main._warn_unauthenticated_listen("0.0.0.0")
    assert "安全警告" not in capsys.readouterr().err


# ===== P23: 壳预热轮询走免鉴权的 /health =====
def test_shell_prewarm_polls_health():
    src = LIFECYCLE_RS.read_text(encoding="utf-8")
    fn = src[src.index("fn fetch_engine_stage_info"):]
    fn = fn[: fn.index("\n}\n")]
    assert '"{base}/api/adr/v1/health"' in fn


# ===== P24: call.html 透传 api_key =====
def test_call_html_reads_and_forwards_key():
    src = CALL_HTML.read_text(encoding="utf-8")
    assert 'new URLSearchParams(location.search).get("api_key")' in src
    # 所有 API fetch 都经 api()/hdr() 包装 (无裸路径 / 裸变量)
    assert not re.findall(r'fetch\("/api/', src)
    assert "fetch(url" not in src
    # 批次127: 凭据改走 X-API-Key 头 (api() 仅保留路径语义)
    assert 'fetch(api("/api/adr/v1/profiles"), { headers: hdr() })' in src
    assert "fetch(api(url)" in src


def test_call_page_api_calls_pass_with_query_key(monkeypatch, tmp_path):
    """批次127: ``?api_key=`` 默认关闭 (查询串会泄漏进历史/Referer/反代日志);
    仅在 ADR_ALLOW_QUERY_API_KEY=1 时作为兜底放行 — 控制台页面已改为
    首屏读一次 URL 上的 key 后转存 sessionStorage, 后续请求走 X-API-Key 头。
    """
    from fastapi.testclient import TestClient

    from adr.server.app import create_app

    monkeypatch.setenv("ADR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ADR_TTS_CACHE", "0")
    monkeypatch.setenv("ADR_TTS_API_KEY", "k1, k2")
    monkeypatch.delenv("ADR_ALLOW_QUERY_API_KEY", raising=False)

    class _Engine:
        sr = 32000

    c = TestClient(create_app(engine=_Engine()))
    assert c.get("/api/adr/v1/profiles").status_code == 401
    # 默认拒绝查询参数通道
    assert c.get("/api/adr/v1/profiles?api_key=k1").status_code == 401
    # 头部通道始终可用 (控制台页面改造后的口径)
    assert c.get("/api/adr/v1/profiles",
                 headers={"X-API-Key": "k1"}).status_code == 200
    # 显式开启后查询参数兜底恢复 (兼容无法设自定义头的调用方)
    monkeypatch.setenv("ADR_ALLOW_QUERY_API_KEY", "1")
    assert c.get("/api/adr/v1/profiles?api_key=k1").status_code == 200


# ===== P24: 静态脚本 (<script src>) 启用 key 后仍免鉴权, 否则页面配色/语言瘫痪 =====
def test_static_scripts_exempt_with_key_set(monkeypatch, tmp_path):
    """theme.js / i18n.js 经 <script src> 加载, 浏览器不带 key; 必须免鉴权。"""
    from fastapi.testclient import TestClient

    from adr.server.app import create_app

    monkeypatch.setenv("ADR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ADR_TTS_CACHE", "0")
    monkeypatch.setenv("ADR_TTS_API_KEY", "k1")

    class _Engine:
        sr = 32000

    c = TestClient(create_app(engine=_Engine()))
    # 设了 key 时业务接口仍需凭据
    assert c.get("/api/adr/v1/profiles").status_code == 401
    # 纯静态脚本放行 (不是 401)
    assert c.get("/theme.js").status_code == 200
    assert c.get("/i18n.js").status_code == 200
    # 统一外壳层 (link/script 子请求, 同样不带 key)
    assert c.get("/app-shell.css").status_code == 200
    assert c.get("/app-shell.js").status_code == 200


def test_theme_js_is_exempt_unit():
    from adr.server.auth import _is_exempt

    assert _is_exempt("/theme.js") is True
    assert _is_exempt("/app-shell.css") is True
    assert _is_exempt("/app-shell.js") is True
    assert _is_exempt("/api/adr/v1/profiles") is False


# ===== P24: 壳导航控制台页带 api_key; launcher 拉档案带 key =====
def test_shell_navigation_appends_key():
    sidecar = SIDECAR_RS.read_text(encoding="utf-8")
    assert "fn console_key_query()" in sidecar and "fn key_query(raw: &str)" in sidecar
    # 安全复审 #2: key 走 URL 片段 (#adr_k=), 不再拼进查询串 (?api_key= 会进日志/Referer)
    assert "#adr_k={enc}" in sidecar
    assert "&api_key={enc}" not in sidecar
    cmds = COMMANDS_RS.read_text(encoding="utf-8")
    fn = cmds[cmds.index("async fn enter_console"):]
    fn = fn[: fn.index("\n}\n")]
    assert "console_key_query()" in fn


def test_launcher_profiles_fetch_forwards_key():
    src = LAUNCHER.read_text(encoding="utf-8")
    # P6: 拉档案走 X-API-Key 头, 不再把 key 拼进 URL (历史/Referer/access log)
    assert 'headers: { "X-API-Key": key }' in src
    assert "/api/adr/v1/profiles\" + (key ? \"?api_key=" not in src
    assert 'fillProfiles(lan?.url || "", cfg.api_key)' in src


# ===== 2026-11-14 深审 A6/A9: 豁免边界反向用例 (只测正向会漏掉豁免过宽) =====
@pytest.mark.parametrize("path,expected", [
    # 精确豁免: 带尾斜杠 / 大小写变化 / 加后缀 都不能搭便车
    ("/theme.js", True), ("/theme.js/", False), ("/THEME.JS", False),
    ("/app-shell.css", True), ("/app-shell.js", True),
    ("/app-shell.css/", False), ("/app-shell.js/", False),
    ("/app-shell.css.map", False), ("/APP-SHELL.JS", False),
    ("/app-shell.js/../api/adr/v1/profiles", False),
    # 控制台页精确豁免, 子路径不算 (/server 已随 legacy WebUI 删除, 不再豁免)
    ("/settings", True), ("/settings/", False), ("/pro", True), ("/pro/x", False),
    ("/server", False),
    # i18n 语言包: 只认 console.py 真正提供的四页
    ("/i18n.js", True), ("/i18n-easy.js", True), ("/i18n-call.js", True),
    ("/i18n-.js", False), ("/i18n-foo.js", False), ("/i18n.js.map", False),
    ("/i18n-../x.js", False),
    # 业务接口一律不放行
    ("/api/adr/v1/profiles", False), ("/api/adr/v1/docs", False),
    ("/api/adr/v1/health", True), ("/api/adr/v1/readyz", True),
])
def test_is_exempt_boundaries(path, expected):
    from adr.server.auth import _is_exempt

    assert _is_exempt(path) is expected


def test_exempt_never_leaks_business_api_with_key_set(monkeypatch, tmp_path):
    """反向断言: 开了 key 后, 任何"像静态资源"的变体都拿不到业务数据。"""
    from fastapi.testclient import TestClient

    from adr.server.app import create_app

    monkeypatch.setenv("ADR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ADR_TTS_CACHE", "0")
    monkeypatch.setenv("ADR_TTS_API_KEY", "k1")
    monkeypatch.delenv("ADR_ALLOW_QUERY_API_KEY", raising=False)

    class _Engine:
        sr = 32000

    c = TestClient(create_app(engine=_Engine()))
    assert c.get("/app-shell.css/").status_code == 401
    assert c.get("/app-shell.css.map").status_code == 401
    assert c.get("/i18n-foo.js").status_code == 401
    assert c.get("/server/").status_code == 401
    assert c.get("/api/adr/v1/docs").status_code == 401
    assert c.get("/api/adr/v1/docs/quickstart").status_code == 401
    # 正路: 带头部照常
    assert c.get("/api/adr/v1/docs",
                 headers={"X-API-Key": "k1"}).status_code == 200
