"""M5 门禁: 插件框架 v0 — 声明式资源、能力白名单、无代码执行、打包/签名/导入/启停。"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from adr import _runtime_stack as stack
from adr.core import component_manager as cm
from adr.core import plugins as pm
from adr.server import components_api

REPO = Path(__file__).resolve().parent.parent
BUILDER = REPO / "scripts" / "build_plugin.py"
WORKER = REPO / "adr" / "core" / "component_worker.py"


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("ADR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(cm, "hardware_probe",
                        lambda: {"vendor": "none", "devices": [],
                                 "source": "none", "reason": "no gpu (test)"})
    yield


def _load_builder():
    spec = importlib.util.spec_from_file_location("_build_plugin_test", BUILDER)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _write_plugin_src(root: Path, cid: str = "demo-tags", version: str = "1.0.0", *,
                      provider: str | None = None,
                      tags: list[dict] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    data = tags if tags is not None else [
        {"id": "gentle", "zh": "温柔", "en": "Gentle", "tags": ["soft"]}]
    (root / "resources").mkdir(exist_ok=True)
    (root / "resources" / "tags.json").write_text(
        json.dumps(data, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "schema": 1, "id": cid, "version": version, "title": "测试插件",
        "description": "声明式样例", "capabilities": ["prompt_tags"],
        "resources": [{"type": "prompt_tags", "path": "resources/tags.json"}],
    }
    (root / "plugin.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    if provider:
        meta = {"schema": 1, "id": cid, "version": version, "kind": "plugin",
                "title": "测试插件", "provider": provider,
                "site_packages": "", "dll_dirs": []}
        (root / "component.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return root


def _build(tmp_path: Path, src: Path, name: str = "p.adrcomp", **kwargs):
    builder = _load_builder()
    out = tmp_path / name
    return out, builder.build_plugin(src, out, **kwargs)


def _make_raw_plugin_zip(out: Path, *, plugin_id: str = "demo-tags",
                         comp_id: str | None = None, extra: dict[str, str] | None = None,
                         provider: str = "verified") -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": 1, "id": plugin_id, "version": "1.0.0", "title": "测试插件",
        "capabilities": ["prompt_tags"],
        "resources": [{"type": "prompt_tags", "path": "resources/tags.json"}],
    }
    meta = {"schema": 1, "id": comp_id or plugin_id, "version": "1.0.0",
            "kind": "plugin", "title": "测试插件", "provider": provider,
            "site_packages": "", "dll_dirs": []}
    files = {
        "component.json": json.dumps(meta, ensure_ascii=False),
        "plugin.json": json.dumps(manifest, ensure_ascii=False),
        "resources/tags.json": json.dumps(
            [{"id": "gentle", "zh": "温柔", "en": "Gentle", "tags": ["soft"]}],
            ensure_ascii=False),
    }
    files.update(extra or {})
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, body in files.items():
            zf.writestr(name, body)
    return out


# ===== 内置官方样例 =====

def test_builtin_sample_listed_and_readable():
    views = pm.list_plugins()
    sample = next(p for p in views if p["id"] == "sample-prompt-tags")
    assert sample["origin"] == "builtin" and sample["read_only"] is True
    assert sample["enabled"] is True and sample["corrupted"] is False
    assert sample["capabilities"] == ["prompt_tags"]
    tags = sample["resources"][0]["data"]
    assert len(tags) >= 4
    assert all("zh" in t and "en" in t and t["tags"] for t in tags)
    assert any(p["id"] == "sample-prompt-tags" for p in pm.enabled_plugins())
    # 内置样例不可停用 (默认启用)
    with pytest.raises(stack.ComponentError, match="内置样例"):
        pm.disable_plugin("sample-prompt-tags")
    with pytest.raises(stack.ComponentError, match="内置样例"):
        pm.disable_plugin("sample-prompt-tags", "1.0.0")


# ===== 清单/资源校验 =====

def test_manifest_rejects_unknown_capability_and_unsafe_path():
    manifest = {
        "schema": 1, "id": "x", "version": "1.0.0", "title": "t",
        "capabilities": ["arbitrary_code"],
        "resources": [{"type": "arbitrary_code", "path": "../evil.json"}],
    }
    problems = pm.validate_manifest(manifest)
    assert any("未授权能力" in p for p in problems)
    assert any("path" in p for p in problems)
    assert pm.validate_manifest({
        "schema": 1, "id": "Bad_ID", "version": "1.0.0", "title": "",
        "capabilities": ["prompt_tags", "prompt_tags"],
        "resources": [{"type": "prompt_tags", "path": "resources/tags.json"}],
    })
    assert pm.validate_resource_data("prompt_tags", []) == ["prompt_tags 资源应为非空列表"]
    assert pm.validate_resource_data("prompt_tags", [{"id": "a", "zh": "中", "en": "en",
                                                      "tags": [""]}])
    assert pm.validate_resource_data("evil", []) == ["未知能力类型: evil"]


def test_executable_payload_rejected(tmp_path):
    bad = _make_raw_plugin_zip(tmp_path / "bad.adrcomp",
                               extra={"site-packages/evil.py": "print(1)\n"})
    with pytest.raises(stack.ComponentError, match="声明式 JSON 资源"):
        pm.inspect_plugin_package(bad)
    with pytest.raises(stack.ComponentError, match="声明式 JSON 资源"):
        cm.install_package(bad, allow_unknown=True)
    assert stack.list_components() == []
    # 伪装成资源目录的脚本同样拒绝
    bad2 = _make_raw_plugin_zip(tmp_path / "bad2.adrcomp",
                                extra={"resources/run.bat": "@echo hi\n"})
    with pytest.raises(stack.ComponentError, match="声明式 JSON 资源"):
        pm.inspect_plugin_package(bad2)


def test_plugin_manifest_mismatch_rejected(tmp_path):
    bad = _make_raw_plugin_zip(tmp_path / "mismatch.adrcomp", comp_id="other-id")
    with pytest.raises(stack.ComponentError, match="不一致"):
        pm.inspect_plugin_package(bad)
    bad2 = _make_raw_plugin_zip(
        tmp_path / "badres.adrcomp",
        extra={"resources/tags.json": json.dumps([{"id": "bad id", "zh": "中"}])})
    with pytest.raises(stack.ComponentError, match="prompt_tags"):
        pm.inspect_plugin_package(bad2)


# ===== 打包 / 安装 / 启停 / 卸载 =====

def test_build_is_reproducible_and_install_roundtrip(tmp_path):
    src = _write_plugin_src(tmp_path / "src" / "demo", provider="verified")
    out, res = _build(tmp_path, src)
    _, res2 = _build(tmp_path, src, name="p2.adrcomp")
    assert res["sha256"] == res2["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert (tmp_path / "p2.adrcomp").read_bytes() == out.read_bytes()
    assert res["signature"] is False
    assert json.loads(Path(res["meta_path"]).read_text(encoding="utf-8"))["sha256"] == res["sha256"]

    rec = cm.install_package(out, activate=True)
    assert rec["kind"] == "plugin" and rec["enabled"] is True
    assert rec["active"] is False and rec["restart_required"] is False
    assert rec["provider"] == "verified" and rec["signature_verified"] is False
    # 插件不进加速栈
    assert stack.get_active() is None
    assert stack.resolve_active()["enabled"] is False

    views = [p for p in pm.list_plugins() if p["id"] == "demo-tags"]
    assert len(views) == 1 and views[0]["origin"] == "installed"
    assert views[0]["enabled"] is True and not views[0]["corrupted"]
    assert views[0]["resources"][0]["data"][0]["zh"] == "温柔"

    pm.disable_plugin("demo-tags", "1.0.0")
    assert next(p for p in pm.list_plugins() if p["id"] == "demo-tags")["enabled"] is False
    assert not any(p["id"] == "demo-tags" for p in pm.enabled_plugins())
    pm.enable_plugin("demo-tags", "1.0.0")
    assert next(p for p in pm.list_plugins() if p["id"] == "demo-tags")["enabled"] is True

    result = cm.uninstall("demo-tags", "1.0.0")
    assert result["removed"] is True and result["restart_required"] is False
    assert not [p for p in pm.list_plugins() if p["id"] == "demo-tags"]
    # 内置样例不受本地插件卸载影响
    assert any(p["id"] == "sample-prompt-tags" for p in pm.list_plugins())


def test_unknown_plugin_requires_confirmation(tmp_path):
    src = _write_plugin_src(tmp_path / "src" / "unknown")
    out, _ = _build(tmp_path, src)
    with pytest.raises(stack.ComponentError, match="未知"):
        cm.install_package(out)
    rec = cm.install_package(out, allow_unknown=True)
    assert rec["provider"] == "unknown" and rec["enabled"] is False
    assert next(p for p in pm.list_plugins()
                if p["id"] == "demo-tags")["enabled"] is False


def test_corrupted_plugin_manifest_flagged_and_not_enabled(tmp_path):
    src = _write_plugin_src(tmp_path / "src" / "broke", provider="verified")
    out, _ = _build(tmp_path, src)
    cm.install_package(out, activate=True)
    plugin_dir = stack.component_dir("demo-tags", "1.0.0")
    (plugin_dir / "plugin.json").unlink()
    view = next(p for p in pm.list_plugins() if p["id"] == "demo-tags")
    assert view["corrupted"] is True and view["enabled"] is False
    assert view["problems"]
    assert not any(p["id"] == "demo-tags" for p in pm.enabled_plugins())
    with pytest.raises(stack.ComponentError, match="无法启用"):
        pm.enable_plugin("demo-tags", "1.0.0")
    # 损坏插件可直接卸载清理
    result = cm.uninstall("demo-tags", "1.0.0")
    assert result["removed"] is True


def test_plugin_cannot_activate_accelerator_stack(tmp_path):
    src = _write_plugin_src(tmp_path / "src" / "stack", provider="verified")
    out, _ = _build(tmp_path, src)
    cm.install_package(out)
    with pytest.raises(stack.ComponentError, match="插件不是加速栈"):
        cm.activate_with_rollback("demo-tags", "1.0.0")
    with pytest.raises(stack.ComponentError, match="插件不是加速栈"):
        stack.activate_component("demo-tags", "1.0.0")
    assert stack.get_active() is None
    assert stack.resolve_active()["enabled"] is False


def test_signed_official_plugin_required_and_verified(tmp_path, monkeypatch):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    key = Ed25519PrivateKey.generate()
    pem = key.private_bytes(serialization.Encoding.PEM,
                            serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption())
    key_file = tmp_path / "key.pem"
    key_file.write_bytes(pem)
    pub_hex = key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    src = _write_plugin_src(tmp_path / "src" / "official", cid="official-tags",
                            provider="official")
    out, res = _build(tmp_path, src, sign_key=key_file)
    assert res["signature"] is True
    with pytest.raises(stack.ComponentError, match="验签"):
        cm.install_package(out)
    monkeypatch.setattr(cm, "OFFICIAL_PUBLIC_KEY_HEX", pub_hex)
    rec = cm.install_package(out)
    assert rec["provider"] == "official" and rec["signature_verified"] is True
    assert rec["active"] is False
    # 未签名官方包即使公钥就位也拒绝
    unsigned_src = _write_plugin_src(tmp_path / "src" / "official2",
                                     cid="official-tags2", provider="official")
    unsigned_out, _ = _build(tmp_path, unsigned_src, name="u.adrcomp")
    with pytest.raises(stack.ComponentError, match="验签"):
        cm.install_package(unsigned_out)


def test_worker_installs_plugin_without_importing_adr(tmp_path):
    src = _write_plugin_src(tmp_path / "src" / "worker", provider="verified")
    out, _ = _build(tmp_path, src)
    data = tmp_path / "worker-data"
    proc = subprocess.run(
        [sys.executable, "-u", str(WORKER), "--package", str(out),
         "--data-dir", str(data), "--activate"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=120, cwd=str(REPO), check=False)
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-1500:]
    line = next(ln for ln in proc.stdout.splitlines()
                if ln.startswith("[component-result] "))
    rec = json.loads(line.split(" ", 1)[1])
    assert rec["kind"] == "plugin" and rec["enabled"] is True
    assert rec["restart_required"] is False
    assert any(p["id"] == "demo-tags" and p["enabled"]
               for p in pm.enabled_plugins(base=data))


# ===== API 与页面 =====

@pytest.fixture
def client():
    from adr.server import create_app
    return TestClient(create_app(engine=object()))


def test_api_plugins_endpoints(client, tmp_path):
    r = client.get("/api/adr/v1/plugins")
    assert r.status_code == 200
    body = r.json()
    sample = next(p for p in body["plugins"] if p["id"] == "sample-prompt-tags")
    assert sample["resources"][0]["data"]

    src = _write_plugin_src(tmp_path / "src" / "api", provider="verified")
    out, _ = _build(tmp_path, src)
    cm.install_package(out)
    r = client.post("/api/adr/v1/plugins/demo-tags/enable", json={})
    assert r.status_code == 200 and r.json()["enabled"] is True
    view = next(p for p in r.json()["plugins"] if p["id"] == "demo-tags")
    assert view["enabled"] is True
    r = client.post("/api/adr/v1/plugins/demo-tags/disable",
                    json={"version": "1.0.0"})
    assert r.status_code == 200 and r.json()["enabled"] is False
    r = client.post("/api/adr/v1/plugins/demo-tags/enable",
                    json={"version": "1.0.0"})
    assert r.status_code == 200
    # 内置样例不可停用 / 未知插件 404
    assert client.post("/api/adr/v1/plugins/sample-prompt-tags/disable").status_code == 400
    assert client.post("/api/adr/v1/plugins/sample-prompt-tags/enable").status_code == 400
    assert client.post("/api/adr/v1/plugins/nope/enable", json={}).status_code == 404
    # 插件不能走加速栈激活接口
    r = client.post("/api/adr/v1/components/demo-tags/activate",
                    json={"version": "1.0.0"})
    assert r.status_code == 400 and "插件" in r.json()["message"]
    # 卸载后插件列表同步移除
    r = client.delete("/api/adr/v1/components/demo-tags/1.0.0")
    assert r.status_code == 200 and r.json()["restart_required"] is False
    assert not [p for p in client.get("/api/adr/v1/plugins").json()["plugins"]
                if p["id"] == "demo-tags"]


def test_api_import_rejects_plugin_with_code_before_worker(client, tmp_path):
    bad = _make_raw_plugin_zip(tmp_path / "bad.adrcomp",
                               extra={"site-packages/evil.py": "x=1\n"})
    r = client.post("/api/adr/v1/components/import",
                    files={"file": ("bad.adrcomp", bad.read_bytes(),
                                    "application/octet-stream")},
                    data={"activate": "true", "allow_unknown": "true"})
    assert r.status_code == 400
    assert "声明式" in r.json()["message"]
    assert components_api._job["state"] == "idle"
    assert stack.list_components() == []


def test_components_page_has_plugins_section():
    html = (REPO / "adr" / "server" / "static" / "components.html").read_text(encoding="utf-8")
    assert 'id="pluginList"' in html
    assert 'data-action="plugin_toggle"' in html
    assert "/api/adr/v1/plugins" in html
    assert 'it.kind!=="plugin"' in html
    i18n = (REPO / "adr" / "server" / "static" / "i18n-components.js").read_text(encoding="utf-8")
    for key in ("components.plugins_hint", "components.plugin_enable",
                "components.plugin_disable", "components.origin_builtin",
                "components.capability_prompt_tags", "components.plugin_corrupted"):
        assert key in i18n


def test_plugin_routes_registered():
    from adr.server import create_app
    paths = {getattr(r, "path", "") for r in create_app(engine=object()).routes}
    assert "/api/adr/v1/plugins" in paths
    assert "/api/adr/v1/plugins/{plugin_id}/enable" in paths
    assert "/api/adr/v1/plugins/{plugin_id}/disable" in paths
