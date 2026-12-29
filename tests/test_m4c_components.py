"""M4-c 门禁: 软件内积木管理 — catalog 状态、GPU 推荐、签名分级、下载安装/续传/回退、API 与页面接线。"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from adr.core import component_manager as cm
from adr.server import components_api

REPO = Path(__file__).resolve().parent.parent
WORKER = REPO / "adr" / "core" / "component_worker.py"
SHELL_JS = REPO / "adr" / "server" / "static" / "app-shell.js"
INDEX_HTML = REPO / "adr" / "server" / "static" / "index.html"


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("ADR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(cm, "hardware_probe",
                        lambda: {"vendor": "none", "devices": [],
                                 "source": "none", "reason": "no gpu (test)"})
    yield
    with components_api._job_lock:
        components_api._job.update(state="idle", phase="", proc=None,
                                   component_id="", title="", version="",
                                   run_id=components_api._job["run_id"] + 1,
                                   cleanup_path="")


def _make_component(data_dir: Path, cid: str, version: str,
                    kind: str = "accelerator", *, with_torch: bool = True) -> Path:
    cdir = data_dir / "components" / cid / version
    sp = cdir / "site-packages"
    sp.mkdir(parents=True, exist_ok=True)
    if with_torch:
        (sp / "torch" / "lib").mkdir(parents=True, exist_ok=True)
        (sp / "torch" / "__init__.py").write_text("# fake torch\n", encoding="utf-8")
    (cdir / "component.json").write_text(json.dumps({
        "schema": 1, "id": cid, "version": version, "kind": kind,
        "title": cid, "provider": "official", "site_packages": "site-packages",
        "dll_dirs": [],
    }, ensure_ascii=False), encoding="utf-8")
    return cdir


def _make_pkg(out: Path, cid: str = "multilang", version: str = "1.0.0",
              provider: str = "verified", kind: str = "feature",
              extra_meta: dict | None = None,
              with_torch: bool = False) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"schema": 1, "id": cid, "version": version, "kind": kind,
            "title": cid, "provider": provider, "site_packages": "site-packages",
            "dll_dirs": ["site-packages/torch/lib"] if with_torch else []}
    meta.update(extra_meta or {})
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("component.json", json.dumps(meta, ensure_ascii=False))
        zf.writestr("site-packages/pkg_mod/__init__.py", "VALUE = 1\n")
        if with_torch:
            zf.writestr("site-packages/torch/__init__.py", "# fake torch\n")
    return out


# ===== 推荐与状态 =====

def test_recommend_by_min_arch_picks_strictest_match():
    items = cm._catalog().load_catalog()["items"]
    cu130 = next(it for it in items if it["id"] == "gpu-cu130")
    cu126 = next(it for it in items if it["id"] == "gpu-cu126")
    hw86 = {"vendor": "nvidia", "devices": [{"name": "RTX 3070", "cc": "8.6",
                                             "vram_gb": 8.0, "driver": "580"}]}
    assert cm.recommend_accelerator(hw86, items)["id"] == "gpu-cu130"
    hw61 = {"vendor": "nvidia", "devices": [{"name": "P106", "cc": "6.1",
                                             "vram_gb": 6.0, "driver": "580"}]}
    rec = cm.recommend_accelerator(hw61, items)
    assert rec["id"] == "gpu-cu126"
    assert cu126["gates"]["min_arch"] == "sm_60" and cu130["gates"]["min_arch"] == "sm_75"
    hw50 = {"vendor": "nvidia", "devices": [{"name": "GTX 750", "cc": "5.0",
                                             "vram_gb": 2.0, "driver": "580"}]}
    assert cm.recommend_accelerator(hw50, items)["id"] == ""
    assert cm.recommend_accelerator({"vendor": "none", "devices": []}, items)["id"] == ""


def test_hardware_probe_without_nvidia_smi(monkeypatch):
    import shutil as _shutil
    monkeypatch.setattr(_shutil, "which", lambda name: None)
    hw = cm.hardware_probe()
    assert hw["vendor"] == "none" and hw["devices"] == [] and hw["reason"]


def test_status_report_merges_catalog_and_local():
    data = Path(cm._stack().data_dir())
    _make_component(data, "gpu-cu130", "0.0.0-legacy")
    _make_component(data, "unknown-local", "2.0.0", kind="feature", with_torch=False)
    report = cm.status_report()
    by_id = {it["id"]: it for it in report["items"]}
    assert by_id["gpu-cu130"]["installed"] is True
    assert by_id["gpu-cu130"]["installed_versions"][0]["version"] == "0.0.0-legacy"
    assert by_id["gpu-cu130"]["installed_versions"][0]["size_bytes"] > 0
    assert by_id["gpu-cu130"]["download_ready"] is False  # planned: 尚未发布
    assert by_id["unknown-local"]["status"] == "local"
    assert report["recommendation"]["id"] == ""  # 测试桩: 无显卡
    assert "job" not in report and report["resolved"]["enabled"] is False


# ===== 本地包分级与签名 =====

def test_install_package_rejects_sha_mismatch(tmp_path):
    pkg = _make_pkg(tmp_path / "p.adrcomp")
    with pytest.raises(cm._stack().ComponentError, match="sha256"):
        cm.install_package(pkg, expected_sha256="0" * 64)


def test_install_package_official_requires_signature(tmp_path):
    pkg = _make_pkg(tmp_path / "p.adrcomp", provider="official")
    with pytest.raises(cm._stack().ComponentError, match="验签"):
        cm.install_package(pkg)


def test_install_package_official_signature_accepted(tmp_path, monkeypatch):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    key = Ed25519PrivateKey.generate()
    pub_hex = key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    monkeypatch.setattr(cm, "OFFICIAL_PUBLIC_KEY_HEX", pub_hex)
    pkg = _make_pkg(tmp_path / "p.adrcomp", provider="official")
    sha = hashlib.sha256(pkg.read_bytes()).hexdigest()
    with zipfile.ZipFile(pkg) as zf:
        meta = json.loads(zf.read("component.json"))
    signature = key.sign(cm.signing_payload(meta, sha)).hex()
    signed_meta = {**meta, "signature": signature}
    assert cm.verify_official_signature(
        signed_meta, sha, pub_hex) is True
    assert cm.verify_official_signature(signed_meta, "0" * 64, pub_hex) is False
    # 签名在旁车 .meta.json (覆盖包字节 sha256, 不进包体)
    (tmp_path / "p.adrcomp.meta.json").write_text(
        json.dumps({"signature": signature}), encoding="utf-8")
    rec = cm.install_package(pkg)
    assert rec["provider"] == "official" and rec["signature_verified"] is True
    assert rec["active"] is False
    assert cm._stack().list_components()[0]["id"] == "multilang"
    # 无旁车签名的同包被拒
    pkg2 = _make_pkg(tmp_path / "q.adrcomp", provider="official")
    with pytest.raises(cm._stack().ComponentError, match="验签"):
        cm.install_package(pkg2)


def test_install_package_unknown_requires_confirm(tmp_path):
    pkg = _make_pkg(tmp_path / "p.adrcomp", provider="unknown")
    with pytest.raises(cm._stack().ComponentError, match="未知"):
        cm.install_package(pkg)
    rec = cm.install_package(pkg, allow_unknown=True)
    assert rec["provider"] == "unknown" and rec["signature_verified"] is False


def test_install_package_activate_and_rollback(tmp_path):
    data = Path(cm._stack().data_dir())
    _make_component(data, "gpu-cu130", "0.0.0-legacy")
    pkg = _make_pkg(tmp_path / "p.adrcomp", cid="gpu-cu130", version="1.0.0",
                    provider="verified", kind="accelerator", with_torch=True)
    rec = cm.install_package(pkg, activate=True)
    assert rec["active"] is True and rec["restart_required"] is True
    resolved = cm._stack().resolve_active()
    assert resolved["enabled"] and resolved["version"] == "1.0.0"
    # 再激活坏包失败 → 回滚到上一个激活项, 不留空栈
    bad = _make_component(data, "gpu-cu130", "9.9.9", with_torch=False)
    with pytest.raises(cm._stack().ComponentError):
        cm.activate_with_rollback("gpu-cu130", "9.9.9")
    assert cm._stack().get_active()["version"] == "1.0.0"
    assert bad.exists()


def test_uninstall_active_falls_back_cpu():
    data = Path(cm._stack().data_dir())
    _make_component(data, "gpu-cu130", "1.0.0")
    cm._stack().activate_component("gpu-cu130", "1.0.0")
    result = cm.uninstall("gpu-cu130", "1.0.0")
    assert result["removed"] and result["restart_required"]
    assert cm._stack().resolve_active()["enabled"] is False
    with pytest.raises(cm._stack().ComponentError):
        cm.uninstall("gpu-cu130", "1.0.0")


# ===== catalog 下载 (多源重试 / 续传残留 / 清理) =====

class _FakeDL:
    class DownloadCancelled(Exception):
        pass

    def __init__(self, src: Path, fail_first: bool = False, bad_sha: bool = False):
        self.src, self.fail_first, self.bad_sha = src, fail_first, bad_sha

    def download(self, url, dest, sha256="", **kw):
        if url.endswith("/bad") and self.fail_first:
            raise RuntimeError("boom")
        if self.bad_sha:
            dest = Path(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"corrupted")
            raise RuntimeError("sha256 mismatch")
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.src.read_bytes())


class _FakeCatalog:
    def __init__(self, item: dict):
        self.item = item

    def get_item(self, item_id):
        return self.item if item_id == self.item["id"] else None


def _patch_fake_modules(monkeypatch, item: dict, fake: _FakeDL):
    monkeypatch.setitem(cm._MODULE_CACHE, "downloader", fake)
    monkeypatch.setitem(cm._MODULE_CACHE, "catalog", _FakeCatalog(item))


def test_install_download_multi_source_then_cleanup(tmp_path, monkeypatch):
    pkg = _make_pkg(tmp_path / "src.adrcomp", provider="verified")
    sha = hashlib.sha256(pkg.read_bytes()).hexdigest()
    item = {"id": "multilang", "kind": "feature", "version": "1.0.0",
            "provider": "verified", "status": "available",
            "download": {"type": "component", "sha256": sha,
                         "urls": ["https://mirror.example/bad",
                                  "https://official.example/good"]}}
    _patch_fake_modules(monkeypatch, item, _FakeDL(pkg, fail_first=True))
    rec = cm.install_download("multilang", activate=True)
    assert rec["id"] == "multilang" and rec["source"] == "catalog"
    assert rec["active"] is True
    dest = Path(cm._stack().data_dir()) / "downloads" / "components" / "multilang-1.0.0.adrcomp"
    assert not dest.exists()  # 成功后清理包体
    assert cm._stack().get_active()["id"] == "multilang"


def test_install_download_sha_mismatch_cleans_package(tmp_path, monkeypatch):
    pkg = _make_pkg(tmp_path / "src.adrcomp", provider="verified")
    item = {"id": "multilang", "kind": "feature", "version": "1.0.0",
            "provider": "verified", "status": "available",
            "download": {"type": "component", "sha256": "1" * 64,
                         "urls": ["https://official.example/good"]}}
    _patch_fake_modules(monkeypatch, item, _FakeDL(pkg, bad_sha=True))
    with pytest.raises(cm._stack().ComponentError, match="sha256"):
        cm.install_download("multilang")
    dest = Path(cm._stack().data_dir()) / "downloads" / "components" / "multilang-1.0.0.adrcomp"
    assert not dest.exists()  # 坏包不残留
    assert not cm._stack().list_components()


def test_install_download_rejects_not_available(monkeypatch):
    item = {"id": "gpu-amd", "kind": "accelerator", "version": "0.0.0",
            "provider": "official", "status": "reserved",
            "download": {"type": "component", "sha256": "", "urls": []}}
    _patch_fake_modules(monkeypatch, item, _FakeDL(Path("x")))
    with pytest.raises(cm._stack().ComponentError, match="尚未发布"):
        cm.install_download("gpu-amd")


# ===== 独立 worker 端到端 (子进程, 不 import torch) =====

def test_worker_installs_local_package(tmp_path):
    pkg = _make_pkg(tmp_path / "p.adrcomp", provider="verified")
    data = tmp_path / "data"
    proc = subprocess.run(
        [sys.executable, "-u", str(WORKER), "--package", str(pkg),
         "--data-dir", str(data), "--activate"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=120, cwd=str(REPO), check=False)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out[-1500:]
    result_line = next(ln for ln in proc.stdout.splitlines()
                       if ln.startswith("[component-result] "))
    rec = json.loads(result_line.split(" ", 1)[1])
    assert rec["id"] == "multilang" and rec["active"] is True
    assert (data / "components" / "multilang" / "1.0.0" / "component.json").is_file()
    assert (data / "components" / "active.json").is_file()


def test_worker_fails_readable_on_unsigned_official(tmp_path):
    pkg = _make_pkg(tmp_path / "p.adrcomp", provider="official")
    proc = subprocess.run(
        [sys.executable, "-u", str(WORKER), "--package", str(pkg),
         "--data-dir", str(tmp_path / "data")],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=120, cwd=str(REPO), check=False)
    assert proc.returncode == 1
    assert "验签" in (proc.stdout + proc.stderr)


# ===== API =====

@pytest.fixture
def client():
    from adr.server import create_app
    return TestClient(create_app(engine=object()))


def test_api_components_status(client):
    r = client.get("/api/adr/v1/components")
    assert r.status_code == 200
    body = r.json()
    ids = {it["id"] for it in body["items"]}
    assert {"gpu-cu130", "gpu-cu126", "gpu-amd"} <= ids
    assert body["job"]["state"] == "idle"
    assert isinstance(body["degraded_modules"], list)
    assert body["hardware"]["vendor"] == "none"  # 测试桩
    assert body["recommendation"]["id"] == ""


def test_api_install_not_available_fails_fast(client):
    r = client.post("/api/adr/v1/components/gpu-cu130/install", json={})
    assert r.status_code == 400
    assert "尚未发布" in r.json()["message"]


def test_api_install_conflict_when_busy(client, monkeypatch):
    kills: list = []
    monkeypatch.setattr(components_api, "_console", lambda: type(
        "_C", (), {"_kill_tree": staticmethod(lambda p: kills.append(p))})())
    with components_api._job_lock:
        components_api._job.update(state="downloading", component_id="other",
                                   proc=object())
    r = client.post("/api/adr/v1/components/gpu-cu130/install", json={})
    assert r.status_code == 409
    r = client.post("/api/adr/v1/components/job/cancel")
    assert r.status_code == 200  # proc 非 Popen 也不炸


def test_api_activate_uninstall_roundtrip(client):
    data = Path(cm._stack().data_dir())
    _make_component(data, "gpu-cu130", "1.0.0")
    r = client.post("/api/adr/v1/components/gpu-cu130/activate", json={})
    assert r.status_code == 200
    body = r.json()
    assert body["resolved"]["enabled"] and body["restart_required"] is True
    # 未指定版本时自动选已装版本
    r2 = client.post("/api/adr/v1/components/gpu-cu130/deactivate")
    assert r2.status_code == 200 and r2.json()["state"] == "cpu"
    r3 = client.post("/api/adr/v1/components/gpu-cu130/activate", json={})
    assert r3.status_code == 200
    r4 = client.delete("/api/adr/v1/components/gpu-cu130/1.0.0")
    assert r4.status_code == 200
    assert r4.json()["removed"] is True
    assert r4.json()["restart_required"] is True
    assert client.post("/api/adr/v1/components/gpu-cu130/activate",
                       json={"version": "1.0.0"}).status_code == 404
    assert client.post("/api/adr/v1/components/gpu-cu130/deactivate").status_code == 409
    assert client.delete("/api/adr/v1/components/nope/1.0.0").status_code == 404


def test_api_uninstall_conflicts_with_running_job(client):
    with components_api._job_lock:
        components_api._job.update(state="installing", component_id="gpu-cu130",
                                   proc=object())
    r = client.delete("/api/adr/v1/components/gpu-cu130/1.0.0")
    assert r.status_code == 409


def test_api_import_starts_worker_and_validates(client, monkeypatch):
    started: dict = {}

    def fake_start(args, **kw):
        started["args"] = args
        started.update(kw)
        return components_api._job_snapshot()

    monkeypatch.setattr(components_api, "_start_worker", fake_start)
    r = client.post("/api/adr/v1/components/import",
                    files={"file": ("x.zip", b"1", "application/zip")})
    assert r.status_code == 415
    pkg = _make_pkg(Path(cm._stack().data_dir()) / "in.adrcomp", provider="verified")
    r2 = client.post(
        "/api/adr/v1/components/import",
        files={"file": ("p.adrcomp", pkg.read_bytes(), "application/octet-stream")},
        data={"activate": "true", "allow_unknown": "false"})
    assert r2.status_code == 200
    uploaded = Path(started["args"][1])
    assert started["args"][0] == "--package"
    assert uploaded.suffix == ".adrcomp" and uploaded.is_file()
    assert uploaded.read_bytes() == pkg.read_bytes()
    assert started["component_id"] == "multilang"
    assert started["cleanup_path"] == str(uploaded)


def test_api_job_status_shape(client):
    body = client.get("/api/adr/v1/components/job").json()
    assert body["state"] == "idle" and body["component_id"] == ""


# ===== 页面接线 =====

def test_static_pages_registered():
    from adr.server import create_app
    paths = {getattr(r, "path", "") for r in create_app(engine=object()).routes}
    assert "/components" in paths
    assert "/api/adr/v1/components" in paths
    html = (REPO / "adr" / "server" / "static" / "components.html").read_text(encoding="utf-8")
    assert "components.job" in html and "components.import" in html
    i18n = (REPO / "adr" / "server" / "static" / "i18n-components.js").read_text(encoding="utf-8")
    for key in ("components.restart", "components.degraded", "components.confirm_uninstall",
                "components.allow_unknown", "components.stack_fallback"):
        assert key in i18n


def test_navigation_and_hub_link():
    assert 'href: "/components"' in SHELL_JS.read_text(encoding="utf-8")
    assert 'href="/components"' in INDEX_HTML.read_text(encoding="utf-8")
    assert "components_title" in (REPO / "adr" / "server" / "static" / "i18n-index.js").read_text(encoding="utf-8")


def test_stop_background_proc_recovers_worker(monkeypatch):
    stopped: list = []
    monkeypatch.setattr(components_api, "_console",
                        lambda: type("_C", (), {"_stop_proc": staticmethod(
                            lambda p: stopped.append(p))})())
    components_api.stop_background_proc()
    assert len(stopped) == 1
