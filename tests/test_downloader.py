"""内置多线程下载器 (adr.core.downloader) + 设置/进度解析 测试。"""
import hashlib
import re
import subprocess
import sys
import threading
import time
import urllib.error
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from adr.core import downloader as dl


def _make_server(payload: bytes, range_ok: bool = True):
    """本地 HTTP 服务器: 可选支持 Range; 记录请求头便于断言并行/续传。"""
    hits: list[str] = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # noqa: D401 - 静音
            pass

        def do_GET(self):
            rng = self.headers.get("Range")
            hits.append(rng or "")
            if range_ok and rng and rng.startswith("bytes="):
                spec = rng.split("=", 1)[1]
                a, _, b = spec.partition("-")
                start = int(a)
                end = int(b) if b else len(payload) - 1
                end = min(end, len(payload) - 1)
                chunk = payload[start:end + 1]
                self.send_response(206)
                self.send_header("Content-Range",
                                 f"bytes {start}-{end}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, hits


@pytest.fixture()
def payload():
    return bytes((i * 37) & 0xFF for i in range(3 * 1024 * 1024 + 12345))


def test_multithread_download_with_range_and_progress(tmp_path, payload, monkeypatch):
    monkeypatch.setattr(dl, "BLOCK_BYTES", 1 << 20)   # 3MB → 4 块, 验证多块并行
    srv, hits = _make_server(payload)
    try:
        url = f"http://127.0.0.1:{srv.server_port}/model.bin"
        dest = tmp_path / "m.bin"
        events = []
        dl.download(url, dest, sha256=hashlib.sha256(payload).hexdigest(),
                    threads=4, progress=events.append, timeout=10)
        assert dest.read_bytes() == payload
        # 探测 (bytes=0-0) + 多块 Range 请求
        assert len(hits) >= 3
        assert any(h == "bytes=0-0" for h in hits)
        assert any(ev.get("total") == len(payload) for ev in events)
        assert events[-1]["percent"] == 100.0
        # 分块目录/临时文件清理干净
        assert not (tmp_path / "m.bin.parts").exists()
        assert not (tmp_path / "m.bin.part").exists()
    finally:
        srv.shutdown()


def test_resume_reuses_legacy_part_prefix(tmp_path, payload):
    srv, hits = _make_server(payload)
    try:
        url = f"http://127.0.0.1:{srv.server_port}/m.bin"
        dest = tmp_path / "m.bin"
        prefix = len(payload) // 2
        (tmp_path / "m.bin.part").write_bytes(payload[:prefix])
        dl.download(url, dest, sha256=hashlib.sha256(payload).hexdigest(),
                    threads=3, timeout=10)
        assert dest.read_bytes() == payload
        # 前缀不再重下: 没有任何 Range 起点 < prefix 的块请求
        starts = []
        for h in hits:
            m = re.match(r"bytes=(\d+)-", h)
            if m and int(m.group(1)) > 0:
                starts.append(int(m.group(1)))
        assert starts and min(starts) >= prefix
        assert not (tmp_path / "m.bin.part").exists()
    finally:
        srv.shutdown()


def test_partial_blocks_survive_cancel_and_resume(tmp_path, payload):
    """模拟中断: 预先放好一块完整块 + 删除半截 tmp, 再下载应复用该块。"""
    srv, hits = _make_server(payload)
    try:
        url = f"http://127.0.0.1:{srv.server_port}/m.bin"
        dest = tmp_path / "m.bin"
        pdir = tmp_path / "m.bin.parts"
        pdir.mkdir()
        block = dl.BLOCK_BYTES
        end = min(block, len(payload)) - 1
        (pdir / f"b0_{end}.bin").write_bytes(payload[:end + 1])
        dl.download(url, dest, sha256=hashlib.sha256(payload).hexdigest(),
                    threads=2, timeout=10)
        assert dest.read_bytes() == payload
        assert "bytes=0-" + str(end) not in hits   # 已完成块不重下
        assert not pdir.exists()
    finally:
        srv.shutdown()


def test_sha_mismatch_cleans_residue_and_raises(tmp_path, payload):
    srv, _ = _make_server(payload)
    try:
        url = f"http://127.0.0.1:{srv.server_port}/m.bin"
        dest = tmp_path / "m.bin"
        with pytest.raises(RuntimeError, match="sha256 mismatch"):
            dl.download(url, dest, sha256="0" * 64, threads=2, timeout=10)
        assert not dest.exists()
        assert not (tmp_path / "m.bin.parts").exists()
        assert not (tmp_path / "m.bin.part").exists()
    finally:
        srv.shutdown()


def test_fallback_single_stream_when_no_range(tmp_path, payload):
    srv, hits = _make_server(payload, range_ok=False)
    try:
        url = f"http://127.0.0.1:{srv.server_port}/m.bin"
        dest = tmp_path / "m.bin"
        events = []
        dl.download(url, dest, sha256=hashlib.sha256(payload).hexdigest(),
                    threads=4, progress=events.append, timeout=10)
        assert dest.read_bytes() == payload
        assert events and events[0]["total"] == len(payload)
        # 探测 1 次 + 单流 1 次 (Range 被忽略返回 200)
        assert len(hits) == 2
    finally:
        srv.shutdown()


def test_open_falls_back_to_direct_when_env_proxy_refused(monkeypatch):
    """环境变量残留死代理 (端口未监听) 时自动回退直连, 且不复用被改写的 req。"""
    calls = []

    def fake_urlopen(req, timeout=None):
        req.set_proxy("127.0.0.1:44444", "http")   # 模拟 urllib 把 req 指向代理
        raise urllib.error.URLError(
            ConnectionRefusedError(10061, "由于目标计算机积极拒绝，无法连接。"))

    class FakeResp:
        pass

    class FakeOpener:
        def open(self, req, timeout=None):
            calls.append((req.full_url, req.host))
            return FakeResp()

    monkeypatch.setattr(dl.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(dl, "_NO_PROXY_OPENER", FakeOpener())
    monkeypatch.setattr(dl, "_DIRECT_ONLY", False)
    resp = dl._open("https://hf-mirror.com/a.bin", {"Range": "bytes=0-0"}, 5.0, False)
    assert isinstance(resp, FakeResp)
    assert calls == [("https://hf-mirror.com/a.bin", "hf-mirror.com")]
    assert dl._DIRECT_ONLY is True


def test_download_urls_mirror_first():
    from adr.models.hub import PretrainedInfo, download_urls
    info = PretrainedInfo(
        name="x", category="c", filename="w.pt",
        url="https://huggingface.co/org/repo/resolve/main/w.pt")
    assert download_urls(info) == [
        "https://hf-mirror.com/org/repo/resolve/main/w.pt",
        "https://huggingface.co/org/repo/resolve/main/w.pt",
    ]
    other = PretrainedInfo(name="y", category="c", filename="w.bin",
                           url="https://example.com/w.bin")
    assert download_urls(other) == ["https://example.com/w.bin"]


def test_worker_script_standalone_progress_and_download(tmp_path, payload):
    """以文件路径直接运行下载器 (纯标准库, 不 import adr → 秒级启动)。"""
    srv, _ = _make_server(payload)
    try:
        dest = tmp_path / "w.bin"
        worker = Path(dl.__file__).resolve()
        r = subprocess.run(
            [sys.executable, "-u", str(worker),
             "--name", "tiny", "--dest", str(dest),
             "--sha256", hashlib.sha256(payload).hexdigest(),
             "--threads", "4", "--size-mb", "3",
             "--url", f"http://127.0.0.1:{srv.server_port}/m.bin"],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=60)
        assert r.returncode == 0, r.stdout + r.stderr
        assert dest.read_bytes() == payload
        assert "[dl] " in r.stdout and "100.0%" in r.stdout
    finally:
        srv.shutdown()


def test_models_download_endpoint_uses_fast_worker(tmp_path, monkeypatch):
    """模型库下载改走轻量 worker (不再 -m adr.cli 空等 torch 启动), 进度/落盘正常。"""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from adr.core import settings_store
    from adr.models import hub
    from adr.server import console

    payload = bytes((i * 13) & 0xFF for i in range(1 << 20))
    srv, _ = _make_server(payload)
    try:
        monkeypatch.setattr(settings_store, "adr_data_dir", lambda: tmp_path / "data")
        info = SimpleNamespace(
            url=f"http://127.0.0.1:{srv.server_port}/m.bin", filename="m.bin",
            sha256=hashlib.sha256(payload).hexdigest(), size_mb=1.0)
        monkeypatch.setitem(hub.PRETRAINED_REGISTRY, "tinyfast", info)
        monkeypatch.setattr(hub, "get_hub", lambda: SimpleNamespace(
            cache_dir=tmp_path, is_downloaded=lambda n: False))
        saved = {**console._dl, "logs": deque(console._dl["logs"], maxlen=200)}
        with console._dl_lock:
            console._dl.update(state="idle", proc=None, name="", run_id=0)
            console._dl["logs"].clear()
        app = FastAPI()
        app.include_router(console.router)
        client = TestClient(app)
        try:
            r = client.post("/api/adr/v1/models/download",
                            json={"name": "tinyfast"})
            assert r.json()["state"] == "downloading"
            st = {}
            for _ in range(150):
                st = client.get("/api/adr/v1/models/download/status").json()
                if st["state"] != "downloading":
                    break
                time.sleep(0.1)
            assert st["state"] == "done", st
            assert st["percent"] == 100
            assert (tmp_path / "m.bin").read_bytes() == payload
        finally:
            with console._dl_lock:
                console._dl.clear()
                console._dl.update(saved)
    finally:
        srv.shutdown()


def test_progress_line_format_and_eta_helpers():
    line = dl.progress_line(42.3, 0, 0, 0, None)
    assert "42.3%" in line and "MB/s" in line and "ETA --:--" in line
    assert dl.fmt_eta(0) == "00:00"
    assert dl.fmt_eta(65) == "01:05"
    assert dl.fmt_eta(3661) == "1:01:01"
    line2 = dl.progress_line(50.0, 512 << 20, 1024 << 20, 4 << 20, 120)
    assert "512.0/1024.0 MB" in line2 and "4.00 MB/s" in line2 and "ETA 02:00" in line2


def test_console_parses_downloader_progress_line():
    from adr.server import console
    p = console._dl_parse_progress(
        "[dl] 42.3% 320.5/1024.0 MB 2.50 MB/s ETA 00:04:10")
    assert p["percent"] == 42.3
    assert p["speed_mbps"] == 2.5
    assert p["eta_sec"] == 250
    assert p["downloaded_mb"] == 320.5 and p["total_mb"] == 1024.0
    assert console._dl_eta_to_sec("1:02:03") == 3723


def test_settings_train_download_export_fields(tmp_path, monkeypatch):
    from adr.core import settings_store
    monkeypatch.setattr(settings_store, "adr_data_dir", lambda: tmp_path / "data")
    monkeypatch.delenv("ADR_TTS_API_KEY", raising=False)
    d = settings_store.get_settings()
    assert d["train"] == {"allow_cpu": False}
    assert d["download"] == {"threads": 4, "threads_chosen": False}
    assert d["export"] == {"author": ""}
    up = settings_store.update_settings({
        "train": {"allow_cpu": True},
        "download": {"threads": 8, "threads_chosen": True},
        "export": {"author": "  作者甲  "},
    })
    assert up["train"]["allow_cpu"] is True
    assert up["download"]["threads"] == 8 and up["download"]["threads_chosen"] is True
    assert up["export"]["author"] == "作者甲"
    with pytest.raises(ValueError):
        settings_store.update_settings({"download": {"threads": 17}})
    with pytest.raises(ValueError):
        settings_store.update_settings({"download": {"threads": 0}})
    with pytest.raises(ValueError):
        settings_store.update_settings({"train": {"allow_cpu": "yes"}})
    with pytest.raises(ValueError):
        settings_store.update_settings({"export": {"author": "x" * 65}})
