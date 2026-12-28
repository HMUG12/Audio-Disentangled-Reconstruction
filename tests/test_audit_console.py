"""批次66 审计回归: console 训练控制面 / 上传探测 / 建档日志。"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections import deque

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from adr.server import console


class FakeProc:
    def __init__(self, lines=(), rc=0, alive=False, term_raises=False):
        self.stdout = iter(lines)
        self.rc = rc
        self.alive = alive
        self.term_raises = term_raises
        self.terminated = self.killed = False
        self.pid = 4242

    def poll(self):
        return None if self.alive else self.rc

    def wait(self, timeout=None):
        if self.alive:
            raise subprocess.TimeoutExpired("x", timeout or 0)
        return self.rc

    def terminate(self):
        self.terminated = True
        if self.term_raises:
            raise PermissionError("denied")
        self.alive = False

    def kill(self):
        self.killed = True
        if self.term_raises:
            raise PermissionError("denied")
        self.alive = False


@pytest.fixture(autouse=True)
def _iso_train(tmp_path, monkeypatch):
    """_train 是模块级全局: 用例前后保存/恢复, 并隔离输出目录。"""
    saved = {**console._train, "logs": deque(console._train["logs"], maxlen=400)}
    monkeypatch.setattr(console, "OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setattr(console, "UPLOAD_DIR", tmp_path / "output" / "uploads")
    console._train.update(state="idle", proc=None, gate=None, exp="",
                          exit_code=None, bind_voice="", reader=None)
    saved_q = list(console._train_queue)
    console._train_queue.clear()
    real_kill_tree = console._kill_tree

    def safe_kill_tree(p, graceful=False):  # FakeProc 的 pid 是假的, 绝不能 taskkill
        if isinstance(p, FakeProc):
            return p.terminate() if graceful else p.kill()
        return real_kill_tree(p, graceful)

    monkeypatch.setattr(console, "_kill_tree", safe_kill_tree)
    # 训练收尾会起真实后台预热 (联网下载底模/ASR)。单测里必须替换为 no-op:
    # 残留的预热线程会把 gsv_engine._LOADING 长期置真, 后续用例的
    # /api/v2/tts 全被 503 engine_loading 打中 (且测试机会真的联网下载)。
    monkeypatch.setattr("adr.models.gsv_engine.prewarm", lambda *a, **k: None)
    # 设备门禁与本机是否有 N 卡解耦: 默认按「有可用 CUDA」口径 (CPU 训练门禁另有专测)
    monkeypatch.setattr(console, "_cuda_probe", lambda: True)
    yield
    rd = console._train.get("reader")
    rid = max(console._train["run_id"], saved["run_id"]) + 1
    console._train.clear()
    console._train.update(saved, run_id=rid)
    console._train_queue[:] = saved_q
    if rd is not None and rd.is_alive():
        rd.join(timeout=5)  # 等队列接力线程收尾, 防串场


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("ADR_TTS_API_KEY", raising=False)
    app = FastAPI()
    app.include_router(console.router)
    return TestClient(app)


def _audio(tmp_path):
    """批次78 (#11): 训练音频必须落在 UPLOAD_DIR 内, 故写到隔离后的上传目录。"""
    d = console.UPLOAD_DIR
    d.mkdir(parents=True, exist_ok=True)
    p = d / "in.wav"
    p.write_bytes(b"RIFF0000WAVEfmt ")
    return str(p)


# ─── #12 / #29: 旧 reader 不碰新一轮 ───

def test_stale_reader_does_not_touch_new_run():
    new_gate = FakeProc(alive=True)
    old_gate = FakeProc(alive=True)
    console._train.update(state="running", proc=FakeProc(alive=True),
                          gate=new_gate, exit_code=None, run_id=7)
    console._train["logs"].clear()
    console._train_reader(FakeProc(lines=["old line\n"], rc=1), old_gate, run_id=6)
    assert console._train["state"] == "running"
    assert console._train["exit_code"] is None
    assert console._train["gate"] is new_gate and not new_gate.terminated
    assert old_gate.terminated                      # 只收自己的门禁
    assert "old line" not in list(console._train["logs"])


def test_reader_finishes_own_run():
    gate = FakeProc(alive=True)
    console._train.update(state="running", gate=gate, run_id=3)
    console._train_reader(FakeProc(lines=["a\n"], rc=0), gate, run_id=3)
    assert console._train["state"] == "done"
    assert console._train["exit_code"] == 0
    assert console._train["gate"] is None and gate.terminated


def test_start_rejected_while_stopped_proc_still_alive(client, tmp_path):
    console._train.update(state="stopped", proc=FakeProc(alive=True))
    r = client.post("/api/adr/v1/train/start",
                    json={"audio_path": _audio(tmp_path), "gate_on": False})
    assert r.status_code == 409


# ─── #13: stop 失败不能报 stopped ───

def test_stop_failure_reports_error_and_keeps_running(client):
    p = FakeProc(alive=True, term_raises=True)
    console._train.update(state="running", proc=p, run_id=1)
    r = client.post("/api/adr/v1/train/stop")
    assert r.status_code == 500
    assert console._train["state"] == "running"


def test_stop_success(client):
    p = FakeProc(alive=True)
    console._train.update(state="running", proc=p, run_id=1)
    r = client.post("/api/adr/v1/train/stop")
    assert r.status_code == 200 and r.json() == {"state": "stopped"}
    assert p.terminated and console._train["state"] == "stopped"


# ─── #14: TRAIN_TIMEOUT 真正生效 ───

def test_train_timeout_kills_hung_process(monkeypatch):
    monkeypatch.setattr(console, "TRAIN_TIMEOUT", 0.3)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                            stdout=subprocess.PIPE, text=True)
    console._train.update(state="running", proc=proc, run_id=5)
    t0 = time.time()
    console._train_reader(proc, None, run_id=5)
    assert time.time() - t0 < 30
    assert console._train["state"] == "failed"
    assert any("[timeout]" in ln for ln in console._train["logs"])


def test_timeout_is_idle_not_total(monkeypatch):
    """2026-12-06: 看门狗看「连续无新输出」而不是总时长 — 持续输出的长训练禁杀。"""
    monkeypatch.setattr(console, "TRAIN_TIMEOUT", 1.0)
    code = "import time\nfor i in range(20):\n print(i, flush=True); time.sleep(0.1)"
    proc = subprocess.Popen([sys.executable, "-u", "-c", code],
                            stdout=subprocess.PIPE, text=True)
    console._train.update(state="running", proc=proc, run_id=21)
    t0 = time.time()
    console._train_reader(proc, None, run_id=21)
    assert time.time() - t0 > 1.5        # 总时长确实超过 TRAIN_TIMEOUT
    assert console._train["state"] == "done"
    assert not any("[timeout]" in ln for ln in console._train["logs"])


# ─── #15: 门禁启动失败可见 / 日志句柄关闭 / 回滚收割 ───

def _fake_popen(monkeypatch, gate_fail=False, train_fail=False, seen=None):
    seen = seen if seen is not None else {}

    def fake(cmd, **kw):
        if any("train_gate.py" in str(c) for c in cmd):
            if gate_fail:
                raise OSError("no interpreter")
            seen["gate_fh"] = kw.get("stdout")
            seen["gate"] = FakeProc(alive=True)
            return seen["gate"]
        if train_fail:
            raise OSError("spawn failed")
        return FakeProc(lines=[], rc=0)

    monkeypatch.setattr(console.subprocess, "Popen", fake)
    return seen


def _wait_idle():
    for _ in range(100):
        if console._train["state"] != "running":
            return
        time.sleep(0.02)


def test_gate_spawn_failure_logged(client, tmp_path, monkeypatch, caplog):
    _fake_popen(monkeypatch, gate_fail=True)
    with caplog.at_level(logging.WARNING, logger="adr.server.console"):
        r = client.post("/api/adr/v1/train/start",
                        json={"audio_path": _audio(tmp_path), "gate_on": True})
    assert r.status_code == 200
    assert set(r.json()) == {"state", "exp", "epochs", "recipe"}
    _wait_idle()
    assert any("门禁启动失败" in ln for ln in console._train["logs"])
    assert "门禁启动失败" in caplog.text


def test_gate_log_handle_closed(client, tmp_path, monkeypatch):
    seen = _fake_popen(monkeypatch)
    r = client.post("/api/adr/v1/train/start",
                    json={"audio_path": _audio(tmp_path), "gate_on": True})
    assert r.status_code == 200
    _wait_idle()
    assert seen["gate_fh"].closed


def test_train_spawn_failure_reaps_gate(client, tmp_path, monkeypatch):
    seen = _fake_popen(monkeypatch, train_fail=True)
    r = client.post("/api/adr/v1/train/start",
                    json={"audio_path": _audio(tmp_path), "gate_on": True})
    assert r.status_code == 500
    assert seen["gate"].terminated and seen["gate"].poll() is not None
    assert seen["gate_fh"].closed
    assert console._train["state"] != "running"


# ─── CPU 训练开关门禁 (默认关闭; 勾选后传 --allow-cpu-train) ───

def test_train_cpu_gate_default_blocks(client, tmp_path, monkeypatch):
    monkeypatch.setattr(console, "_cuda_probe", lambda: False)
    monkeypatch.setattr(console, "_cpu_train_allowed", lambda: False)
    r = client.post("/api/adr/v1/train/start",
                    json={"audio_path": _audio(tmp_path), "gate_on": False})
    assert r.status_code == 400
    assert "CPU 训练" in r.json()["detail"]
    assert console._train["state"] == "idle"


def test_train_cpu_gate_allowed_adds_flag(client, tmp_path, monkeypatch):
    seen = {}

    def fake(cmd, **kw):
        seen["cmd"] = list(cmd)
        return FakeProc(lines=[], rc=0)

    monkeypatch.setattr(console.subprocess, "Popen", fake)
    monkeypatch.setattr(console, "_cuda_probe", lambda: False)
    monkeypatch.setattr(console, "_cpu_train_allowed", lambda: True)
    r = client.post("/api/adr/v1/train/start",
                    json={"audio_path": _audio(tmp_path), "gate_on": False})
    assert r.status_code == 200
    assert "--allow-cpu-train" in seen["cmd"]
    _wait_idle()
    assert console._train.get("cpu_train") is True


def test_train_eta_uses_weight_intervals(monkeypatch, tmp_path):
    """训练 ETA: 两个 s2 权重写盘间隔 → 剩余轮数外推。"""
    gsv = tmp_path / "gsv"
    wdir = gsv / "SoVITS_weights_v2"
    wdir.mkdir(parents=True)
    now = time.time()
    for i, off in ((1, -200), (2, -100)):
        p = wdir / f"expE_e{i}_s1.pth"
        p.write_bytes(b"w")
        os.utime(p, (now + off, now + off))
    monkeypatch.setattr(console, "GSV_DIR", gsv)
    snap = {"state": "running", "exp": "expE", "epochs": 8}
    eta, prog = console._train_eta(snap)
    assert prog == 25.0
    assert eta is not None and 550 <= eta <= 650   # 100s/轮 × 6 轮 ≈ 600s
    snap["state"] = "done"
    assert console._train_eta(snap)[0] is None


# ─── #16: load_voice 错误分类 ───

def _resume(client, tmp_path, name):
    return client.post("/api/adr/v1/train/start", json={
        "audio_path": _audio(tmp_path), "gate_on": False, "resume_from": name})


def test_resume_corrupt_meta_not_reported_missing(client, tmp_path, monkeypatch):
    from adr.models import voice_library
    vd = tmp_path / "voices"
    (vd / "坏档").mkdir(parents=True)
    (vd / "坏档" / "meta.json").write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(voice_library, "VOICES_DIR", vd)
    r = _resume(client, tmp_path, "坏档")
    assert r.status_code == 400
    assert "损坏" in r.json()["detail"]
    assert "不存在" not in r.json()["detail"]


def test_resume_missing_still_not_found(client, tmp_path, monkeypatch):
    from adr.models import voice_library
    monkeypatch.setattr(voice_library, "VOICES_DIR", tmp_path / "voices")
    r = _resume(client, tmp_path, "幽灵")
    assert r.status_code == 400 and "续训档案不存在" in r.json()["detail"]


def test_resume_invalid_name(client, tmp_path, monkeypatch):
    from adr.models import voice_library
    monkeypatch.setattr(voice_library, "VOICES_DIR", tmp_path / "voices")
    r = _resume(client, tmp_path, "..")
    assert r.status_code == 400 and "非法" in r.json()["detail"]


# ─── 续训独立实验名: 不覆盖上一轮权重, 门禁曲线另起一份 ───

def test_resume_derives_separate_exp(tmp_path, monkeypatch):
    monkeypatch.setattr(console, "GSV_DIR", tmp_path / "gsv")
    assert console._resume_exp_name("v") == ("v_r2", 2)
    wd = tmp_path / "gsv" / "SoVITS_weights_v2"
    wd.mkdir(parents=True)
    (wd / "v_r2_e1.pth").write_bytes(b"x")
    assert console._resume_exp_name("v") == ("v_r3", 3)


# ─── #18: _probe_audio 异常归一为 ValueError → 上传 400 且删文件 ───

def test_probe_timeout_becomes_value_error(tmp_path, monkeypatch):
    p = tmp_path / "x.m4a"
    p.write_bytes(b"garbage")
    monkeypatch.setattr(console.shutil, "which", lambda n: "ffprobe")

    def boom(*a, **k):
        raise subprocess.TimeoutExpired("ffprobe", 30)

    monkeypatch.setattr(console.subprocess, "run", boom)
    with pytest.raises(ValueError):
        console._probe_audio(p)


def test_probe_missing_soundfile_falls_back(tmp_path, monkeypatch):
    p = tmp_path / "x.wav"
    p.write_bytes(b"garbage")
    monkeypatch.setitem(sys.modules, "soundfile", None)  # import → ImportError
    monkeypatch.setattr(console.shutil, "which", lambda n: None)
    monkeypatch.setattr(console, "OUTPUT_DIR", tmp_path / "a" / "b" / "output")
    assert console._probe_audio(p)["via"] == "none"


def test_prepare_train_supports_multi_audio_and_force_flag(tmp_path):
    """多段录音合并到同一训练 + 素材未通过仍继续选项。"""
    d = console.UPLOAD_DIR
    d.mkdir(parents=True, exist_ok=True)
    a, b = d / "a.wav", d / "b.wav"
    a.write_bytes(b"RIFF0000WAVEfmt ")
    b.write_bytes(b"RIFF0000WAVEfmt ")
    body = console.TrainStartReq(
        audio_paths=[str(a), str(b)], exp_name="multi_x", gate_on=False,
        allow_material_reject=True)
    prep = console._prepare_train(body)
    assert len(prep["audios"]) == 2
    assert str(prep["audios"][0]) in prep["cmd"]
    assert str(prep["audios"][1]) in prep["cmd"]
    assert "--allow-material-reject" in prep["cmd"]
    assert prep["audio"] == prep["audios"][0]


def test_prepare_train_requires_at_least_one_audio(client):
    r = client.post("/api/adr/v1/train/start",
                    json={"audio_paths": [], "gate_on": False})
    assert r.status_code == 400


def test_upload_probe_oserror_is_400_and_cleans(client, tmp_path, monkeypatch):
    monkeypatch.setattr(console.shutil, "which", lambda n: "ffprobe")

    def boom(*a, **k):
        raise OSError("exec format error")

    monkeypatch.setattr(console.subprocess, "run", boom)
    r = client.post("/api/adr/v1/train/upload",
                    files={"file": ("a.m4a", b"not audio", "audio/mp4")})
    assert r.status_code == 400
    up = tmp_path / "output" / "uploads"
    assert not up.exists() or not any(up.iterdir())


def test_upload_zip_rejected(client):
    """批次99 (R4-DATA-01): 训练素材不再收 .zip (无人解压, 建档必失败)。"""
    r = client.post("/api/adr/v1/train/upload",
                    files={"file": ("a.zip", b"PK\x03\x04", "application/zip")})
    assert r.status_code == 415


# ─── #19: 建档失败保留堆栈 ───

def test_profile_worker_logs_traceback(monkeypatch, caplog):
    from adr.models import voice_library

    def boom(*a, **k):
        raise RuntimeError("engine OOM")

    monkeypatch.setattr(voice_library, "save_voice_auto", boom)
    with caplog.at_level(logging.ERROR, logger="adr.server.console"):
        console._profile_worker("n", "a.wav", "t", "")
    assert console._profile_job["state"] == "failed"
    assert any(r.exc_info and "engine OOM" in str(r.exc_info[1])
               for r in caplog.records)


# ─── 批次66: #14/#29 major — 看门狗 + stop 整树杀, 孙进程不拖住管道 ───

def _shell_child_cmd(seconds: int) -> str:
    """经 shell 起一个真正长睡的孙进程, 返回命令串。

    跨平台: POSIX 下 shell=True 传 list 只把首项当命令串 (python -c 参数错位,
    孙进程立即退出), 必须传字符串; Windows 用 list2cmdline 保持带引号路径。
    """
    argv = [sys.executable, "-c", f"import time;time.sleep({seconds})"]
    if os.name == "nt":
        return subprocess.list2cmdline(argv)
    import shlex
    return shlex.join(argv)


def test_timeout_kills_grandchild_and_reader_finishes(monkeypatch, tmp_path):
    """批次66: 看门狗必须整树杀 — 父 Popen(shell=True) 孙, 只杀父时孙仍握管道
    reader 等不到 EOF。此测真起孙进程验证整树 kill 能让 reader 完成。"""
    monkeypatch.setattr(console, "TRAIN_TIMEOUT", 1.0)
    monkeypatch.setattr(console, "OUTPUT_DIR", tmp_path / "output")
    script = tmp_path / "parent.py"
    script.write_text(
        "import subprocess\n"
        f"subprocess.run({_shell_child_cmd(60)!r}, shell=True)\n",
        encoding="utf-8")
    proc = subprocess.Popen([sys.executable, str(script)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, start_new_session=True)
    console._train.update(state="running", proc=proc, run_id=8)
    t0 = time.time()
    console._train_reader(proc, None, run_id=8)
    elapsed = time.time() - t0
    # 阈值 30s: 全量套件负载下实测 16.3s (spawn+taskkill 慢), 单跑 ~3s;
    # 判别本质是 "不等孙进程自然退出 (60s)" — 30s 两侧余量充足
    assert elapsed < 30, "reader 不该等孙进程自然退出 (60s)"
    assert console._train["state"] == "failed"
    assert any("[timeout]" in ln for ln in console._train["logs"])


def test_train_stop_kills_tree_not_only_parent(monkeypatch, tmp_path, client):
    """批次66: /train/stop 必须整树杀, 不然孙进程继续占卡且 reader 等不到 EOF;
    start 会拒绝 (reader 仍 alive)。真起孙进程验证。"""
    monkeypatch.setattr(console, "OUTPUT_DIR", tmp_path / "output")
    script = tmp_path / "p.py"
    script.write_text(
        "import subprocess\n"
        f"subprocess.run({_shell_child_cmd(180)!r}, shell=True)\n",
        encoding="utf-8")
    proc = subprocess.Popen([sys.executable, str(script)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, start_new_session=True)
    reader = threading.Thread(target=console._train_reader, args=(proc, None, 9),
                              daemon=True)
    console._train.update(state="running", proc=proc, run_id=9, reader=reader)
    reader.start()
    time.sleep(0.1)
    try:
        r = client.post("/api/adr/v1/train/stop")
        assert r.status_code == 200
        # 45s: stop 整树杀正常亚秒级收尾, 全量套件高负载下实测曾 >20s (taskkill
        # 排队); 孙进程 180s 自然退出 — 杀树失效时 reader 仍不会在 45s 内结束,
        # 断言保持判别力。
        reader.join(timeout=45)
        assert not reader.is_alive(), "reader 该在 stop 后收尾, 不该等孙进程自然退"
        assert console._train["state"] == "stopped"
    finally:
        # 断言失败也清掉进程树/线程, 避免残留 reader 干扰后续用例 (曾导致串扰)
        if reader.is_alive():
            try:
                console._kill_tree(proc)
            except Exception:  # noqa: BLE001
                pass
            reader.join(timeout=10)


def test_start_queued_while_reader_alive(client, tmp_path, monkeypatch):
    """批次66/新: reader 活着 (上一轮收尾中) → 不再 409, 而是进入内存队列。"""
    monkeypatch.setattr(console, "OUTPUT_DIR", tmp_path / "output")
    alive_thread = threading.Thread(target=lambda: time.sleep(10), daemon=True)
    alive_thread.start()
    console._train.update(state="idle", proc=None, reader=alive_thread)
    console._train_queue.clear()
    r = client.post("/api/adr/v1/train/start",
                    json={"audio_path": _audio(tmp_path), "gate_on": False})
    assert r.status_code == 200
    assert r.json().get("state") == "queued"
    assert len(console._train_queue) == 1
    console._train_queue.clear()
    console._train.update(reader=None)
    alive_thread.join(timeout=0.01)  # 快速清场


def test_queue_cancel_and_snapshot(client):
    console._train_queue.append({
        "id": "q7", "exp": "exp_a", "epochs": 4, "recipe": "8gb",
        "bind_voice": "", "created_at": 0.0, "_prep": {"audio": "secret.wav"}})
    snap = console._train_snapshot()
    assert snap["queue_depth"] == 1
    assert snap["queue"][0]["id"] == "q7"
    assert "_prep" not in snap["queue"][0]   # 启动参数不外泄
    r = client.post("/api/adr/v1/train/queue/cancel", json={"id": "q7"})
    assert r.status_code == 200 and r.json()["state"] == "canceled"
    assert console._train_queue == []
    assert client.post("/api/adr/v1/train/queue/cancel",
                       json={"id": "q7"}).status_code == 404


def test_queue_drain_starts_next(monkeypatch, tmp_path):
    console._train.update(state="done", proc=None, reader=None)
    prep = {"cmd": ["fake-train"], "audio": tmp_path / "a.wav", "exp": "exp_b",
            "epochs": 2, "recipe": "8gb", "bind_voice": "", "gate_on": False}
    console._train_queue.append({
        "id": "q8", "exp": "exp_b", "epochs": 2, "recipe": "8gb",
        "bind_voice": "", "created_at": 0.0, "_prep": prep})
    spawned = []
    monkeypatch.setattr(console.subprocess, "Popen",
                        lambda cmd, **kw: spawned.append(cmd) or FakeProc())
    console._drain_train_queue()
    assert console._train_queue == []
    assert spawned == [["fake-train"]]
    assert console._train["exp"] == "exp_b"
    rd = console._train.get("reader")
    if rd is not None:
        rd.join(timeout=5)


# ─── 批次66: minor — TRAIN_TIMEOUT 环境变量解析健壮 ───

def test_timeout_env_bad_value_fallback(monkeypatch, caplog):
    """批次66: ADR_TRAIN_TIMEOUT=2h 等非法值 → 回落默认值并告警, 不让导入失败。"""
    with caplog.at_level(logging.WARNING, logger="adr.server.console"):
        v = console._parse_timeout("2h")
    assert v == 7200.0
    assert "非法" in caplog.text


def test_timeout_env_negative_fallback(caplog):
    with caplog.at_level(logging.WARNING, logger="adr.server.console"):
        v = console._parse_timeout("-1")
    assert v == 7200.0
    assert "非法" in caplog.text


def test_timeout_env_zero_fallback(caplog):
    with caplog.at_level(logging.WARNING, logger="adr.server.console"):
        v = console._parse_timeout("0")
    assert v == 7200.0


def test_timeout_env_valid_returns_value():
    assert console._parse_timeout("3600") == 3600.0
    assert console._parse_timeout(None) == 7200.0


# ─── 2026-12-06: 合成占用时拒绝开训 / 引擎释放失败中止 ───

def test_start_rejected_while_synth_busy(client, tmp_path, monkeypatch):
    """训练与合成共用显存: 有合成在跑/排队时必须 409, 不能照常开训。"""
    from adr.models import gsv_engine
    monkeypatch.setattr(gsv_engine, "synth_busy", lambda: 1)
    monkeypatch.setattr(gsv_engine, "queue_depth", lambda: 2)
    r = client.post("/api/adr/v1/train/start",
                    json={"audio_path": _audio(tmp_path), "gate_on": False})
    assert r.status_code == 409
    assert "合成" in r.json()["detail"]
    assert console._train["state"] == "idle"


def test_start_aborts_when_engine_cannot_release(client, tmp_path, monkeypatch):
    """引擎已就绪但释放失败时必须中止训练 (否则双份模型抢显存)。"""
    from adr.models import gsv_engine
    monkeypatch.setattr(gsv_engine, "synth_busy", lambda: 0)
    monkeypatch.setattr(gsv_engine, "queue_depth", lambda: 0)
    monkeypatch.setattr(gsv_engine, "is_ready", lambda: True)

    def boom(_why):
        raise RuntimeError("stalled")

    monkeypatch.setattr(gsv_engine, "reset_engine", boom)
    r = client.post("/api/adr/v1/train/start",
                    json={"audio_path": _audio(tmp_path), "gate_on": False})
    assert r.status_code == 409
    assert "无法释放" in r.json()["detail"]
    assert console._train["state"] == "idle"


# ─── 批次66: minor — timeout 日志写在 kill 之后 ───

def test_timeout_log_after_kill_success(monkeypatch):
    """批次66: 「已强杀」写在 kill 成功后, 不在 kill 之前承诺。"""
    monkeypatch.setattr(console, "TRAIN_TIMEOUT", 0.2)
    proc = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(60)"],
                            stdout=subprocess.PIPE, text=True, start_new_session=True)
    console._train.update(state="running", proc=proc, run_id=11)
    console._train_reader(proc, None, run_id=11)
    logs = list(console._train["logs"])
    assert any("已强杀" in ln for ln in logs), "成功 kill 后该写「已强杀」"


def test_timeout_log_kill_failure(monkeypatch):
    """批次66: kill 抛异常时日志写「强杀失败」, 不写「已强杀」承诺。"""
    monkeypatch.setattr(console, "TRAIN_TIMEOUT", 0.2)

    class Hung(FakeProc):
        def __init__(self):
            super().__init__(rc=1, alive=True, term_raises=True)
            self.stdout = self._lines()

        def _lines(self):  # 惰性生成器: 读时卡 0.6s 后 EOF, 期间看门狗触发
            time.sleep(0.6)
            self.alive = False
            yield from ()

        def wait(self, timeout=None):
            return self.rc

    console._train.update(state="running", proc=None, run_id=12)
    console._train_reader(Hung(), None, run_id=12)
    logs = list(console._train["logs"])
    assert not any("已强杀" in ln for ln in logs), "kill 失败不该写「已强杀」"
    assert any("强杀失败" in ln for ln in logs)


# ─── 批次78 / CODE_REVIEW #11: 训练音频路径白名单 ───

def test_train_start_rejects_audio_outside_upload_dir(client, tmp_path):
    """上传目录外的本地文件不能当训练素材 (防任意路径读取 + 存在性探针)。"""
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"RIFF0000WAVEfmt ")
    r = client.post("/api/adr/v1/train/start",
                    json={"audio_path": str(outside), "gate_on": False})
    assert r.status_code == 400
    assert "音频不存在或不可用" in r.json()["detail"]


def test_train_start_rejects_directory_inside_upload_dir(client):
    """上传目录内的目录 (非普通文件) 同样拒绝: 原来 exists() 会放行。"""
    console.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    d = console.UPLOAD_DIR / "dir.wav"
    d.mkdir(exist_ok=True)
    r = client.post("/api/adr/v1/train/start",
                    json={"audio_path": str(d), "gate_on": False})
    assert r.status_code == 400
    assert "音频不存在或不可用" in r.json()["detail"]


def test_resolve_upload_audio_accepts_relative_name(tmp_path, monkeypatch):
    """相对名基于上传目录解析 (兼容只回传文件名的老客户端)。"""
    console.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    (console.UPLOAD_DIR / "rel.wav").write_bytes(b"RIFF0000WAVEfmt ")
    got = console._resolve_upload_audio("rel.wav")
    assert got == (console.UPLOAD_DIR / "rel.wav").resolve()


def test_models_import_rejects_oversize_upload(client, tmp_path, monkeypatch):
    """模型导入按累计字节封顶: 超过上限立即 413, 不把磁盘写满 (P1-03)。"""
    from types import SimpleNamespace

    from adr.models import hub

    info = SimpleNamespace(filename="w.bin", size_mb=1, sha256="")
    monkeypatch.setitem(hub.PRETRAINED_REGISTRY, "tiny", info)
    monkeypatch.setattr(hub, "get_hub",
                        lambda: SimpleNamespace(cache_dir=tmp_path))
    monkeypatch.setattr(console, "_model_import_cap", lambda _info: 1 << 20)
    r = client.post("/api/adr/v1/models/tiny/import",
                    files={"file": ("w.bin", b"x" * (2 << 20))})
    assert r.status_code == 413
    assert not (tmp_path / "w.bin.part").exists()


def test_cancel_model_download(client, monkeypatch):
    """取消下载: 整树终止 + 终态 cancelled, 且不覆盖已完成状态 (P2-05)。"""
    killed: list = []
    monkeypatch.setattr(console, "_kill_tree",
                        lambda p, **kw: killed.append(p))
    fake = object()
    with console._dl_lock:
        console._dl.update(state="downloading", proc=fake, name="x")
    try:
        r = client.post("/api/adr/v1/models/download/cancel")
        assert r.json()["state"] == "cancelled"
        assert killed == [fake]
        # 空闲/已完成时再点取消: 原状态不变, 不误杀进程
        assert client.post("/api/adr/v1/models/download/cancel").json()["state"] == "cancelled"
        assert len(killed) == 1
    finally:
        with console._dl_lock:
            console._dl.update(state="idle", proc=None, name="")


def _save_dl() -> dict:
    return {**console._dl, "logs": deque(console._dl["logs"], maxlen=200)}


def _restore_dl(saved: dict) -> None:
    with console._dl_lock:
        console._dl.clear()
        console._dl.update(saved)


def test_stale_download_reader_does_not_touch_new_run():
    """批次132: 取消后立刻重下, 旧 reader 迟到收尾不得覆盖新一轮状态/日志。"""
    saved = _save_dl()
    try:
        with console._dl_lock:
            console._dl.update(state="downloading", proc=object(), name="new",
                               percent=66, exit_code=None, run_id=2)
            console._dl["logs"].clear()
        # run_id=1 的旧 reader 在取消后才结束, 返回码非 0
        console._dl_reader(FakeProc(lines=[" 10% [old]\n"], rc=1), 1)
        with console._dl_lock:
            assert console._dl["state"] == "downloading"
            assert console._dl["exit_code"] is None
            assert console._dl["percent"] == 66
            assert list(console._dl["logs"]) == []
    finally:
        _restore_dl(saved)


def test_download_reader_finishes_own_run():
    """批次132: 本轮 reader 正常收尾仍要把 downloading 落到 done。"""
    saved = _save_dl()
    try:
        with console._dl_lock:
            console._dl.update(state="downloading", proc=object(), name="x",
                               percent=99, exit_code=None, run_id=5)
            console._dl["logs"].clear()
        console._dl_reader(FakeProc(lines=["100% done\n"], rc=0), 5)
        with console._dl_lock:
            assert console._dl["state"] == "done"
            assert console._dl["exit_code"] == 0
            assert console._dl["percent"] == 100
            assert "100% done" in list(console._dl["logs"])
    finally:
        _restore_dl(saved)


def test_profile_job_timeout_ignores_stale_worker(monkeypatch):
    """批次132: 建档超时判失败后, 旧 worker 迟到收尾不得覆盖状态。"""
    saved = {**console._profile_job}
    monkeypatch.setattr(console, "_PROFILE_TIMEOUT", 0.01)
    try:
        with console._profile_lock:
            console._profile_job.update(state="working", name="old",
                                        message="准备中…", info=None,
                                        started_at=time.time() - 1, run_id=1)
            console._profile_expire_locked()
            assert console._profile_job["state"] == "failed"
            assert console._profile_job["run_id"] == 2
        # run_id=1 的旧 worker 在判死后才收尾: 必须整轮让位
        console._profile_worker("old", "a.wav", "t", "", run_id=1)
        with console._profile_lock:
            assert console._profile_job["state"] == "failed"
            assert console._profile_job["run_id"] == 2
    finally:
        with console._profile_lock:
            console._profile_job.clear()
            console._profile_job.update(saved)


def test_system_stats_single_flight(monkeypatch):
    """批次132: 缓存过期时只允许一个线程真实采集, 其余复用旧快照。"""
    saved = {**console._stats_cache}
    calls = []

    def fake_collect():
        calls.append(1)
        time.sleep(0.2)
        return {"ok": len(calls)}

    monkeypatch.setattr(console, "_collect_stats", fake_collect)
    try:
        with console._stats_cache_lock:
            console._stats_cache.update(at=0.0, data={"ok": 0})
            console._stats_collecting = False
        out = []
        threads = [threading.Thread(
            target=lambda: out.append(console.system_stats())) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
        assert len(calls) == 1, "并发请求只应触发一次真实采集"
        assert len(out) == 4
    finally:
        with console._stats_cache_lock:
            console._stats_cache.clear()
            console._stats_cache.update(saved)
            console._stats_collecting = False


# ─── 批次100 (P2-01): 子进程环境过滤 — 服务端凭据不进训练/下载子进程 ───

def test_child_env_strips_service_credentials(monkeypatch):
    monkeypatch.setattr(console, "_proxy_reachable", lambda url: True)
    for k in console._SENSITIVE_ENV:
        monkeypatch.setenv(k, "secret-value")
    monkeypatch.setenv("ADR_KEEP_ME", "1")
    env = console._child_env({"EXTRA": 42})
    for k in console._SENSITIVE_ENV:
        assert k not in env, f"{k} 不应传给子进程"
    assert env["ADR_KEEP_ME"] == "1"
    assert env["EXTRA"] == "42"
    assert "127.0.0.1" in env["NO_PROXY"]


# ─── 2026-12-06: 训练异常退出恢复 (train_state.json) ───

def test_recover_train_state_marks_interrupted():
    f = console._train_state_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({
        "state": "running", "exp": "e01", "stage": "训练中 (epoch 3)",
        "started_at": 123.0, "log_file": "train.log",
    }, ensure_ascii=False), encoding="utf-8")
    console.recover_train_state(killed_orphan=True)
    snap = console._train_snapshot()
    assert snap["state"] == "failed"
    assert snap["interrupted"] is True
    assert "异常中断" in snap["stage"]
    assert any("回收" in ln for ln in snap["log_tail"])
    saved = json.loads(f.read_text(encoding="utf-8"))
    assert saved["state"] == "failed"


def test_recover_train_state_ignores_finished():
    f = console._train_state_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"state": "done"}), encoding="utf-8")
    console.recover_train_state()
    assert console._train_snapshot()["state"] == "idle"


def test_interrupted_ack_clears_flag(client):
    console._train["state"] = "failed"
    console._train["interrupted"] = True
    console._train["note"] = "上次训练异常中断"
    r = client.post("/api/adr/v1/train/interrupted/ack")
    assert r.status_code == 200
    assert r.json()["interrupted"] is False
    assert console._train["interrupted"] is False
