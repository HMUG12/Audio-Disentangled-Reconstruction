"""G1 门禁: 统一评测基线套件 — §4.2 句面/条件、§4.3 资源约束、报告结构与可复现性。

所有测试不加载真实 GSVEngine / speaker_sim (桩替换), 不抢本机资源。
"""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "eval_baseline.py"


def _load():
    spec = importlib.util.spec_from_file_location("_eval_baseline_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def stub_engine(monkeypatch):
    """桩 GSVEngine: 1s 正弦波; 桩 similarity 恒 0.75; 桩 clip_ref 原样。"""
    import numpy as np

    wav_cache: dict[str, tuple] = {}

    class _FakeEngine:
        def __init__(self, config=None):
            self.config = config
            self.calls: list[tuple[str, str, str]] = []
            self.warmed = False

        def warmup(self):
            self.warmed = True

        def synthesize(self, text, ref, **kw):
            self.calls.append(("nonstream", text, ref))
            sr = 22050
            t = np.linspace(0.0, 1.0, sr, endpoint=False)
            return np.sin(2 * 3.14159 * 440.0 * t).astype("float32"), sr

        def synthesize_stream(self, text, ref, **kw):
            self.calls.append(("stream", text, ref))
            import numpy as np2
            sr = 22050
            t = np2.linspace(0.0, 0.25, sr // 4, endpoint=False)
            chunk = np2.sin(2 * 3.14159 * 440.0 * t).astype("float32")
            yield chunk, sr
            yield chunk, sr

    fake_mod = types.ModuleType("adr.models.gsv_engine")
    fake_mod.GSVEngine = _FakeEngine
    fake_mod.GSVEngineConfig = lambda **kw: types.SimpleNamespace(**kw)
    monkeypatch.setitem(sys.modules, "adr.models.gsv_engine", fake_mod)
    monkeypatch.setitem(sys.modules, "adr.models", types.ModuleType("adr.models"))

    monkeypatch.setattr("adr.eval.speaker_sim.similarity",
                        lambda ref, test: 0.75)
    monkeypatch.setattr("adr.eval.probes.clip_ref", lambda ref, tag: ref)
    return wav_cache


def test_eval_set_covers_plan_42_categories():
    mod = _load()
    kinds = [k for k, _ in mod.EVAL_SENTS]
    assert set(kinds) == {"statement", "question", "exclaim", "long",
                          "mixed", "numeric", "dialect", "service"}
    texts = [t for _, t in mod.EVAL_SENTS]
    assert any("？" in t for t in texts) and any("！" in t for t in texts)
    assert any(any(c.isascii() and c.isalpha() for c in t) for t in texts)
    assert any(any(c.isdigit() for c in t) for t in texts)
    assert len({t for t in texts}) == len(texts)  # 无重复


def test_sents_hash_stable_and_sensitive():
    mod = _load()
    h1 = mod.sents_hash(mod.EVAL_SENTS)
    h2 = mod.sents_hash([(k, t) for k, t in mod.EVAL_SENTS])
    assert h1 == h2 and len(h1) == 16
    changed = list(mod.EVAL_SENTS)
    changed[0] = (changed[0][0], changed[0][1] + "。")
    assert mod.sents_hash(changed) != h1


def test_resource_limits_threads_without_priority(monkeypatch):
    mod = _load()
    applied = mod.apply_resource_limits(2, lower_priority=False)
    assert applied == {"threads": 2, "priority": "unchanged"}
    import os
    assert os.environ["OMP_NUM_THREADS"] == "2"
    import torch
    assert torch.get_num_threads() == 2
    applied0 = mod.apply_resource_limits(0, lower_priority=False)
    assert applied0["threads"] is None


def test_dry_run_prints_plan_only(tmp_path, capsys, monkeypatch):
    mod = _load()
    loaded = []

    def _boom(*a, **kw):
        loaded.append(True)
        raise AssertionError("dry-run 不得加载引擎")

    monkeypatch.setattr("adr.models.gsv_engine.GSVEngine", _boom)
    rc = mod.main(["--ref", "a.wav", "--ref", "b.wav", "--tag", "t",
                   "--limit", "2", "--dry-run"])
    assert rc == 0 and not loaded
    plan = json.loads(capsys.readouterr().out)["plan"]
    assert plan["refs"] == ["a.wav", "b.wav"]
    assert len(plan["sents"]) == 2 and plan["sents"][0]["kind"] == "statement"
    assert len(plan["sents_sha256_16"]) == 16
    assert plan["device"] == "cuda" and plan["threads"] is None


def test_report_structure_and_metrics(tmp_path, stub_engine, capsys):
    mod = _load()
    rc = mod.main(["--ref", "refA.wav", "--tag", "r1", "--keep-priority",
                   "--out-dir", str(tmp_path)])
    assert rc == 0
    out_json = tmp_path / "eval_baseline_r1.json"
    assert out_json.is_file()
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["schema"] == 1 and report["tag"] == "r1"
    assert report["n_sents"] == 8 and len(report["sents_sha256_16"]) == 16
    conds = report["conditions"]
    assert set(conds) == {"refA"}
    rows = conds["refA"]["sents"]
    assert len(rows) == 8
    first = rows[0]["nonstream"]
    # 桩返回 1s 音频 → RTF = wall/1.0 (wall 取整有舍入差, 用近似断言)
    assert first["audio_s"] == 1.0
    assert first["rtf"] == pytest.approx(first["wall_s"], abs=0.005)
    assert first["secs"] == 0.75
    assert rows[0]["stream"]["ttfb_s"] is not None
    assert rows[0]["stream"]["chunks"] == 2
    # 汇总均值: SECS 全 0.75
    assert conds["refA"]["summary"]["secs_mean"] == 0.75
    assert conds["refA"]["summary"]["rtf_mean"] is not None
    assert conds["refA"]["summary"]["ttfb_mean_s"] is not None
    assert "peaks" in report
    assert report["warmup_s"] is not None  # 预热后再计量, 指标不含冷启动
    # wav 落盘 8 个非流式 + 引擎串行调用 (非流式 8 + 流式 8)
    assert len(list((tmp_path / "eval_baseline_wavs" / "r1").glob("*.wav"))) == 8
    out = capsys.readouterr().out
    assert out.count("句1/8") == 1 and "[eval] 报告" in out


def test_multiple_conditions_and_limit(tmp_path, stub_engine):
    mod = _load()
    rc = mod.main(["--ref", "male.wav", "--ref", "female.wav", "--tag", "ab",
                   "--limit", "3", "--keep-priority", "--out-dir", str(tmp_path)])
    assert rc == 0
    report = json.loads((tmp_path / "eval_baseline_ab.json").read_text(encoding="utf-8"))
    assert set(report["conditions"]) == {"male", "female"}
    assert all(len(c["sents"]) == 3 for c in report["conditions"].values())
    assert report["n_sents"] == 8  # 句集哈希仍按全集


def test_secs_error_is_tolerated(tmp_path, stub_engine, monkeypatch):
    mod = _load()

    def _boom(ref, test):
        raise RuntimeError("sv model missing")

    monkeypatch.setattr("adr.eval.speaker_sim.similarity", _boom)
    rc = mod.main(["--ref", "ref.wav", "--tag", "err", "--keep-priority",
                   "--skip-stream", "--out-dir", str(tmp_path)])
    assert rc == 0
    report = json.loads((tmp_path / "eval_baseline_err.json").read_text(encoding="utf-8"))
    row = report["conditions"]["ref"]["sents"][0]["nonstream"]
    assert row["secs"] is None and "sv model missing" in row["secs_error"]
    assert report["conditions"]["ref"]["summary"]["secs_mean"] is None


def test_gpu_info_and_peaks_shapes():
    mod = _load()
    info = mod.gpu_info()
    assert info is None or set(info) == {"name", "vram_gb", "cc"}
    peaks = mod.resource_peaks()
    assert set(peaks) == {"ram_peak_mb", "vram_peak_mb"}
    assert peaks["ram_peak_mb"] is None or peaks["ram_peak_mb"] > 0
