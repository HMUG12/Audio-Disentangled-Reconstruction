"""M4-a 门禁: 模块清单 / catalog / doctor --modules / runtime.manifest / 数据目录。

对应 open/architecture/v1.3.2-plan.md §3 (M4-a) 与 runtime-and-module-spec.md。
"""
from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
GSV_COMMIT = "d523079fc05d9a8028d6085bffe4a2757c32abb6"
GEN_MANIFEST = REPO / "scripts" / "gen_runtime_manifest.py"
CHECK_RUNTIME = REPO / "scripts" / "check_runtime.py"
CHECK_REQUIREMENTS = REPO / "scripts" / "check_requirements.py"
TRAIN_SCRIPTS = ("gsv_finetune.py", "train_gate.py",
                 "smoke_train_opencpop.py", "rvc_train.py")


def _load_script(name: str, filename: str):
    p = REPO / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _load_gsv_bootstrap():
    p = REPO / "adr" / "models" / "gsv_bootstrap.py"
    spec = importlib.util.spec_from_file_location("_gsv_bootstrap_probe", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


# ===== modules.toml + doctor --modules =====

def test_modules_manifest_declares_required_and_optional():
    from adr.core import modules

    manifest = modules.load_modules_manifest()
    assert modules.validate_modules_manifest(manifest) == []
    required = set(modules.required_module_ids(manifest))
    assert {"server-api", "tts-core", "console"} <= required
    ids = set(modules.all_module_ids(manifest))
    assert {"train", "multilang", "rvc", "diffsinger"} <= ids
    for mod in manifest["modules"]:
        if not mod["required"]:
            assert mod["degrade"].strip()


def test_check_modules_report_required_ok(tmp_path):
    from adr.core import modules

    report = modules.check_modules(data_dir=tmp_path)
    assert report["modules_manifest_problems"] == []
    by_id = {m["id"]: m for m in report["modules"]}
    for mid in ("core", "server-api", "tts-core", "console"):
        assert by_id[mid]["status"] == "ok", by_id[mid]
    assert report["required_ok"] is True
    assert report["runtime_manifest"]["status"] == "absent"
    # 可选模块只能是 ok/degraded, 不能把必需项带崩
    for m in report["modules"]:
        if not m["required"]:
            assert m["status"] in ("ok", "degraded")
    text = modules.render_modules_report(report)
    assert "server-api" in text and "结果:" in text


def test_missing_required_package_fails(tmp_path):
    from adr.core import modules

    toml = tmp_path / "modules.toml"
    toml.write_text(
        'schema = 1\n\n[[modules]]\nid = "core"\nrequired = true\n'
        'packages = ["definitely_missing_pkg_for_m4a"]\npip = []\nassets = []\n'
        'degrade = "不可用"\n', encoding="utf-8")
    report = modules.check_modules(modules_path=toml, data_dir=tmp_path)
    assert report["required_ok"] is False
    m = report["modules"][0]
    assert m["status"] == "fail"
    assert "definitely_missing_pkg_for_m4a" in m["missing_packages"]
    assert "不可用" in modules.render_modules_report(report)


def test_optional_missing_package_degrades_not_fails(tmp_path):
    from adr.core import modules

    toml = tmp_path / "modules.toml"
    toml.write_text(
        'schema = 1\n\n'
        '[[modules]]\nid = "core"\nrequired = true\npackages = ["json"]\n'
        'pip = []\nassets = []\ndegrade = "核心"\n\n'
        '[[modules]]\nid = "extra"\nrequired = false\n'
        'packages = ["definitely_missing_opt_pkg"]\n'
        'pip = []\nassets = []\ndegrade = "可选功能不可用"\n', encoding="utf-8")
    report = modules.check_modules(modules_path=toml, data_dir=tmp_path)
    by_id = {m["id"]: m for m in report["modules"]}
    assert by_id["core"]["status"] == "ok"
    assert by_id["extra"]["status"] == "degraded"
    assert report["required_ok"] is True


def test_cli_doctor_modules_exit_codes(monkeypatch):
    from click.testing import CliRunner

    from adr import cli
    from adr.core import modules

    res = CliRunner().invoke(cli.main, ["doctor", "--modules"])
    assert res.exit_code == 0, res.output
    assert "模块清单自检" in res.output

    fake = {
        "modules": [{"id": "core", "required": True, "status": "fail",
                     "missing_packages": ["x"], "missing_assets": [],
                     "pending_bootstrap": [], "path_warnings": [],
                     "degrade": "不可用"}],
        "modules_manifest_problems": [],
        "required_ok": False,
        "runtime_manifest": {"path": "", "status": "absent", "problems": []},
        "data_layout": {"root": "", "models_exists": False,
                        "components_exists": False, "items": [], "error": ""},
    }
    monkeypatch.setattr(modules, "check_modules", lambda *a, **k: fake)
    res = CliRunner().invoke(cli.main, ["doctor", "--modules"])
    assert res.exit_code == 1
    assert "不可用" in res.output


# ===== catalog =====

def test_catalog_valid_and_matches_current_sources():
    from adr.core import catalog, device

    data = catalog.load_catalog()
    assert catalog.validate_catalog(data) == []

    # 加速积木通道与 device 探测表同源
    channels = {meta["channel"] for meta in device.GPU_ARCHS.values()}
    acc = {it["id"]: it for it in catalog.items("accelerator", data)}
    assert {f"gpu-{c}" for c in channels} <= set(acc)
    for gid in ("gpu-cu130", "gpu-cu126"):
        assert acc[gid]["gates"]["cuda_channel"] == gid.split("-")[1]
    # A 卡 / Intel / NPU 只预留位, 不宣称支持
    for rid in ("gpu-amd", "gpu-intel", "npu-generic"):
        assert acc[rid]["status"] == "reserved"
        assert acc[rid]["gates"]["verified"] is False

    # 模型条目与 gsv_bootstrap 现有清单同源 (sha256 / zip 名 / 三源 URL / 文件哈希)
    bs = _load_gsv_bootstrap()
    by_id = {it["id"]: it for it in catalog.items("model", data)}
    zip_map = {"pretrained": "gsv-pretrained", "g2pw": "g2pw"}
    for entry in bs._MANIFEST:
        it = by_id[zip_map[entry["key"]]]
        dl = it["download"]
        assert dl["sha256"] == entry["sha256"]
        assert dl["zip_name"] == entry["zip_name"]
        assert dl["urls"] == entry["urls"]
        if entry["key"] == "g2pw":  # 目录本身即 marker
            assert it["install"]["marker"] == ""
            assert it["install"]["legacy_path"].endswith(entry["marker"].name)
        else:
            assert it["install"]["marker"] == entry["marker"].name
    asr_map = {"whisper-medium": "asr-whisper-medium",
               "fun-asr-nano": "asr-fun-asr-nano",
               "fsmn-vad": "asr-fsmn-vad"}
    for entry in bs._ASR_MANIFEST:
        it = by_id[asr_map[entry["key"]]]
        assert it["download"]["files"] == entry["files"]
        assert it["download"]["urls"] == entry["urls"]


def test_catalog_validation_catches_drift():
    from adr.core import catalog

    data = catalog.load_catalog()
    bad = copy.deepcopy(data)
    bad["items"][0]["id"] = bad["items"][1]["id"]  # 重复 id
    bad["items"][1]["install"]["target"] = "C:/abs/path"  # 非规定目标
    bad["items"][5]["download"]["sha256"] = ""  # bootstrap 必须带哈希
    problems = catalog.validate_catalog(bad)
    assert any("重复" in p for p in problems)
    assert any("install.target" in p or "绝对路径" in p for p in problems)
    assert any("sha256" in p for p in problems)

    bad2 = copy.deepcopy(data)
    item = next(it for it in bad2["items"] if it["status"] == "bootstrap")
    item["download"]["sha256"] = "not-a-hash"
    assert any("sha256" in p for p in catalog.validate_catalog(bad2))


# ===== runtime.manifest.json =====

def _run_gen(profile: str, out: Path, variant: str | None = None):
    cmd = [sys.executable, str(GEN_MANIFEST), "--profile", profile,
           "--gsv-commit", GSV_COMMIT, "--out", str(out)]
    if variant:
        cmd += ["--torch-variant", variant]
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=120, check=False)


def test_gen_manifest_desktop_and_docker_deterministic(tmp_path):
    from adr.core import manifest as mf_mod
    from adr.core import modules

    expected = modules.required_module_ids()
    adr_ver = next(
        line.split('"')[1]
        for line in (REPO / "pyproject.toml").read_text(encoding="utf-8").splitlines()
        if line.startswith("version = ")
    )

    out1 = tmp_path / "cpu.json"
    out2 = tmp_path / "cpu2.json"
    assert _run_gen("desktop-cpu", out1).returncode == 0
    assert _run_gen("desktop-cpu", out2).returncode == 0
    assert out1.read_bytes() == out2.read_bytes()  # 可复现: 无时间戳/绝对路径

    data = json.loads(out1.read_text(encoding="utf-8"))
    assert mf_mod.validate_runtime_manifest(
        data, expected_modules=expected, adr_version=adr_ver) == []
    assert data["profile"] == "desktop-cpu"
    assert data["torch"]["variant"] == "cpu"
    assert data["modules"] == expected
    assert {a["name"] for a in data["assets"]} >= {"pretrained_models", "ffmpeg"}
    assert str(REPO) not in out1.read_text(encoding="utf-8")

    # GPU 通道与容器清单
    gpu = tmp_path / "gpu.json"
    assert _run_gen("desktop-gpu", gpu, variant="cu126").returncode == 0
    gdata = json.loads(gpu.read_text(encoding="utf-8"))
    assert gdata["torch"]["variant"] == "cu126"
    assert gdata["torch"]["version"].endswith("+cu126")

    dk = tmp_path / "docker.json"
    assert _run_gen("docker-cuda", dk, variant="cu130").returncode == 0
    ddata = json.loads(dk.read_text(encoding="utf-8"))
    assert ddata["profile"] == "docker-cuda"
    cr_mod = _load_script("_cr_m4", "check_requirements.py")
    assert ddata["requirements"][0]["pins"] == len(
        cr_mod.parse_pins((REPO / "docker" / "requirements-linux.txt")
                          .read_text(encoding="utf-8")))


def test_runtime_manifest_validation_rejects_bad_shapes(tmp_path):
    from adr.core import manifest as mf_mod

    out = tmp_path / "m.json"
    assert _run_gen("desktop-cpu", out).returncode == 0
    good = json.loads(out.read_text(encoding="utf-8"))

    missing_mod = copy.deepcopy(good)
    missing_mod["modules"] = ["server-api"]
    probs = mf_mod.validate_runtime_manifest(
        missing_mod, expected_modules=["server-api", "tts-core"])
    assert any("modules 与 adr/modules.toml" in p for p in probs)

    abs_path = copy.deepcopy(good)
    abs_path["assets"][0]["path"] = "C:/Users/Admin/secret"
    assert any("绝对路径" in p for p in mf_mod.validate_runtime_manifest(abs_path))

    stamped = copy.deepcopy(good)
    stamped["generated_at"] = "2026-12-28T00:00:00Z"
    assert any("未知字段" in p for p in mf_mod.validate_runtime_manifest(stamped))

    ver = mf_mod.validate_runtime_manifest(good, adr_version="9.9.9")
    assert any("adr_version" in p for p in ver)


def _make_runtime_skeleton(rt: Path) -> None:
    (rt / "configs").mkdir(parents=True)
    (rt / "configs" / "default.yaml").write_text("train: {}\n", encoding="utf-8")
    for res in ("corpora/cmudict", "taggers/averaged_perceptron_tagger_eng"):
        (rt / "python" / "nltk_data" / res).mkdir(parents=True, exist_ok=True)
    (rt / "scripts").mkdir()
    for s in TRAIN_SCRIPTS:
        (rt / "scripts" / s).write_text("# stub\n", encoding="utf-8")
    for exe in ("ffmpeg.exe", "ffprobe.exe"):
        (rt / "bin").mkdir(exist_ok=True)
        (rt / "bin" / exe).write_bytes(b"MZ stub")
    (rt / "redist").mkdir()
    (rt / "redist" / "vc_redist.x64.exe").write_bytes(b"MZ stub")


def _run_check_runtime(rt: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(CHECK_RUNTIME), "--runtime", str(rt)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=120, check=False,
    )


def test_check_runtime_manifest_check(tmp_path):
    rt = tmp_path / "rt"
    _make_runtime_skeleton(rt)
    # 缺失: 降级告警, 不阻断旧产物
    proc = _run_check_runtime(rt)
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-1500:]
    assert "runtime.manifest.json 缺失" in proc.stdout

    # 有效清单: 通过
    mf = tmp_path / "runtime.manifest.json"
    assert _run_gen("desktop-cpu", mf).returncode == 0
    good_bytes = mf.read_bytes()
    (rt / "runtime.manifest.json").write_bytes(good_bytes)
    proc = _run_check_runtime(rt)
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-1500:]

    # 模块集合漂移: FAIL
    bad = json.loads(good_bytes.decode("utf-8"))
    bad["modules"] = ["server-api"]
    (rt / "runtime.manifest.json").write_text(
        json.dumps(bad), encoding="utf-8")
    proc = _run_check_runtime(rt)
    assert proc.returncode == 1
    assert "runtime.manifest.json" in (proc.stdout + proc.stderr)


# ===== check_requirements 相等断言 + 模块归属 =====

def test_check_requirements_parity_and_assignment():
    cr = _load_script("_cr_m4b", "check_requirements.py")

    assert cr.check_pin_parity(
        {"numpy": "2.4.3", "uvicorn[standard]": "0.41.0"},
        {"numpy": "2.4.3", "uvicorn": "0.41.0", "g2pk2": "0.3.1"},
        set()) == []

    diff = cr.check_pin_parity({"numpy": "2.4.3"}, {"numpy": "2.5.0"}, set())
    assert diff and "numpy" in diff[0]
    # allowed_drift 登记后放行
    assert cr.check_pin_parity(
        {"numpy": "2.4.3"}, {"numpy": "2.5.0"}, {"numpy"}) == []

    only_docker = cr.check_pin_parity(
        {"numpy": "2.4.3"}, {"numpy": "2.4.3", "brand-new-pkg": "1.0"}, set())
    assert only_docker and "brand-new-pkg" in only_docker[0]

    manifest = cr._modules_manifest()
    assert manifest is not None
    declared = cr.parse_requirements_text(
        (REPO / "requirements.txt").read_text(encoding="utf-8"))
    desktop = cr._runtime_pins()
    container = cr.parse_pins(
        (REPO / "docker" / "requirements-linux.txt").read_text(encoding="utf-8"))
    assert cr.check_module_assignment(declared, desktop, container, manifest) == []
    assert cr.check_pin_parity(desktop, container, cr._allowed_drift()) == []

    # 未归属模块 / 未进钉版清单的新依赖必须被拦住
    bad_declared = dict(declared)
    bad_declared["new-unassigned-pkg"] = ">=1,<2"
    probs = cr.check_module_assignment(bad_declared, desktop, container, manifest)
    assert any("未在 adr/modules.toml 归属" in p for p in probs)
    assert any("未出现在任何发货钉版清单" in p for p in probs)


def test_check_requirements_script_passes():
    proc = subprocess.run(
        [sys.executable, str(CHECK_REQUIREMENTS)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=120, check=False,
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-1500:]
    assert "相等断言通过" in proc.stdout


# ===== 数据目录布局与旧数据识别 =====

def test_data_layout_ensure_and_scan_legacy(tmp_path):
    from adr.core import data_layout as lay

    data_dir = tmp_path / "data"
    paths = lay.ensure_layout(data_dir)
    assert paths["models"].is_dir() and paths["components"].is_dir()
    assert lay.model_dir("gsv-pretrained", data_dir) == paths["models"] / "gsv-pretrained"
    assert lay.component_dir("gpu-cu130", "1.0.0", data_dir) == \
        paths["components"] / "gpu-cu130" / "1.0.0"

    repo = tmp_path / "repo"
    # 旧位置: 底模 + G2PW 就绪, ASR 缺失
    pre = repo / "third_party/gpt_sovits/GPT_SoVITS/pretrained_models"
    (pre / "sv").mkdir(parents=True)
    (repo / "third_party/gpt_sovits/GPT_SoVITS/text/G2PWModel").mkdir(parents=True)
    # 旧 GPU 树 (cu126) + 安装目录 (cu130)
    gpu126 = repo / "build/runtime-gpu-cu126"
    gpu126.mkdir(parents=True)
    (gpu126 / "BUILD_VARIANT.txt").write_text("gpu-cu126\n", encoding="utf-8")
    (gpu126 / "CUDA_CHANNEL.txt").write_text("cu126\n", encoding="utf-8")
    (repo / "BUILD_VARIANT.txt").write_text("gpu-cu130\n", encoding="utf-8")
    # 数据目录已有模型: g2pw
    new_g2pw = data_dir / "models" / "g2pw"
    new_g2pw.mkdir(parents=True)

    items = {(it["kind"], it["id"]): it
             for it in lay.scan_legacy(repo_root=repo, data_dir=data_dir)}
    assert items[("model", "gsv-pretrained")]["state"] == "legacy"
    assert items[("model", "g2pw")]["state"] == "ready"
    assert items[("model", "g2pw")]["source"] == "data-dir"
    assert items[("model", "asr-whisper-medium")]["state"] == "missing"
    assert items[("accelerator", "gpu-cu126")]["state"] == "legacy"
    assert items[("accelerator", "gpu-cu130")]["state"] == "legacy"
    assert items[("accelerator", "gpu-cu126")]["source"] == "legacy-gpu-tree"


@pytest.mark.parametrize("missing", ["uvicorn[standard]"])
def test_bare_name_strips_extras(missing):
    cr = _load_script("_cr_m4c", "check_requirements.py")
    assert cr._bare_name(missing) == "uvicorn"
