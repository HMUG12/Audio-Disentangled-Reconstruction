"""M4-b 门禁: 独立双栈组件引导 / 离线积木包 / 安装与卸载 / 旧 GPU 树登记复用 / 安装器接线。"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
STACK_PATH = REPO / "adr" / "_runtime_stack.py"
BUILD_COMPONENT = REPO / "scripts" / "build_component.py"
LEGACY_HELPER = REPO / "scripts" / "installer" / "register_legacy_gpu.py"
INSTALLER_ISS = REPO / "scripts" / "installer" / "installer.iss"
BUILD_RUNTIME = REPO / "scripts" / "build_runtime.ps1"
BUILD_INSTALLER = REPO / "scripts" / "build_installer.ps1"


def _load_stack():
    spec = importlib.util.spec_from_file_location("_m4b_runtime_stack", STACK_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _load_builder():
    spec = importlib.util.spec_from_file_location("_m4b_build_component", BUILD_COMPONENT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _make_gpu_runtime(rt: Path, variant: str | None = "gpu",
                      channel: str | None = "cu130") -> Path:
    """最小 GPU runtime 骨架 (真实布局: python/Lib/site-packages/torch...)."""
    rt.mkdir(parents=True, exist_ok=True)
    if variant is not None:
        (rt / "BUILD_VARIANT.txt").write_text(variant + "\n", encoding="utf-8")
    if channel is not None:
        (rt / "CUDA_CHANNEL.txt").write_text(channel + "\n", encoding="utf-8")
    sp = rt / "python" / "Lib" / "site-packages"
    (sp / "torch" / "lib").mkdir(parents=True)
    (sp / "torch" / "__init__.py").write_text("# fake torch\n", encoding="utf-8")
    (sp / "torch" / "probe_mod.py").write_text("VALUE = 'from-component'\n",
                                               encoding="utf-8")
    (sp / "torch" / "lib" / "cudart64_13.dll").write_bytes(b"MZ fake dll")
    (sp / "torchaudio").mkdir()
    (sp / "torchaudio" / "__init__.py").write_text("# fake torchaudio\n", encoding="utf-8")
    (sp / "torchgen").mkdir()
    (sp / "torchgen" / "__init__.py").write_text("", encoding="utf-8")
    (sp / "torch-2.10.0+cu130.dist-info").mkdir()
    (sp / "torch-2.10.0+cu130.dist-info" / "METADATA").write_text("Name: torch\n",
                                                                 encoding="utf-8")
    # 与基础包共享的普通依赖不应进 GPU 积木
    (sp / "gradio").mkdir()
    (sp / "gradio" / "__init__.py").write_text("", encoding="utf-8")
    return rt


def _build_package(tmp_path: Path, name: str = "pkg") -> tuple[Path, dict]:
    rt = _make_gpu_runtime(tmp_path / f"rt-{name}")
    out = tmp_path / "components" / f"gpu-cu130-1.0.0-{name}.adrcomp"
    builder = _load_builder()
    rec = builder.build_component(rt, "gpu-cu130", "1.0.0", out)
    return out, rec


def test_data_dir_env_matches_config(monkeypatch, tmp_path):
    stack = _load_stack()
    monkeypatch.setenv("ADR_DATA_DIR", str(tmp_path / "data"))
    assert stack.data_dir() == tmp_path / "data"
    from adr.core import config
    assert stack.data_dir() == config.adr_data_dir()


def test_build_component_deterministic_and_metadata(tmp_path):
    out1, rec = _build_package(tmp_path, "a")
    out2 = tmp_path / "components" / "gpu-cu130-1.0.0-b.adrcomp"
    builder = _load_builder()
    builder.build_component(tmp_path / "rt-a", "gpu-cu130", "1.0.0", out2)

    # 可复现: 同输入重复构建字节一致
    assert hashlib.sha256(out1.read_bytes()).hexdigest() == rec["sha256"]
    assert out1.read_bytes() == out2.read_bytes()

    with zipfile.ZipFile(out1) as zf:
        names = zf.namelist()
        assert names[0] == "component.json"
        assert "site-packages/torch/__init__.py" in names
        assert "site-packages/torch/lib/cudart64_13.dll" in names
        assert "site-packages/torchaudio/__init__.py" in names
        assert "site-packages/gradio/__init__.py" not in names
        assert all(i.date_time == (1980, 1, 1, 0, 0, 0) for i in zf.infolist())
        meta = json.loads(zf.read("component.json").decode("utf-8"))

    catalog = json.loads((REPO / "adr" / "catalog.json").read_text(encoding="utf-8"))
    item = next(it for it in catalog["items"] if it["id"] == "gpu-cu130")
    assert meta["id"] == item["id"] and meta["kind"] == "accelerator"
    assert meta["title"] == item["title"] and meta["provider"] == item["provider"]
    assert meta["gates"] == item["gates"]
    assert meta["torch_variant"] == "cu130"
    assert meta["site_packages"] == "site-packages"
    assert "site-packages/torch/lib" in meta["dll_dirs"]

    meta_file = out1.with_name(out1.stem + ".meta.json")
    side = json.loads(meta_file.read_text(encoding="utf-8"))
    assert side["sha256"] == rec["sha256"] and side["size"] == out1.stat().st_size
    assert side["download"]["sha256"] == rec["sha256"]

    proc = subprocess.run(
        [sys.executable, str(BUILD_COMPONENT), "--runtime", str(tmp_path / "rt-a"),
         "--id", "gpu-amd", "--out", str(tmp_path / "x.adrcomp")],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=120, check=False)
    assert proc.returncode != 0  # reserved 预留位不可打包


def test_install_activate_apply_and_fallback(tmp_path):
    stack = _load_stack()
    data = tmp_path / "data"
    pkg, rec = _build_package(tmp_path)
    sha = rec["sha256"]

    # 外层哈希不符: 拒绝且无残留
    with pytest.raises(stack.ComponentError):
        stack.install_local_package(pkg, base=data, expected_sha256="0" * 64)
    comp_dir = data / "components"
    assert not any(p.name.startswith(".staging-") for p in comp_dir.iterdir()) \
        if comp_dir.is_dir() else True

    rec = stack.install_local_package(pkg, base=data, expected_sha256=sha)
    assert rec["id"] == "gpu-cu130" and rec["version"] == "1.0.0"
    assert Path(rec["path"]).is_dir()
    assert (Path(rec["path"]) / "install.json").is_file()
    listed = stack.list_components(data)
    assert [(c["id"], c["version"]) for c in listed] == [("gpu-cu130", "1.0.0")]

    # 重复安装同名同版本: 拒绝
    with pytest.raises(stack.ComponentError):
        stack.install_local_package(pkg, base=data)

    # 未激活 → CPU 保底
    r = stack.resolve_active(data)
    assert r["enabled"] is False and r["reason"] == "no-active"

    stack.activate_component("gpu-cu130", "1.0.0", data)
    r = stack.resolve_active(data)
    assert r["enabled"] is True and r["id"] == "gpu-cu130"
    assert r["site_packages"].endswith(os.path.join("site-packages"))
    assert any(d.endswith(os.path.join("torch", "lib")) for d in r["dll_dirs"])

    # 进程内 apply: site-packages 进 sys.path 首位, DLL 目录进 PATH
    old_path = os.environ.get("PATH", "")
    stack._APPLIED.clear()
    try:
        info = stack.apply_active_stack(data)
        assert info["applied"] is True
        assert sys.path[0] == r["site_packages"]
        assert r["dll_dirs"][0] in os.environ["PATH"].split(os.pathsep)
        # 幂等
        assert stack.apply_active_stack(data)["applied"] is True
    finally:
        while r["site_packages"] in sys.path:
            sys.path.remove(r["site_packages"])
        for d in r["dll_dirs"]:
            if d in os.environ["PATH"].split(os.pathsep):
                parts = [p for p in os.environ["PATH"].split(os.pathsep) if p != d]
                os.environ["PATH"] = os.pathsep.join(parts)
        os.environ["PATH"] = old_path
        stack._APPLIED.clear()

    # 子进程实测: 仅加载 _runtime_stack (不拉 torch), apply 后能 import 组件内模块
    code = (
        "import importlib.util, os, sys\n"
        f"spec = importlib.util.spec_from_file_location('st', r'{STACK_PATH}')\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        f"info = m.apply_active_stack(r'{data}')\n"
        "import torch.probe_mod as p\n"
        "assert info['applied'] and p.VALUE == 'from-component'\n"
        "assert sys.path[0] == info['site_packages']\n"
        "print('APPLY_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=120, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "APPLY_OK" in proc.stdout

    # 停用 → 回 CPU
    assert stack.deactivate_component(data) is True
    assert stack.resolve_active(data)["enabled"] is False

    # 激活记录指向不存在的组件 → 自动回退 CPU (不抛)
    active_file = data / "components" / "active.json"
    active_file.write_text(json.dumps({"schema": 1, "kind": "accelerator",
                                       "id": "gpu-cu999", "version": "1.0.0"}),
                           encoding="utf-8")
    r = stack.resolve_active(data)
    assert r["enabled"] is False and "component-missing" in r["reason"]
    active_file.write_text("{not json", encoding="utf-8")
    assert stack.resolve_active(data)["reason"] == "invalid-active-json"

    # 卸载激活中的组件 → active 清空 + 目录移除
    stack.activate_component("gpu-cu130", "1.0.0", data)
    assert stack.uninstall_component("gpu-cu130", "1.0.0", data) is True
    assert stack.get_active(data) is None
    assert stack.uninstall_component("gpu-cu130", "1.0.0", data) is False


def test_install_rejects_zip_traversal(tmp_path):
    stack = _load_stack()
    data = tmp_path / "data"
    bad = tmp_path / "evil.adrcomp"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("component.json", json.dumps({
            "schema": 1, "id": "gpu-cu130", "kind": "accelerator",
            "title": "t", "version": "9.9.9", "provider": "official",
            "site_packages": "site-packages", "dll_dirs": []}))
        zf.writestr("../escape.txt", "x")
    with pytest.raises(stack.ComponentError):
        stack.install_local_package(bad, base=data)
    assert not (tmp_path / "escape.txt").exists()
    comp = data / "components"
    assert not any(p.name.startswith(".staging-") for p in comp.iterdir()) \
        if comp.is_dir() else True


def test_register_legacy_gpu_move_activate_and_helper(tmp_path):
    stack = _load_stack()
    data = tmp_path / "data"
    rt = _make_gpu_runtime(tmp_path / "old-gpu", variant="gpu-cu126",
                           channel="cu126")
    info = stack.register_legacy_gpu(rt, base=data)
    assert info["registered"] is True and info["already"] is False
    assert info["id"] == "gpu-cu126" and info["version"] == stack.LEGACY_VERSION
    assert not (rt / "python").exists(), "旧 python 树必须已移走"
    cdir = data / "components" / "gpu-cu126" / stack.LEGACY_VERSION
    assert (cdir / "python" / "Lib" / "site-packages" / "torch").is_dir()
    assert json.loads((cdir / "component.json").read_text(encoding="utf-8"))["torch_variant"] == "cu126"
    r = stack.resolve_active(data)
    assert r["enabled"] is True and r["id"] == "gpu-cu126"
    assert r["site_packages"].endswith(os.path.join("python", "Lib", "site-packages"))

    # 幂等 (旧 python 已被移走, 再调仍识别为已登记)
    again = stack.register_legacy_gpu(rt, base=data)
    assert again["registered"] is True and again["already"] is True
    assert stack.resolve_active(data)["enabled"] is True

    # 旧 CPU 包不登记
    cpu_rt = _make_gpu_runtime(tmp_path / "old-cpu", variant="cpu", channel=None)
    res = stack.register_legacy_gpu(cpu_rt, base=data)
    assert res["registered"] is False and res["reason"] == "not-gpu"

    # 安装器辅助脚本端到端 (子进程, 独立数据目录)
    rt2 = _make_gpu_runtime(tmp_path / "old-gpu2", variant="gpu", channel=None)
    data2 = tmp_path / "data2"
    proc = subprocess.run(
        [sys.executable, str(LEGACY_HELPER), "--runtime", str(rt2),
         "--stack", str(STACK_PATH), "--data-dir", str(data2)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=120, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "已登记" in proc.stdout
    assert (data2 / "components" / "gpu-cu130" / stack.LEGACY_VERSION
            / "python" / "Lib" / "site-packages" / "torch").is_dir()
    assert not (rt2 / "python").exists()
    act = json.loads((data2 / "components" / "active.json").read_text(encoding="utf-8"))
    assert act["id"] == "gpu-cu130"


def test_adr_init_applies_stack_before_torch_and_public_api():
    src = (REPO / "adr" / "__init__.py").read_text(encoding="utf-8")
    assert "apply_active_stack" in src
    assert src.index("apply_active_stack") < src.index("from adr.core import REGISTRY")

    from adr.core import components
    for name in ("install_local_package", "register_legacy_gpu", "resolve_active",
                 "apply_active_stack", "activate_component", "uninstall_component"):
        assert hasattr(components, name)


def test_installer_and_build_scripts_wire_m4b():
    iss = INSTALLER_ISS.read_text(encoding="utf-8")
    assert "doctor --modules" in iss
    assert "RunPostInstallSelfCheck" in iss and "ssPostInstall" in iss
    assert "RegisterLegacyGpuIfNeeded" in iss and "ssInstall" in iss
    assert "register_legacy_gpu.py" in iss and "dontcopy" in iss
    assert "_runtime_stack.py" in iss
    assert "CurStepChanged" in iss
    # 唯一基础包文案 + 保留旧变体判定口径 (cpu 与旧 CPU 包标记一致)
    assert "#define VariantName \"cpu\"" in iss
    assert "基础版" in iss and "积木" in iss

    rt_ps1 = BUILD_RUNTIME.read_text(encoding="utf-8")
    assert "build_component.py" in rt_ps1
    assert "gpu-$CudaChannel" in rt_ps1

    inst_ps1 = BUILD_INSTALLER.read_text(encoding="utf-8")
    assert "唯一" in inst_ps1 and "基础" in inst_ps1
    assert "-LegacyGpu" in inst_ps1  # 旧三包回退分支保留
