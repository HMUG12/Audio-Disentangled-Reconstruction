"""测试 adr.core.device 模块。"""

from adr.core import setup_device
from adr.core.device import VRAM_PRESETS, DeviceConfig


def test_setup_device_default():
    """setup_device 默认返回有效配置。"""
    cfg = setup_device(verbose=False)
    assert isinstance(cfg, DeviceConfig)
    assert cfg.device in ("cpu", "cuda", "mps")
    assert cfg.vram_preset in ("4gb", "6gb", "8gb", "12gb+", "default")


def test_force_preset_4gb():
    """强制 4GB 档位。"""
    cfg = setup_device(force_preset="4gb", verbose=False)
    assert cfg.vram_preset == "4gb"
    assert cfg.batch_size == VRAM_PRESETS["4gb"]["batch_size"]
    assert cfg.x_pad == 1


def test_force_preset_8gb():
    """强制 8GB 档位。"""
    cfg = setup_device(force_preset="8gb", verbose=False)
    assert cfg.vram_preset == "8gb"
    assert cfg.batch_size == VRAM_PRESETS["8gb"]["batch_size"]
    assert cfg.x_pad == 3


def test_force_preset_cpu_no_half():
    """CPU + 强制档位 → is_half 必须 False (批次28 复审 P6)。"""
    cfg = setup_device(device="cpu", force_preset="4gb", verbose=False)
    assert cfg.device == "cpu"
    assert cfg.is_half is False
    assert cfg.precision == VRAM_PRESETS["4gb"]["precision"]


def test_device_summary_format():
    """设备摘要格式正确 (含能力分级)。"""
    cfg = DeviceConfig(device="cpu", gpu_name="Test", gpu_vram_gb=8.0)
    summary = cfg.summary()
    assert "cpu" in summary
    assert "8.0 GB" in summary
    assert "受限" in summary          # 无 NVIDIA → CPU 推理可用/训练不支持
    assert "训练不支持" in cfg.capability


def test_device_capability_levels():
    """能力分级: cuda 全功能 / cpu 受限。"""
    assert "全功能" in DeviceConfig(device="cuda").capability
    assert "训练 + GPU 推理" in DeviceConfig(device="cuda").capability
    assert "训练不支持" in DeviceConfig(device="cpu").capability


def test_vram_presets_keys():
    """显存预设包含所有档位。"""
    for key in ["4gb", "6gb", "8gb", "12gb+"]:
        assert key in VRAM_PRESETS
        preset = VRAM_PRESETS[key]
        assert "x_pad" in preset
        assert "batch_size" in preset
        assert "precision" in preset


def test_wheel_support_range_p106_to_5090():
    """cu130 轮子 (sm_75/80/86/90/100/120) 对 P106→5090 的判定。"""
    from adr.core.device import wheel_support

    wheel = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]
    assert wheel_support((6, 1), wheel) == "unsupported"   # P106/P104, GTX 10 (Pascal)
    assert wheel_support((7, 0), wheel) == "unsupported"   # V100 (Volta)
    assert wheel_support((7, 5), wheel) == "native"        # RTX 20 / T4 (Turing)
    assert wheel_support((8, 6), wheel) == "native"        # RTX 30 / A2000 (Ampere)
    assert wheel_support((8, 9), wheel) == "compat"        # RTX 40 (借 sm_86 cubin)
    assert wheel_support((9, 0), wheel) == "native"        # H100
    assert wheel_support((12, 0), wheel) == "native"       # RTX 50 (Blackwell)


def test_wheel_support_legacy_wheel_covers_pascal():
    """cu126 轮子 (含 sm_60) 让 P106(sm_61) 走 minor 兼容。"""
    from adr.core.device import wheel_support

    legacy = ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]
    assert wheel_support((6, 1), legacy) == "compat"


def test_arch_table_and_precision_gates():
    """架构表覆盖 P106→5090; bf16/fp16 按算力收口。"""
    from adr.core.device import GPU_ARCHS, describe_arch, safe_precision

    assert describe_arch((6, 1))["name"] == "Pascal"
    assert describe_arch((7, 5))["name"] == "Turing"
    assert describe_arch((8, 6))["name"] == "Ampere"
    assert describe_arch((8, 9))["name"] == "Ada Lovelace"
    assert describe_arch((12, 0))["name"] == "Blackwell"
    assert describe_arch((13, 0))["name"] == "Blackwell"   # 未知新卡按主版本推断
    assert safe_precision("bf16", (6, 1)) == "fp16"
    assert safe_precision("bf16", (8, 6)) == "bf16"
    assert safe_precision("fp16", (5, 2)) == "fp32"
    assert (6, 1) in GPU_ARCHS and (12, 0) in GPU_ARCHS


def test_arch_tag_accepts_arch_specific_suffix():
    """新版轮子可能带 sm_90a / sm_120a 后缀, 解析时按主算力对账。"""
    from adr.core.device import _arch_cc, wheel_support

    assert _arch_cc("sm_90a") == (9, 0)
    assert _arch_cc("sm_120a") == (12, 0)
    assert _arch_cc("compute_90") == (9, 0)
    assert _arch_cc("sm_61") == (6, 1)
    assert wheel_support((9, 0), ["sm_90a", "compute_90"]) == "native"
    assert wheel_support((12, 0), ["sm_120a"]) == "native"


def test_maxwell_arch_table():
    """Maxwell 走 cu126 通道, 且不会被误标成 Pascal。"""
    from adr.core.device import describe_arch

    assert describe_arch((5, 2))["name"] == "Maxwell"
    assert describe_arch((5, 2))["channel"] == "cu126"
    assert describe_arch((6, 0))["name"] == "Maxwell"


def test_setup_device_cuda_fallback_when_unavailable(monkeypatch, caplog):
    """请求 cuda 但 torch.cuda.is_available()=False → warning + 回退 cpu (批次41b)。"""
    import logging

    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with caplog.at_level(logging.WARNING, logger="adr.device"):
        cfg = setup_device(device="cuda", verbose=False)
    assert cfg.device == "cpu"
    assert any("回退" in r.message for r in caplog.records)


def test_kernel_probe_failure_falls_back_to_cpu(monkeypatch):
    """驱动/架构表看似支持但 kernel 实测失败 → 必须回退 CPU (不得显示有卡运行崩溃)。"""
    import torch

    from adr.core import device as dev

    class _Props:
        major, minor, name, total_memory = 8, 6, "Fake GPU", 8 * 10**9

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_86"])
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index=0: _Props())
    monkeypatch.setattr(dev, "_kernel_probe",
                        lambda index=0: (False, "RuntimeError: no kernel image"))
    info = dev.probe_gpu_compat()
    assert info["usable"] is False
    assert "kernel" in info["reason"]
    assert dev.detect_device().device == "cpu"


def test_resolve_device_only_downgrades(monkeypatch):
    """旁路推理入口显式 cuda 请求: 不可调用时降级 cpu, 可用时原样返回。"""
    from adr.core import device as dev

    monkeypatch.setattr(dev, "cuda_callable", lambda: False)
    assert dev.resolve_device("cuda") == "cpu"
    assert dev.resolve_device("cuda:0") == "cpu"
    assert dev.resolve_device("cpu") == "cpu"
    monkeypatch.setattr(dev, "cuda_callable", lambda: True)
    assert dev.resolve_device("cuda:0") == "cuda:0"


def test_wheel_arch_list_survives_cuda_unavailable(monkeypatch):
    """is_available()=False 时 get_arch_list() 返回 [], 不能据此误判为 CPU 轮子。"""
    import torch

    from adr.core import device as dev

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch._C, "_cuda_getArchFlags",
                        lambda: "sm_50 sm_60 sm_61 sm_86", raising=False)
    assert dev._wheel_arch_list() == ["sm_50", "sm_60", "sm_61", "sm_86"]


def test_probe_cu126_old_driver_not_misreported_as_cpu_wheel(monkeypatch):
    """MX250 + cu126 GPU 包 + 驱动过旧 → 报驱动升级, 不得误报 CPU 轮子/换包。"""
    import torch

    from adr.core import device as dev

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.version, "cuda", "12.6")
    monkeypatch.setattr(torch, "__version__", "2.10.0+cu126")
    monkeypatch.setattr(
        dev, "_wheel_arch_list",
        lambda: ["sm_50", "sm_60", "sm_61", "sm_70", "sm_75", "sm_80",
                 "sm_86", "sm_90"])
    monkeypatch.setattr(dev, "_nvidia_smi_info", lambda index=0: {
        "name": "NVIDIA GeForce MX250", "cc": (6, 1),
        "vram_gb": 2.0, "driver": "445.87"})
    monkeypatch.setattr(dev, "_cuda_init_error_snippet",
                        lambda: "RuntimeError: driver too old")
    info = dev.probe_gpu_compat(with_driver=True)
    assert info["usable"] is False
    assert info["driver_issue"] is True
    assert "CPU 轮子" not in info["reason"]
    assert "560.76" in info["reason"]
    assert "驱动" in info["reason"]
    assert "无需重装 GPU 包" in info["reason"]
    # 老驱动机器只引导升级驱动: 给出 Pascal 最后分支 R580 指引与无法升级时的出口
    assert "R580" in info["reason"]
    assert "NVIDIA 官网" in info["reason"]
    assert "CPU 推理" in info["reason"]
    assert dev.min_driver_version("12.6") == "560.76"
    assert dev.min_driver_version("13.0") == "580"
    assert dev.min_driver_version("") == ""


def test_probe_genuine_cpu_wheel_still_reported(monkeypatch):
    """真正的 CPU 轮子 (torch.version.cuda=None) 仍准确提示换 GPU 包。"""
    import torch

    from adr.core import device as dev

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch, "__version__", "2.10.0+cpu")
    monkeypatch.setattr(dev, "_wheel_arch_list", lambda: [])
    monkeypatch.setattr(dev, "_nvidia_smi_info", lambda index=0: {
        "name": "NVIDIA GeForce MX250", "cc": (6, 1),
        "vram_gb": 2.0, "driver": "445.87"})
    info = dev.probe_gpu_compat(with_driver=True)
    assert info["driver_issue"] is False
    assert "CPU 轮子" in info["reason"]


def test_half_precision_gate_by_gpu_arch(monkeypatch):
    """cu126 的 Maxwell 5.x 无 fp16 算力 → 关闭半精度; Pascal/新卡保持可用。"""
    import torch

    from adr.models.gsv_engine import _half_supported_on_cuda

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index=0: (5, 2))
    assert _half_supported_on_cuda() is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index=0: (6, 1))
    assert _half_supported_on_cuda() is True
