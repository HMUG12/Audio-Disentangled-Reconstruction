"""设备管理 + 显存自适应 (RVC 范式)。

核心思想: 根据用户显存自动调整关键参数,
2G / 3G / 4G / 6G / 8G / 12G+ 档位, 用户无需关心细节。
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass
from typing import Literal, Optional

import torch


# ===== RVC 范式: 显存档位参数 =====
# 参考 RVC configs/config.py 的设计
VRAM_PRESETS = {
    # MX150/MX250/MX350 等 2GB 笔记本卡: 只求能跑, 参数压到最低
    "2gb": {
        "x_pad": 1,
        "x_query": 4,
        "x_center": 24,
        "x_max": 28,
        "batch_size": 1,
        "max_mel_frames": 320,
        "precision": "fp16",
        "use_gradient_checkpointing": True,
        "use_flash_attn": False,
    },
    # MX450/MX550 等 3GB 卡
    "3gb": {
        "x_pad": 1,
        "x_query": 4,
        "x_center": 28,
        "x_max": 32,
        "batch_size": 1,
        "max_mel_frames": 384,
        "precision": "fp16",
        "use_gradient_checkpointing": True,
        "use_flash_attn": False,
    },
    "4gb": {
        "x_pad": 1,
        "x_query": 5,
        "x_center": 30,
        "x_max": 32,
        "batch_size": 1,
        "max_mel_frames": 512,
        "precision": "fp16",
        "use_gradient_checkpointing": True,
        "use_flash_attn": False,
    },
    "6gb": {
        "x_pad": 2,
        "x_query": 8,
        "x_center": 50,
        "x_max": 55,
        "batch_size": 2,
        "max_mel_frames": 800,
        "precision": "fp16",
        "use_gradient_checkpointing": True,
        "use_flash_attn": False,
    },
    "8gb": {
        "x_pad": 3,
        "x_query": 10,
        "x_center": 60,
        "x_max": 65,
        "batch_size": 4,
        "max_mel_frames": 1500,
        "precision": "fp16",
        "use_gradient_checkpointing": True,
        "use_flash_attn": True,
    },
    "12gb+": {
        "x_pad": 3,
        "x_query": 10,
        "x_center": 60,
        "x_max": 70,
        "batch_size": 8,
        "max_mel_frames": 2000,
        "precision": "bf16",
        "use_gradient_checkpointing": False,
        "use_flash_attn": True,
    },
}


# ===== GPU 架构适配 (P106 … RTX 5090) =====
# PyTorch 轮子只编进部分算力的 SASS。卡不在其中时 torch.cuda.is_available()
# 仍为 True (驱动层面可见), 但第一个 kernel 就报
# "no kernel image is available for execution on the device" —— 必须在建
# DeviceConfig 前探测并回退 CPU。下表只描述「卡」的能力与所需轮子, 实际
# 支持情况一律与 torch.cuda.get_arch_list() 对账, 不假设某个轮子含某个架构。
GPU_ARCHS: dict[tuple[int, int], dict] = {
    # Maxwell (5.x/6.0): 仅 cu126 旧卡通道覆盖; 5.x 的 fp16 不可用
    (5, 0): {"name": "Maxwell", "cards": "GTX 750 / 850M",
             "channel": "cu126", "torch_range": "2.6 ~ 2.10",
             "bf16": False, "fp16": False, "flash_attn": False},
    (5, 2): {"name": "Maxwell", "cards": "GTX 900 系 / GTX 750 Ti",
             "channel": "cu126", "torch_range": "2.6 ~ 2.10",
             "bf16": False, "fp16": False, "flash_attn": False},
    (6, 0): {"name": "Maxwell", "cards": "GTX 750 Ti / Titan X (Maxwell)",
             "channel": "cu126", "torch_range": "2.6 ~ 2.10",
             "bf16": False, "fp16": True, "flash_attn": False},
    # Pascal: P106/P104/P102 (矿卡系) 与 GTX 10 系同为 sm_61
    (6, 1): {"name": "Pascal", "cards": "P106/P104/P102, GTX 10 系, MX150/MX250/MX350, Titan Xp",
             "channel": "cu126", "torch_range": "2.6 ~ 2.10",
             "bf16": False, "fp16": True, "flash_attn": False},
    (7, 0): {"name": "Volta", "cards": "V100 / Titan V",
             "channel": "cu126", "torch_range": "2.6 ~ 2.10",
             "bf16": False, "fp16": True, "flash_attn": False},
    (7, 5): {"name": "Turing", "cards": "RTX 20 系 / GTX 16 系 / T4 / MX450 / MX550",
             "channel": "cu130", "torch_range": "2.1 ~ 2.10",
             "bf16": False, "fp16": True, "flash_attn": False},
    (8, 0): {"name": "Ampere", "cards": "A100 / A30 / RTX 30 系",
             "channel": "cu130", "torch_range": "2.1 ~ 2.10",
             "bf16": True, "fp16": True, "flash_attn": True},
    (8, 6): {"name": "Ampere", "cards": "RTX 30 系 / A10 / A2000",
             "channel": "cu130", "torch_range": "2.1 ~ 2.10",
             "bf16": True, "fp16": True, "flash_attn": True},
    (8, 7): {"name": "Ampere", "cards": "Jetson Orin",
             "channel": "cu130", "torch_range": "2.1 ~ 2.10",
             "bf16": True, "fp16": True, "flash_attn": True},
    (8, 9): {"name": "Ada Lovelace", "cards": "RTX 40 系 / L40",
             "channel": "cu130", "torch_range": "2.1 ~ 2.10",
             "bf16": True, "fp16": True, "flash_attn": True},
    (9, 0): {"name": "Hopper", "cards": "H100 / H200",
             "channel": "cu130", "torch_range": "2.4 ~ 2.10",
             "bf16": True, "fp16": True, "flash_attn": True},
    (10, 0): {"name": "Blackwell", "cards": "B200 / GB200",
              "channel": "cu130", "torch_range": "2.7 ~ 2.10",
              "bf16": True, "fp16": True, "flash_attn": True},
    (12, 0): {"name": "Blackwell", "cards": "RTX 50 系 (5090/5080/5070)",
              "channel": "cu130", "torch_range": "2.7 ~ 2.10",
              "bf16": True, "fp16": True, "flash_attn": True},
}

# 允许架构限定后缀 (sm_90a / sm_120a): 新版轮子会带 'a' 变体, 解析时按主算力对账
_ARCH_TAG = re.compile(r"^(sm|compute)_(\d+)(?:a|f)?$")


@dataclass
class DeviceConfig:
    """设备配置。"""
    device: str = "cpu"              # cpu / cuda / mps
    gpu_name: str = ""
    gpu_vram_gb: float = 0.0
    vram_preset: str = "default"     # 2gb/3gb/4gb/6gb/8gb/12gb+/default
    is_half: bool = False            # FP16
    precision: Literal["fp32", "fp16", "bf16"] = "fp32"

    # RVC 范式: buffer 大小
    x_pad: int = 3
    x_query: int = 10
    x_center: int = 60
    x_max: int = 65

    # 训练参数
    batch_size: int = 4
    max_mel_frames: int = 1500

    # 优化
    use_gradient_checkpointing: bool = True
    use_flash_attn: bool = False

    # GPU 兼容性 (探测结果: 与 torch 轮子编译架构对账后的结论)
    gpu_compute: str = ""            # 算力, 如 "8.6"
    gpu_arch: str = ""               # 架构, 如 Pascal / Ampere / Blackwell
    gpu_support: str = ""            # native / compat / ptx / unsupported / cpu
    gpu_reason: str = ""             # 存在但不可调用时的原因 (回退 CPU 说明)

    @property
    def is_cuda(self) -> bool:
        return self.device.startswith("cuda")

    @property
    def is_mps(self) -> bool:
        return self.device == "mps"

    @property
    def vram_str(self) -> str:
        if self.gpu_vram_gb >= 1:
            return f"{self.gpu_vram_gb:.1f} GB"
        return "N/A (CPU)"

    @property
    def capability(self) -> str:
        """功能分级 (AMD/Intel/MPS 用户的明确预期)。"""
        if self.is_cuda:
            tag = f" {self.gpu_arch} sm_{self.gpu_compute}" if self.gpu_arch else ""
            return f"全功能 (NVIDIA CUDA{tag}: 训练 + GPU 推理)"
        if self.is_mps:
            return "实验性 (Apple MPS: 推理未验证, 训练不支持)"
        if self.gpu_support == "unsupported" and self.gpu_arch:
            return (f"受限 (检测到 {self.gpu_arch} sm_{self.gpu_compute}, "
                    "但当前 torch 轮子不含该算力: 已回退 CPU, 训练不支持)")
        return "受限 (无 NVIDIA GPU: CPU 推理+声纹门禁可用, 训练不支持)"

    def summary(self) -> str:
        """人类可读的设备摘要。"""
        lines = [
            f"  Device      : {self.device}",
            f"  GPU         : {self.gpu_name or 'N/A'}",
            f"  VRAM        : {self.vram_str}",
            f"  Compute     : sm_{self.gpu_compute} ({self.gpu_arch})"
            if self.gpu_arch else "  Compute     : N/A",
            f"  GPU support : {self.gpu_support or 'N/A'}",
            f"  Capability  : {self.capability}",
            f"  Preset      : {self.vram_preset}",
            f"  Precision   : {self.precision}",
            f"  Batch size  : {self.batch_size}",
            f"  Max frames  : {self.max_mel_frames}",
            f"  FlashAttn   : {self.use_flash_attn}",
            f"  GradCkpt    : {self.use_gradient_checkpointing}",
        ]
        if self.gpu_reason:
            lines.append(f"  Note        : {self.gpu_reason}")
        return "\n".join(lines)


def _arch_cc(tag: str) -> Optional[tuple[int, int]]:
    """sm_86 / sm_120 → (major, minor)。"""
    m = _ARCH_TAG.match(str(tag).strip().lower())
    if not m:
        return None
    d = m.group(2)
    return (int(d[:-1]), int(d[-1])) if len(d) >= 2 else (int(d), 0)


def describe_arch(cc: tuple[int, int]) -> dict:
    """算力 → 架构 / 推荐轮子 / 精度能力 (未知算力按主版本就近推断)。"""
    if cc in GPU_ARCHS:
        return GPU_ARCHS[cc]
    major = cc[0]
    if major >= 10:
        return GPU_ARCHS[(10, 0)]
    if major == 9:
        return GPU_ARCHS[(9, 0)]
    if major == 8:
        return GPU_ARCHS[(8, 9)] if cc[1] >= 9 else GPU_ARCHS[(8, 6)]
    if major == 7:
        return GPU_ARCHS[(7, 5)] if cc[1] >= 5 else GPU_ARCHS[(7, 0)]
    if major == 6:
        return GPU_ARCHS[(6, 1)] if cc[1] >= 1 else GPU_ARCHS[(6, 0)]
    if major == 5:
        return GPU_ARCHS[(5, 2)] if cc[1] >= 2 else GPU_ARCHS[(5, 0)]
    return GPU_ARCHS[(5, 0)]


def wheel_support(cc: tuple[int, int], arch_list) -> str:
    """当前轮子对该算力的支持级别: native / compat / ptx / unsupported。

    - native: 轮子里有同算力 SASS
    - compat: 有同主版本更低算力的 SASS (cubin 向后兼容, 如 sm_86 → sm_89)
    - ptx  : 有 PTX, 驱动可 JIT 到该算力
    """
    sass: set[tuple[int, int]] = set()
    ptx: set[tuple[int, int]] = set()
    for tag in arch_list or []:
        v = _arch_cc(tag)
        if not v:
            continue
        (ptx if str(tag).strip().lower().startswith("compute") else sass).add(v)
    if cc in sass:
        return "native"
    if any(major == cc[0] and minor <= cc[1] for major, minor in sass):
        return "compat"
    if any(cc >= v for v in ptx):
        return "ptx"
    return "unsupported"


def _nvidia_smi_info(index: int = 0) -> dict:
    """torch 看不到 CUDA 时从驱动侧取卡信息 (nvidia-smi 缺失/超时 → 空)。"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {}
    try:
        kw = {}
        if os.name == "nt":
            kw["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
        r = subprocess.run(
            [exe, "-i", str(index),
             "--query-gpu=name,compute_cap,memory.total,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, **kw)
        rows = (r.stdout or "").strip().splitlines()
        if not rows:
            return {}
        parts = [p.strip() for p in rows[0].split(",")]
        cc = None
        if len(parts) > 1 and parts[1].count(".") == 1:
            a, b = parts[1].split(".")
            cc = (int(a), int(b))
        return {
            "name": parts[0],
            "cc": cc,
            # nvidia-smi 的 memory.total 是 MiB → 十进制 GB (与 torch 口径一致)
            "vram_gb": float(parts[2]) * 1048576 / 1e9
            if len(parts) > 2 and parts[2] else 0.0,
            "driver": parts[3] if len(parts) > 3 else "",
        }
    except Exception:
        return {}


def probe_gpu_compat(index: int = 0, with_driver: bool = False) -> dict:
    """检查「这张卡 + 当前 torch 轮子」能否真正执行 CUDA kernel。

    P106 → RTX 5090 的适配结论都从这里出: 驱动可见 ≠ 可调用, Pascal(sm_61)
    配 CUDA 12.8+ 轮子就是典型 (轮子已不含 sm_61 的 SASS)。
    """
    try:
        arch_list = [str(a) for a in torch.cuda.get_arch_list()]
    except Exception:
        arch_list = []
    info = {
        "available": False, "usable": False, "support": "unsupported",
        "driver_issue": False, "name": "", "cc": None, "arch": "",
        "vram_gb": 0.0, "driver": "", "arch_list": arch_list,
        "torch": getattr(torch, "__version__", "?"),
        "cuda": torch.version.cuda or "",
        "channel": "", "torch_range": "", "bf16": False, "fp16": False,
        "flash_attn": False, "reason": "",
    }
    cc = None
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(index)
            cc = (int(props.major), int(props.minor))
            info.update({
                "available": True,
                "name": str(props.name),
                "vram_gb": getattr(props, "total_memory",
                                   getattr(props, "total_mem", 0)) / 1e9,
            })
        except Exception as e:
            info["reason"] = f"读取显卡属性失败: {e}"
    if cc is None and with_driver:
        smi = _nvidia_smi_info(index)
        if smi:
            info["name"] = smi.get("name", "")
            info["driver"] = smi.get("driver", "")
            info["vram_gb"] = smi.get("vram_gb", 0.0)
            cc = smi.get("cc")
    if cc is None:
        info["support"] = "cpu"
        info["fp16"] = True
        info["reason"] = info["reason"] or "未检测到可用的 NVIDIA GPU"
        return info

    info["cc"] = f"{cc[0]}.{cc[1]}"
    meta = describe_arch(cc)
    info.update({
        "arch": meta["name"], "channel": meta["channel"],
        "torch_range": meta["torch_range"], "bf16": meta["bf16"],
        "fp16": meta["fp16"], "flash_attn": meta["flash_attn"],
    })
    wheel_ok = wheel_support(cc, arch_list)
    info["support"] = wheel_ok if torch.cuda.is_available() else "unsupported"
    info["usable"] = info["support"] in ("native", "compat", "ptx")
    if info["usable"]:
        return info

    sms = ", ".join(sorted(a for a in arch_list if a.startswith("sm_"))) or "无"
    if not arch_list:
        why = f"当前 torch {info['torch']} 是 CPU 轮子, 未编译任何 CUDA 架构"
    elif wheel_ok != "unsupported" and not info["available"]:
        info["driver_issue"] = True
        why = (f"{info['name']} 本身在轮子支持范围内, 但 torch CUDA 初始化失败 "
               f"(驱动 {info['driver'] or '?'} 过旧或不可用)")
    else:
        why = (f"{info['name']} 算力 sm_{cc[0]}{cc[1]} ({meta['name']}) 不在当前轮子"
               f"编译架构内 (torch {info['torch']} / CUDA {info['cuda']}: {sms})")
    info["reason"] = (f"{why}; 该卡需 CUDA {meta['channel']} 轮子 "
                      f"(torch {meta['torch_range']}), 当前回退 CPU (可继续 CPU 推理)")
    if "MX" in str(info.get("name") or "").upper():
        info["reason"] += ("（MX 系列：Pascal 版 MX150/250/350 需安装 cu126 旧卡 "
                           "GPU 包；Turing 版 MX450/550 可直接用当前 GPU 包）")
    info["bf16"] = False
    info["flash_attn"] = False
    return info


_CALLABLE_LOCK = threading.Lock()
_CALLABLE_CACHE: dict[int, bool] = {}


def cuda_callable() -> bool:
    """当前轮子能否真正执行 kernel (探测异常时保守回退 is_available)。

    结果按进程缓存: 设备/轮子在进程生命周期内不变, 而本函数在 /system/stats
    每秒轮询、每次合成初始化里都会调用, 重复探测会白耗 CPU。
    先看 ``is_available()``: 驱动/CUDA 明确不可用时立即返回 (不读缓存),
    保证 CPU 包、驱动掉线以及测试里的 monkeypatch 仍按实时状态走。
    """
    try:
        if not torch.cuda.is_available():
            return False
        with _CALLABLE_LOCK:
            hit = _CALLABLE_CACHE.get(0)
        if hit is None:
            hit = bool(probe_gpu_compat().get("usable"))
            with _CALLABLE_LOCK:
                _CALLABLE_CACHE[0] = hit
        return hit
    except Exception:
        try:
            return bool(torch.cuda.is_available())
        except Exception:
            return False


def _arch_list() -> list[str]:
    try:
        return [str(a) for a in torch.cuda.get_arch_list()]
    except Exception:
        return []


def _device_row(idx: int, name: str, cc: Optional[tuple[int, int]],
                vram_gb: float, arch_list: list[str]) -> dict:
    meta = describe_arch(cc) if cc else {}
    support = "unsupported"
    if cc:
        try:
            support = wheel_support(cc, arch_list)
        except Exception:
            support = "unsupported"
    return {
        "index": idx,
        "name": name or f"GPU {idx}",
        "vram_gb": round(float(vram_gb or 0), 1),
        "cc": f"{cc[0]}.{cc[1]}" if cc else "",
        "arch": meta.get("name", ""),
        "support": support,
        "reason": "",
    }


def _list_devices_from_smi(arch_list: list[str]) -> list[dict]:
    """nvidia-smi 枚举: 物理序号, 不受 CUDA_VISIBLE_DEVICES 过滤。"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    out: list[dict] = []
    try:
        kw = {}
        if os.name == "nt":
            kw["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
        r = subprocess.run(
            [exe, "--query-gpu=index,name,compute_cap,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, **kw)
        for line in (r.stdout or "").strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            try:
                idx = int(parts[0])
            except ValueError:
                continue
            cc = None
            if len(parts) > 2 and parts[2].count(".") == 1:
                try:
                    a, b = parts[2].split(".")
                    cc = (int(a), int(b))
                except ValueError:
                    cc = None
            # memory.total 单位 MiB → 十进制 GB (与 torch total_memory/1e9 一致)
            vram = 0.0
            if len(parts) > 3 and parts[3]:
                try:
                    vram = float(parts[3]) * 1048576 / 1e9
                except ValueError:
                    vram = 0.0
            out.append(_device_row(idx, parts[1], cc, vram, arch_list))
    except Exception:
        pass
    return out


def _list_devices_from_torch() -> list[dict]:
    """torch 枚举兜底 (nvidia-smi 缺失时); 序号是 CUDA_VISIBLE_DEVICES 过滤后的逻辑序号。"""
    out: list[dict] = []
    if not torch.cuda.is_available():
        return out
    try:
        n = torch.cuda.device_count()
    except Exception:
        return out
    for i in range(n):
        try:
            info = probe_gpu_compat(i, with_driver=True)
        except Exception:
            continue
        out.append({
            "index": i,
            "name": info.get("name") or f"GPU {i}",
            "vram_gb": round(float(info.get("vram_gb") or 0), 1),
            "cc": info.get("cc") or "",
            "arch": info.get("arch") or "",
            "support": info.get("support") or "",
            "reason": info.get("reason") or "",
        })
    return out


def list_cuda_devices() -> list[dict]:
    """列出本机 NVIDIA 显卡 (供设置页选择)。

    优先走 nvidia-smi: 它返回**物理序号**, 不受引擎进程的 CUDA_VISIBLE_DEVICES
    过滤 — 否则用户在设置里选完 1 号卡后, 引擎只看得到 1 号卡, 下拉列表会丢掉
    其余卡, 再也切不回去。nvidia-smi 不可用时退回 torch 枚举。
    支持级别只取决于「算力 + 当前轮子架构」, 不需要 CUDA 初始化。
    """
    arch_list = _arch_list()
    out = _list_devices_from_smi(arch_list)
    if out:
        return out
    return _list_devices_from_torch()


def _cc_of(info: dict) -> Optional[tuple[int, int]]:
    """probe 结果里的 "8.6" → (8, 6)。"""
    txt = str(info.get("cc") or "")
    if txt.count(".") != 1:
        return None
    try:
        a, b = txt.split(".")
        return (int(a), int(b))
    except ValueError:
        return None


def safe_precision(precision: str, cc: Optional[tuple[int, int]]) -> str:
    """按算力降级精度: bf16 需 Ampere(8.0+), fp16 需 Maxwell 之后 (6.0+)。"""
    if precision == "bf16" and (cc is None or cc < (8, 0)):
        return "fp16"
    if precision == "fp16" and cc is not None and cc < (6, 0):
        return "fp32"
    return precision


def detect_device() -> DeviceConfig:
    """自动检测设备 + 显存档位。

    可用性以「轮子是否含该卡算力」为准: P106 等 Pascal 配 CUDA 12.8+ 轮子时
    torch.cuda.is_available() 仍为 True, 但第一个 kernel 就报 "no kernel image",
    必须提前回退 CPU (原因写入 gpu_reason, 供 doctor/日志展示)。
    """
    compat = probe_gpu_compat()
    cc = _cc_of(compat)
    if compat["usable"]:
        device = "cuda"
        gpu_name = compat["name"]
        gpu_vram_gb = float(compat["vram_gb"] or 0)
    else:
        device = ""
        gpu_name = compat["name"] if cc else ""
        gpu_vram_gb = float(compat["vram_gb"] or 0) if cc else 0.0
        if cc:
            try:
                from adr.core.logging import get_logger
                get_logger("adr.device").warning("[gpu] %s", compat["reason"])
            except Exception:
                pass
    if not device:
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
            gpu_name = "Apple Silicon"
            gpu_vram_gb = 0.0  # MPS 共享内存
        else:
            device = "cpu"

    # 根据显存选 preset (CPU 兜底时不吃 GPU 显存档位)
    preset_vram = gpu_vram_gb if device == "cuda" else 0.0
    if preset_vram >= 12:
        preset = "12gb+"
    elif preset_vram >= 8:
        preset = "8gb"
    elif preset_vram >= 6:
        preset = "6gb"
    elif preset_vram >= 4:
        preset = "4gb"
    elif preset_vram >= 3:
        preset = "3gb"
    else:
        # MX150/MX250/MX350 等 2GB 卡（或显存读取偏低）统一走最省档
        preset = "2gb"

    # 应用 preset (bf16/flash-attn 再按算力收口)
    preset_params = VRAM_PRESETS.get(preset, VRAM_PRESETS["8gb"])
    precision = safe_precision(preset_params["precision"], cc)
    is_half = precision in ("fp16", "bf16") and device != "cpu"
    flash = (bool(preset_params["use_flash_attn"]) and device == "cuda"
             and cc is not None and cc >= (8, 0))

    return DeviceConfig(
        device=device,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        vram_preset=preset,
        is_half=is_half,
        precision=precision,
        x_pad=preset_params["x_pad"],
        x_query=preset_params["x_query"],
        x_center=preset_params["x_center"],
        x_max=preset_params["x_max"],
        batch_size=preset_params["batch_size"],
        max_mel_frames=preset_params["max_mel_frames"],
        use_gradient_checkpointing=preset_params["use_gradient_checkpointing"],
        use_flash_attn=flash,
        gpu_compute=compat["cc"] or "",
        gpu_arch=compat["arch"] or "",
        gpu_support=("cpu" if not cc else compat["support"]),
        gpu_reason=compat["reason"] if cc and not compat["usable"] else "",
    )


def setup_device(
    device: Optional[str] = None,
    force_preset: Optional[str] = None,
    verbose: bool = True,
) -> DeviceConfig:
    """设置设备并打印信息。

    Args:
        device: 强制指定 ("cpu"/"cuda"/"mps"),None 则自动检测
        force_preset: 强制指定显存档 ("4gb"/"6gb"/"8gb"/"12gb+")
        verbose: 是否打印信息
    """
    cfg = detect_device()

    if device is not None:
        if device.startswith("cuda") and not cuda_callable():
            # 批次41b: 请求 CUDA 但不可用时不再静默, 明确告警并回退 CPU
            from adr.core.logging import get_logger

            _why = probe_gpu_compat().get("reason") or "CUDA 不可用"
            get_logger("adr.device").warning(
                f"请求设备 '{device}', 但当前 torch 轮子无法调用 CUDA "
                f"({_why}), 已回退到 CPU")
            cfg.device = "cpu"
        else:
            cfg.device = device

    if force_preset is not None:
        if force_preset in VRAM_PRESETS:
            params = VRAM_PRESETS[force_preset]
            cfg.vram_preset = force_preset
            cfg.x_pad = params["x_pad"]
            cfg.x_query = params["x_query"]
            cfg.x_center = params["x_center"]
            cfg.x_max = params["x_max"]
            cfg.batch_size = params["batch_size"]
            cfg.max_mel_frames = params["max_mel_frames"]
            # 档位精度按算力收口: Pascal/Volta 无 bf16, 强制 bf16 会直接报错
            cc = _cc_of({"cc": cfg.gpu_compute})
            cfg.precision = safe_precision(params["precision"], cc)
            # CPU 不吃半精度 (批次28 复审 P6, 对齐 detect_device 的守卫)
            cfg.is_half = cfg.precision in ("fp16", "bf16") and cfg.device != "cpu"
            cfg.use_gradient_checkpointing = params["use_gradient_checkpointing"]
            cfg.use_flash_attn = (bool(params["use_flash_attn"]) and cfg.is_cuda
                                  and cc is not None and cc >= (8, 0))

    # 设置 PyTorch 后端
    if cfg.is_cuda:
        cc = _cc_of({"cc": cfg.gpu_compute})
        if cc is None or cc >= (8, 0):
            # TF32 仅 Ampere(8.0)+ 有效, 旧卡开着无害但会误导排障
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        torch.cuda.set_per_process_memory_fraction(0.9)  # 预留 10% 给系统

    # 缓存
    get_device._cache = cfg

    if verbose:
        from adr.core.logging import get_logger

        log = get_logger("adr.device")
        log.info(f"Device detected:\n{cfg.summary()}")

    return cfg


def get_device() -> DeviceConfig:
    """获取当前设备配置 (lazy setup)。"""
    if not hasattr(get_device, "_cache"):
        setup_device(verbose=False)
    return get_device._cache


def empty_cache() -> None:
    """清理显存 (RVC 范式)。"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()



