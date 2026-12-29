"""ADR — Audio Disentangled Reconstruction.

低资源快速克隆训练框架。目标:让 8GB 显存用户也能在 5 分钟内
克隆出高质量声音,无需高端 GPU。

主要入口:
    >>> import adr
    >>> adr.clone(ref_audio="ref.wav", text="你好世界", output="out.wav")

或者命令行:
    $ adr clone --ref ref.wav --text "你好世界" --output out.wav
    $ adr train --config configs/vram_6gb.yaml
    $ adr infer --ref ref.wav --text "你好世界"
    $ adr export --format gguf
"""

from __future__ import annotations

__version__ = "1.3.2-Preview"
__author__ = "ADR Team"
__license__ = "AGPL-3.0-only"

# M4-b: 先于任何 import torch, 把已启用的 GPU 加速积木 (独立 torch 栈) 挂到
# sys.path / DLL 搜索路径最前; 未启用/损坏/任何异常都静默回退基础 CPU 栈。
try:
    from adr._runtime_stack import apply_active_stack as _apply_active_stack

    _apply_active_stack()
except Exception:  # noqa: BLE001 - 引导失败绝不能阻止 import (CPU 栈保底)
    pass

# 触发插件注册 (各子模块 @register 装饰器在此执行)
# 只要用户 import adr,所有内置插件即可被 REGISTRY 检索到
from adr.core import REGISTRY  # noqa: F401

# Backbones
from adr.models import sovits  # noqa: F401
from adr.models import content_encoder  # noqa: F401
from adr.models import timbre_encoder  # noqa: F401

# Vocoders
from adr.vocoder import bigvgan  # noqa: F401


def get_version() -> str:
    """返回框架版本号 (对外 API: 供外部集成方探测版本, 内部不依赖)。"""
    return __version__
