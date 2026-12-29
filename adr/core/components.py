"""积木/组件管理公开入口 (M4-b)。

实现位于 :mod:`adr._runtime_stack` — 那个模块纯标准库、不 import torch,
供 ``adr/__init__.py`` 在 import torch 之前直接加载, 以及构建/安装脚本按
文件路径加载。这里只是对应用层 (server / 后续 M4-c 积木管理界面) 的统一
导入出口, 避免直接依赖私有模块名。
"""
from __future__ import annotations

from adr._runtime_stack import (
    COMPONENT_META,
    INSTALL_META,
    LEGACY_VERSION,
    ComponentError,
    activate_component,
    apply_active_stack,
    component_dir,
    data_dir,
    deactivate_component,
    get_active,
    install_local_package,
    layout_paths,
    legacy_gpu_id,
    list_components,
    register_legacy_gpu,
    resolve_active,
    uninstall_component,
)

__all__ = [
    "COMPONENT_META",
    "INSTALL_META",
    "LEGACY_VERSION",
    "ComponentError",
    "activate_component",
    "apply_active_stack",
    "component_dir",
    "data_dir",
    "deactivate_component",
    "get_active",
    "install_local_package",
    "layout_paths",
    "legacy_gpu_id",
    "list_components",
    "register_legacy_gpu",
    "resolve_active",
    "uninstall_component",
]
