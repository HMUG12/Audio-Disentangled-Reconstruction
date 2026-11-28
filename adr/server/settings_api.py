"""控制台全局设置 API (批次: 控制台全局设置后端)。

- GET    /api/adr/v1/settings  完整设置 + updated_at (文件 mtime, 无文件为 null)
- PUT    /api/adr/v1/settings  部分嵌套对象更新 (校验失败 400, detail 中文可读)
- DELETE /api/adr/v1/settings  恢复默认

鉴权沿用 APIKeyMiddleware / OriginGuardMiddleware, 不额外开白名单。
这些值只是控制台前端的默认值, 不改变 /api/adr/v1/tts 对未传参请求的行为。
"""
from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Request

from adr.core import settings_store
from adr.server.origin_guard import require_browser_safe

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/adr/v1", tags=["adr-settings"])


def _protect_export_on() -> bool:
    return bool(settings_store.get_settings()["security"]["protect_export"])


def _require_password_to_weaken(request: Request) -> None:
    """关闭「导出密码保护」属于下调防护等级, 必须验本机账号密码。

    require_browser_safe 只拦浏览器跨站请求, 对缺少 Sec-Fetch-Site 的客户端
    直接放行; 默认无 API Key 时, 不设这道门就等于任何人都能先关开关、再无密码
    导出含声纹权重的档案包。开启保护 (或保持关闭) 不受影响。
    """
    if not _protect_export_on():
        return
    from adr.server import local_account

    pwd = request.headers.get("x-adr-password", "")
    if not pwd:
        raise HTTPException(403, "关闭导出密码保护需要本机账号密码")
    if not local_account.verify_password(pwd):
        raise HTTPException(403, "本机账号密码不正确")
    logger.warning("导出密码保护已通过密码验证关闭")


def _body(settings: dict[str, Any]) -> dict[str, Any]:
    """设置 + schema_version + updated_at (mtime 在写盘之后现取)。"""
    settings.setdefault("schema_version", settings_store.SCHEMA_VERSION)
    settings["updated_at"] = settings_store.updated_at()
    return settings


@router.get("/settings", summary="控制台全局设置 (推理参数默认值)")
async def read_settings():
    return _body(settings_store.get_settings())


@router.put("/settings", summary="更新控制台全局设置 (部分嵌套对象)")
async def write_settings(request: Request,
                         payload: Any = Body(...),
                         _: None = Depends(require_browser_safe)):
    if not isinstance(payload, dict):
        raise HTTPException(400, "请求体必须是 JSON 对象")
    security = payload.get("security")
    if isinstance(security, dict) and security.get("protect_export") is False:
        _require_password_to_weaken(request)
    try:
        updated = settings_store.update_settings(payload)
    except ValueError as exc:
        raise HTTPException(400, f"设置校验失败: {exc}") from exc
    return _body(updated)


@router.delete("/settings", summary="恢复控制台全局默认设置")
async def reset_settings(request: Request,
                         _: None = Depends(require_browser_safe)):
    # 默认值是「关闭保护」, 恢复默认同样是一次降级
    _require_password_to_weaken(request)
    return _body(settings_store.reset_settings())
