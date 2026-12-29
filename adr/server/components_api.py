"""控制台积木管理 API (M4-c)。

只读接口返回 catalog × 本地安装状态 × 硬件推荐；副作用接口统一走
``require_browser_safe``。下载/安装由独立 worker 执行，服务端只负责进度、
取消、超时与结果回收，不阻塞合成事件循环。
"""
from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from adr.core import component_manager
from adr.core import plugins as plugin_manager
from adr.server.origin_guard import require_browser_safe

logger = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[2]
WORKER = REPO / "adr" / "core" / "component_worker.py"
MAX_COMPONENT_UPLOAD_BYTES = 6 * 1024 ** 3

router = APIRouter(prefix="/api/adr/v1", tags=["adr-components"])

_job_lock = threading.Lock()
_job: dict = {
    "state": "idle", "phase": "", "component_id": "", "title": "",
    "version": "", "proc": None, "run_id": 0, "percent": None,
    "speed_mbps": None, "eta_sec": None, "downloaded_mb": None,
    "total_mb": None, "exit_code": None, "started_at": 0.0,
    "logs": deque(maxlen=200), "result": None, "cleanup_path": "",
}


def _console():
    from adr.server import console
    return console


def _job_snapshot() -> dict:
    with _job_lock:
        return {
            "state": _job["state"], "phase": _job["phase"],
            "component_id": _job["component_id"], "title": _job["title"],
            "version": _job["version"], "percent": _job["percent"],
            "speed_mbps": _job["speed_mbps"], "eta_sec": _job["eta_sec"],
            "downloaded_mb": _job["downloaded_mb"], "total_mb": _job["total_mb"],
            "exit_code": _job["exit_code"], "result": _job["result"],
            "elapsed_sec": (round(time.time() - _job["started_at"], 1)
                            if _job["state"] in ("downloading", "installing") else None),
            "log_tail": list(_job["logs"])[-30:],
        }


def _mine_locked(run_id: int) -> bool:
    return _job["run_id"] == run_id


def _reader(proc: subprocess.Popen, run_id: int) -> None:
    rc = None
    result = None
    try:
        for raw in proc.stdout:
            line = raw.rstrip()
            if not line:
                continue
            if line.startswith("[component-result] "):
                try:
                    result = json.loads(line.split(" ", 1)[1])
                except ValueError:
                    logger.warning("积木 worker 返回了无效 JSON")
                continue
            with _job_lock:
                if not _mine_locked(run_id):
                    continue
                _job["logs"].append(line)
                _job.update(_console()._dl_parse_progress(line))
                if line.startswith("[component]"):
                    _job["phase"] = "installing"
                    _job["state"] = "installing"
        rc = proc.wait()
    except Exception:
        logger.warning("积木 worker 日志读取异常", exc_info=True)
        try:
            rc = proc.wait(timeout=5)
        except Exception:
            rc = None
    with _job_lock:
        cleanup = _job["cleanup_path"]
        if not _mine_locked(run_id):
            return
        _job["exit_code"] = rc
        _job["proc"] = None
        if _job["state"] in ("downloading", "installing"):
            _job["state"] = "done" if rc == 0 else "failed"
            _job["phase"] = "done" if rc == 0 else "failed"
            if rc == 0:
                _job["percent"] = 100
                _job["result"] = result
            elif result is None:
                _job["result"] = None
    if cleanup:
        try:
            Path(cleanup).unlink(missing_ok=True)
        except OSError:
            pass


def _watchdog(proc: subprocess.Popen, run_id: int) -> None:
    timeout = _console().MODEL_DL_TIMEOUT
    try:
        proc.wait(timeout=timeout)
        return
    except subprocess.TimeoutExpired:
        pass
    except Exception:
        return
    with _job_lock:
        if _job["state"] not in ("downloading", "installing") or not _mine_locked(run_id):
            return
        _job["state"] = "failed"
        _job["phase"] = "failed"
        _job["exit_code"] = -1
        _job["logs"].append(f"积木任务超过 {timeout:.0f}s 未完成，已自动中止")
    _console()._kill_tree(proc)


def _start_worker(args: list[str], *, component_id: str, title: str,
                  version: str, cleanup_path: str = "") -> dict:
    with _job_lock:
        if _job["state"] in ("downloading", "installing"):
            raise HTTPException(409, "已有积木下载/安装任务在进行")
        cmd = [sys.executable, "-u", str(WORKER), *args]
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", cwd=str(REPO),
                bufsize=1, env=_console()._child_env(), start_new_session=True)
        except Exception as exc:
            raise HTTPException(500, f"积木 worker 启动失败: {exc}") from exc
        run_id = _job["run_id"] + 1
        _job.update(state="downloading" if "--item" in args else "installing",
                    phase="download" if "--item" in args else "install",
                    component_id=component_id, title=title, version=version,
                    proc=proc, run_id=run_id, percent=None, speed_mbps=None,
                    eta_sec=None, downloaded_mb=None, total_mb=None,
                    exit_code=None, started_at=time.time(), result=None,
                    cleanup_path=cleanup_path)
        _job["logs"].clear()
    threading.Thread(target=_reader, args=(proc, run_id), daemon=True,
                     name="adr-component-reader").start()
    threading.Thread(target=_watchdog, args=(proc, run_id), daemon=True,
                     name="adr-component-watchdog").start()
    return _job_snapshot()


def _download_threads() -> int:
    try:
        from adr.core import settings_store
        return int(settings_store.get_settings()["download"]["threads"])
    except Exception:
        return 4


def _degraded_modules() -> list[dict]:
    """可选模块缺失只返回降级说明，不让界面触碰 ImportError。"""
    try:
        from adr.core import modules
        report = modules.check_modules()
        return [{"id": m["id"], "degrade": m["degrade"],
                 "missing_packages": m["missing_packages"],
                 "missing_assets": m["missing_assets"]}
                for m in report["modules"]
                if not m["required"] and m["status"] == "degraded"]
    except Exception as exc:
        logger.warning("可选模块状态探测失败: %s", exc)
        return []


@router.get("/components", summary="积木列表、当前栈与 GPU 推荐")
async def components_status():
    report, degraded = await asyncio.gather(
        asyncio.to_thread(component_manager.status_report),
        asyncio.to_thread(_degraded_modules),
    )
    report["degraded_modules"] = degraded
    report["job"] = _job_snapshot()
    return report


@router.get("/components/job", summary="当前积木下载/安装进度")
async def components_job():
    return _job_snapshot()


class ComponentInstallReq(BaseModel):
    activate: bool = True
    allow_unknown: bool = False


@router.post("/components/{component_id}/install", summary="下载并安装 catalog 积木")
async def components_install(component_id: str, body: ComponentInstallReq | None = None,
                             _: None = Depends(require_browser_safe)):
    from adr.core import catalog
    item = catalog.get_item(component_id)
    if item is None:
        raise HTTPException(404, f"未知积木: {component_id}")
    with _job_lock:
        if _job["state"] in ("downloading", "installing"):
            raise HTTPException(409, "已有积木下载/安装任务在进行")
    body = body or ComponentInstallReq()
    download = item.get("download") or {}
    if item.get("status") != "available" or download.get("type") != "component" \
            or not download.get("sha256"):
        raise HTTPException(400, f"积木尚未发布下载: {component_id} ({item.get('status')})")
    installed = component_manager._stack().list_components()
    existing = next((r for r in installed if r.get("id") == component_id
                     and r.get("version") == item.get("version")), None)
    if existing:
        if existing.get("kind") == "plugin":
            if body.activate:
                try:
                    await asyncio.to_thread(plugin_manager.enable_plugin,
                                            component_id, str(item["version"]))
                except component_manager._stack().ComponentError as exc:
                    raise HTTPException(400, str(exc)) from exc
                return {"state": "already", "id": component_id, "enabled": True,
                        "restart_required": False}
            return {"state": "already", "id": component_id, "restart_required": False}
        if body.activate:
            try:
                resolved = await asyncio.to_thread(
                    component_manager.activate_with_rollback, component_id,
                    str(item["version"]))
            except component_manager._stack().ComponentError as exc:
                raise HTTPException(400, str(exc)) from exc
            return {"state": "already", "id": component_id, "resolved": resolved,
                    "restart_required": True}
        return {"state": "already", "id": component_id, "restart_required": False}
    args = ["--item", component_id, "--threads", str(_download_threads())]
    if body.activate:
        args.append("--activate")
    if body.allow_unknown:
        args.append("--allow-unknown")
    return _start_worker(args, component_id=component_id,
                         title=str(item.get("title") or component_id),
                         version=str(item.get("version") or ""))


class ComponentActivateReq(BaseModel):
    version: str = ""


@router.post("/components/{component_id}/activate", summary="启用已安装积木")
async def components_activate(component_id: str, body: ComponentActivateReq | None = None,
                              _: None = Depends(require_browser_safe)):
    version = (body.version if body else "")
    installed = [r for r in component_manager._stack().list_components()
                 if r.get("id") == component_id]
    if not version:
        from adr.core import catalog
        item = catalog.get_item(component_id)
        if item and str(item.get("version")) in {str(r.get("version")) for r in installed}:
            version = str(item["version"])
        elif installed:
            version = str(installed[-1].get("version"))
    if not version:
        raise HTTPException(404, f"积木未安装: {component_id}")
    if version not in {str(r.get("version")) for r in installed}:
        raise HTTPException(404, f"积木未安装: {component_id} {version}")
    try:
        resolved = await asyncio.to_thread(
            component_manager.activate_with_rollback, component_id, version)
    except component_manager._stack().ComponentError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"state": "active", "resolved": resolved, "restart_required": True}


@router.post("/components/{component_id}/deactivate", summary="停用加速积木并回 CPU")
async def components_deactivate(component_id: str,
                                _: None = Depends(require_browser_safe)):
    active = component_manager._stack().get_active() or {}
    if active.get("id") != component_id:
        raise HTTPException(409, "该积木不是当前激活项")
    component_manager._stack().deactivate_component()
    return {"state": "cpu", "resolved": component_manager._stack().resolve_active(),
            "restart_required": True}


@router.delete("/components/{component_id}/{version}", summary="卸载积木并自动回退")
async def components_uninstall(component_id: str, version: str,
                               _: None = Depends(require_browser_safe)):
    with _job_lock:
        if _job["state"] in ("downloading", "installing") \
                and _job["component_id"] == component_id:
            raise HTTPException(409, "该积木正在下载/安装，请先取消或等待完成")
    try:
        result = await asyncio.to_thread(
            component_manager.uninstall, component_id, version)
    except component_manager._stack().ComponentError as exc:
        raise HTTPException(404, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(409, f"积木文件正被占用，请重启应用后再卸载: {exc}") from exc
    return result


@router.post("/components/job/cancel", summary="取消积木下载/安装")
async def components_cancel(_: None = Depends(require_browser_safe)):
    with _job_lock:
        proc = _job["proc"]
        if _job["state"] not in ("downloading", "installing") or proc is None:
            return {"state": _job["state"]}
        _job["state"] = "cancelled"
        _job["phase"] = "cancelled"
        _job["logs"].append("用户取消积木任务，下载分块已保留供续传")
    _console()._kill_tree(proc)
    return {"state": "cancelled"}


@router.post("/components/import", summary="导入本地 .adrcomp 离线积木")
async def components_import(file: UploadFile = File(...),
                            activate: bool = Form(True),
                            allow_unknown: bool = Form(False),
                            _: None = Depends(require_browser_safe)):
    filename = Path(file.filename or "").name
    if not filename.lower().endswith(".adrcomp"):
        raise HTTPException(415, "只接受 .adrcomp 离线积木包")
    with _job_lock:
        if _job["state"] in ("downloading", "installing"):
            raise HTTPException(409, "已有积木下载/安装任务在进行")
    root = component_manager._stack().data_dir() / "downloads" / "incoming"
    root.mkdir(parents=True, exist_ok=True)
    dest = root / f"{uuid.uuid4().hex}.adrcomp"
    total = 0
    try:
        with open(dest, "wb") as out:
            while True:
                chunk = await file.read(1 << 20)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_COMPONENT_UPLOAD_BYTES:
                    raise HTTPException(413, "离线积木包超过 6GB 上限")
                out.write(chunk)
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    if total <= 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, "上传文件为空")
    try:
        meta = await asyncio.to_thread(component_manager.inspect_package, dest)
        if meta.get("kind") == "plugin":
            await asyncio.to_thread(plugin_manager.inspect_plugin_package, dest)
    except component_manager._stack().ComponentError as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, str(exc)) from exc
    args = ["--package", str(dest)]
    if activate:
        args.append("--activate")
    if allow_unknown:
        args.append("--allow-unknown")
    try:
        return _start_worker(args, component_id=str(meta.get("id") or ""),
                             title=str(meta.get("title") or filename),
                             version=str(meta.get("version") or ""),
                             cleanup_path=str(dest))
    except Exception:
        dest.unlink(missing_ok=True)
        raise


class PluginToggleReq(BaseModel):
    version: str = ""


@router.get("/plugins", summary="插件列表（内置官方样例 + 本地已安装）与声明式资源")
async def plugins_status():
    return {"schema": 1,
            "plugins": await asyncio.to_thread(plugin_manager.list_plugins)}


@router.post("/plugins/{plugin_id}/enable", summary="启用本地声明式插件")
async def plugins_enable(plugin_id: str, body: PluginToggleReq | None = None,
                         _: None = Depends(require_browser_safe)):
    version = body.version if body else ""
    views = await asyncio.to_thread(plugin_manager.list_plugins)
    matches = [p for p in views if p.get("id") == plugin_id
               and (not version or p.get("version") == version)]
    if not matches:
        raise HTTPException(404, f"插件未安装: {plugin_id}" + (f" {version}" if version else ""))
    view = max(matches, key=lambda p: str(p.get("version") or ""))
    if view.get("read_only"):
        raise HTTPException(400, "内置样例插件默认启用，无需重复启用")
    try:
        await asyncio.to_thread(plugin_manager.enable_plugin,
                                plugin_id, str(view["version"]))
    except component_manager._stack().ComponentError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"schema": 1, "id": plugin_id, "version": view["version"],
            "enabled": True, "plugins": await asyncio.to_thread(plugin_manager.list_plugins)}


@router.post("/plugins/{plugin_id}/disable", summary="停用本地声明式插件")
async def plugins_disable(plugin_id: str, body: PluginToggleReq | None = None,
                          _: None = Depends(require_browser_safe)):
    version = body.version if body else ""
    views = await asyncio.to_thread(plugin_manager.list_plugins)
    matches = [p for p in views if p.get("id") == plugin_id
               and (not version or p.get("version") == version)]
    if not matches:
        raise HTTPException(404, f"插件不存在: {plugin_id}")
    view = max(matches, key=lambda p: str(p.get("version") or ""))
    if view.get("read_only"):
        raise HTTPException(400, "内置样例插件默认启用，不可停用")
    try:
        await asyncio.to_thread(plugin_manager.disable_plugin,
                                plugin_id, str(view["version"]))
    except component_manager._stack().ComponentError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"schema": 1, "id": plugin_id, "version": view["version"],
            "enabled": False, "plugins": await asyncio.to_thread(plugin_manager.list_plugins)}


def stop_background_proc() -> None:
    """服务退出回收当前 worker；由 console.stop_background_procs 调用。"""
    with _job_lock:
        proc = _job["proc"]
    try:
        _console()._stop_proc(proc)
    except Exception:
        logger.warning("退出回收积木 worker 失败", exc_info=True)
