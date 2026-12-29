"""批次14: 控制台后端 — 系统状态 / 声音克隆训练 / 模型管理 / 静态控制台页。

服务对象 (由 register_pages 挂载到服务根):
- /        index.html  浏览器直达索引
- /pro     pro.html    专业控制台 (深色数据可视化, 全参数)
- /easy    easy.html   新手控制台 (向导式, 零参数)
- /call    call.html   调用控制台 (局域网 API 调试, 批次26 补记)


训练链路与 gsv_finetune.py 完全同构:
    python -u scripts/gsv_finetune.py <audio> --exp <name> --s2-epochs <N>
         --batch-size 4|1 --skip-s1 [--max-clip-sec 10] [--bind-voice <v>]
  + 可选质量门禁 scripts/train_gate.py (CPU 打分, sim>=0.80 写 STOP 早停)
  曲线: output/train_gate_<exp>.jsonl (kind=zero_shot 基线 + epoch 打分)
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from adr.core.naming import sanitize_exp_name
from adr.server.exceptions import ProfileNameInvalid
from adr.server.origin_guard import require_browser_safe
from adr.server.pathsafe import is_safe_name, resolve_within

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).parent / "static"
OUTPUT_DIR = REPO / "output"
UPLOAD_DIR = OUTPUT_DIR / "uploads"
# F11: 训练进程登记 — sidecar 崩溃后由下一进程据此回收孤儿训练
TRAIN_PID_FILE = OUTPUT_DIR / "train.pid"
# 2h 无进展兜底; 批次66: 真正生效 (reader 线程看门狗超时强杀), 可用环境变量放宽。
# 2026-12-06: 从「训练总时长」改为「连续无新输出时长」— 合法长训练不再被误杀。
def _parse_timeout(raw: str | None, default: float = 7200.0,
                   label: str = "ADR_TRAIN_TIMEOUT") -> float:
    """批次66: 非法/非正/非有限值回落默认并告警, 不让坏环境变量拖垮导入或秒杀训练。"""
    try:
        v = float(raw) if raw is not None else default
    except ValueError:
        v = math.nan
    if not (math.isfinite(v) and v > 0):
        logger.warning("%s=%r 非法, 回落 %.0fs", label, raw, default)
        return default
    return v


TRAIN_TIMEOUT = _parse_timeout(os.environ.get("ADR_TRAIN_TIMEOUT"))
# 训练进程结束后给门禁的收尾窗口 (CPU 每轮 5 句打分, 通常 10~40s/轮);
# 不等待就会丢掉最后几轮的相似度 (实测 e11-e13 无 jsonl 条目)。
GATE_DRAIN_TIMEOUT = _parse_timeout(
    os.environ.get("ADR_GATE_DRAIN_TIMEOUT"), default=180.0,
    label="ADR_GATE_DRAIN_TIMEOUT")

GSV_DIR = REPO / "third_party" / "gpt_sovits"

# 素材不合格 (而非训练失败) 的退出码, 与 scripts/gsv_finetune.REJECT_EXIT 一致。
# 训练脚本在 ASR 片段检查不通过时以 42 退出, 前端显示"素材未通过检查"。
TRAIN_REJECT_EXIT = 42


def _resolve_upload_audio(raw: str) -> Path:
    """批次78 (CODE_REVIEW #11): 训练/建档音频必须是上传目录内的普通文件。

    训练/建档入口原来只做 ``exists()``: 任意本地文件 (设备文件/系统文件/别处素材)
    都能被当作训练素材或参考音频, 且错误文案可当磁盘路径存在性探针。现在统一走
    ``resolve_within`` 白名单 + ``is_file()``, 越界/不存在/非普通文件同一文案
    (不区分原因, 不构成探针)。控制台页面本身经 /train/upload 落盘, 不受影响;
    v2 的 ``ref_audio_path`` 属另一套契约 (见 docs/tts-api-spec.md §7.3)。
    """
    p = resolve_within(UPLOAD_DIR, raw)
    if p is None or not p.is_file():
        raise HTTPException(
            400, "音频不存在或不可用: 请先通过 /api/adr/v1/train/upload 上传"
                 " (仅接受上传目录内的普通音频文件)")
    return p


_BOOT_T0 = time.time()

router = APIRouter(prefix="/api/adr/v1", tags=["adr-console"])


# ---------------------------------------------------------------------------
# 系统状态 (零新依赖: torch.cuda + ctypes + shutil)
# ---------------------------------------------------------------------------

def _gpu_stats() -> dict | None:
    """显存占用 (torch 已在进程内才查, 否则返回 None)。"""
    try:
        import sys
        if "torch" not in sys.modules:
            return None  # 预热导入 torch 期间不并发 import (抢锁阻塞线程池)
        import torch
        if not torch.cuda.is_available():
            return None
        # 驱动可见但轮子不含该卡算力 (如 Pascal 配 CUDA 12.8+) 时 engine
        # 已回落 CPU, 这里同样不显示 GPU (否则控制台会谎报在用显卡)。
        from adr.core.device import cuda_callable
        if not cuda_callable():
            return None
        free, total = torch.cuda.mem_get_info(0)
        return {
            "name": torch.cuda.get_device_name(0),
            "used_gb": round((total - free) / 2**30, 2),
            "total_gb": round(total / 2**30, 2),
        }
    except Exception:
        return None


def _cuda_probe() -> bool:
    """是否真的有可执行的 NVIDIA CUDA (允许导入 torch; 慢路径, 放线程池调)。"""
    try:
        import torch  # noqa: F401
        from adr.core.device import cuda_callable
        return bool(cuda_callable())
    except Exception:
        return False


def _cpu_train_allowed() -> bool:
    """设置里是否允许 CPU 训练 (settings.train.allow_cpu, 默认 False)。"""
    try:
        from adr.core import settings_store
        return bool(settings_store.get_settings()["train"]["allow_cpu"])
    except Exception:
        return False


def _cuda_available_soft() -> bool | None:
    """stats 用: torch 未导入时返回 None (未知, 不抢预热导入锁); 已导入则实测。"""
    try:
        if "torch" not in sys.modules:
            return None
        from adr.core.device import cuda_callable
        return bool(cuda_callable())
    except Exception:
        return False


def _ram_stats() -> dict | None:
    try:
        if sys.platform == "win32":
            import ctypes

            class _Mem(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            m = _Mem()
            m.dwLength = ctypes.sizeof(_Mem)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return None
            used = m.ullTotalPhys - m.ullAvailPhys
            return {
                "used_gb": round(used / 2**30, 2),
                "total_gb": round(m.ullTotalPhys / 2**30, 2),
                "percent": m.dwMemoryLoad,
            }
        info: dict[str, float] = {}
        txt = Path("/proc/meminfo").read_text(encoding="utf-8")
        for ln in txt.splitlines():
            k, _, v = ln.partition(":")
            info[k.strip()] = float(v.strip().split()[0]) * 1024  # kB → B
        total, avail = info.get("MemTotal", 0.0), info.get("MemAvailable", 0.0)
        used = total - avail
        return {
            "used_gb": round(used / 2**30, 2),
            "total_gb": round(total / 2**30, 2),
            "percent": round(used / total * 100, 1) if total else 0.0,
        }
    except Exception:
        return None


_cpu_lock = threading.Lock()
_cpu_prev: dict = {"idle": 0.0, "total": 0.0}


def _cpu_times() -> tuple[float, float] | None:
    """返回 (空闲累计, 总累计) 时间刻度; 取不到返回 None (零新依赖)。"""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class _FT(ctypes.Structure):
                _fields_ = [("dwLowDateTime", wintypes.DWORD),
                            ("dwHighDateTime", wintypes.DWORD)]

            idle, kernel, user = _FT(), _FT(), _FT()
            if not ctypes.windll.kernel32.GetSystemTimes(
                    ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
                return None

            def _v(ft) -> float:
                return float((ft.dwHighDateTime << 32) | ft.dwLowDateTime)

            # kernel 已含 idle, 故 total = kernel + user
            return _v(idle), _v(kernel) + _v(user)
        line = next(ln for ln in Path("/proc/stat").read_text(
            encoding="utf-8", errors="replace").splitlines() if ln.startswith("cpu "))
        parts = [float(x) for x in line.split()[1:]]
        # user nice system idle iowait irq softirq steal
        idle = parts[3] + (parts[4] if len(parts) > 4 else 0.0)
        return idle, sum(parts)
    except Exception:
        return None


def _cpu_percent() -> float | None:
    """两次采样差值算 CPU 占用 (首次调用无基线返回 None)。"""
    cur = _cpu_times()
    if cur is None:
        return None
    idle, total = cur
    with _cpu_lock:
        pi, pt = _cpu_prev["idle"], _cpu_prev["total"]
        _cpu_prev.update(idle=idle, total=total)
    if pt <= 0 or total <= pt:
        return None
    dt = total - pt
    used = 1.0 - max(0.0, idle - pi) / dt
    return round(max(0.0, min(1.0, used)) * 100, 1)


def _disk_stats() -> dict | None:
    try:
        u = shutil.disk_usage(REPO)
        return {
            "used_gb": round(u.used / 2**30, 1),
            "total_gb": round(u.total / 2**30, 1),
            "free_gb": round(u.free / 2**30, 1),
        }
    except Exception:
        return None


def _profile_count() -> int:
    try:
        from adr.models import voice_library
        return len(voice_library.list_voices())
    except Exception:
        return 0


def _model_stats() -> dict:
    """模型就绪统计 (控制台概览): 引擎实际依赖的模型组。

    改为统计真正用到的组 (GSV 底模 / G2PW / whisper / Fun-ASR-Nano / fsmn-vad);
    旧实现统计 hub.PRETRAINED_REGISTRY (bigvgan/wavlm, 早期架构遗留), 当前链路
    不用它们, 面板会永远显示 0/3, 与"首启已下齐"自相矛盾。
    """
    try:
        from adr.models import gsv_bootstrap
        ok, total = gsv_bootstrap.ready_counts()
        return {"cached": ok, "total": total}
    except Exception:
        return {"cached": 0, "total": 0}


_STATS_TTL = 1.0
_stats_cache_lock = threading.Lock()
_stats_cache: dict = {"at": 0.0, "data": None}
# 单飞标记: 缓存过期时只让一个线程真正采集 (GPU/磁盘/门禁 jsonl),
# 其余并发轮询直接复用上一份快照 — 多页同开时不再重复 IO。
_stats_collecting = False


def _runtime_usage() -> dict:
    """工作实际模式: 设备 / 显卡 / 最近一次合成方式 / 今日合成时长。"""
    try:
        from adr.core import runtime
        from adr.models import gsv_engine
        info = gsv_engine.runtime_info()
        use = runtime.usage()
        return {
            "device": info.get("device") or "cpu",
            "gpu_index": info.get("gpu_index", 0),
            "gpu_name": info.get("gpu_name", ""),
            "stream": use.get("last_stream"),
            "today_synth_sec": use.get("today_synth_sec", 0.0),
            "today_synth_count": use.get("today_synth_count", 0),
            # 最近一次合成的原始响度/自动增益 (声音偏小提示用, 只读)
            "synth_level": gsv_engine.synth_level_state(),
            "uptime_sec": round(time.time() - _BOOT_T0, 1),
        }
    except Exception:
        return {"device": "cpu", "gpu_index": 0, "gpu_name": "", "stream": None,
                "today_synth_sec": 0.0, "today_synth_count": 0,
                "uptime_sec": round(time.time() - _BOOT_T0, 1)}


def _collect_stats() -> dict:
    from adr.models import gsv_engine
    return {
        "gpu": _gpu_stats(),
        # 训练页 CPU 训练提示用: True=有可用 N 卡 / False=没有 / None=未知(torch 未导入)
        "cuda_available": _cuda_available_soft(),
        "cpu": _cpu_percent(),
        "ram": _ram_stats(),
        "disk": _disk_stats(),
        # 引擎三态: loading=后台预热中 / ready=_tts 就绪可合成
        "engine_loading": gsv_engine.is_loading(),
        "engine_ready": gsv_engine.is_ready(),
        # 预热细分阶段: queued/importing/downloading/loading/kernel/ready/failed/""
        "engine_stage": gsv_engine.stage(),
        # 批次44: downloading 阶段的实时下载进度文案 (其余阶段空串)
        "engine_stage_text": gsv_engine.stage_text(),
        # 批次73: failed 阶段的原因摘要 (traceback 末几行, 其余阶段空串)
        "engine_error": gsv_engine.stage_error(),
        # 批次23: 并发排队可视化 (排队等待数 / 合成中数)
        "queue_depth": gsv_engine.queue_depth(),
        "synth_busy": gsv_engine.synth_busy(),
        # 批次63: 调度报告 (预算/累计准入/等待时延), 引擎未初始化时 None
        "sched": gsv_engine.sched_stats(),
        "profiles": _profile_count(),
        "models": _model_stats(),
        # 注意: train_status 是 async, 直接调用返回 coroutine 会被
        # jsonable_encoder 拒绝 → 整个 stats 500 (实测踩坑), 必须用同步快照
        "train": _train_snapshot(),
        "runtime": _runtime_usage(),
        "uptime_sec": round(time.time() - _BOOT_T0, 1),
        "python": sys.version.split()[0],
    }


@router.get("/system/stats", summary="控制台总览: 硬件 + 引擎 + 业务状态")
def system_stats():
    # 普通 def (非 async): FastAPI 自动丢线程池执行 — GPU 查询/文件 IO
    # 慢时只占工作线程, 不再卡死事件循环 (曾导致全接口僵死, 实测踩坑)
    # 1s 缓存: 多页同时轮询/切页时不再反复做 GPU + 磁盘 + 门禁曲线 IO
    # 2026-12-05: 合成/训练忙时 TTL 1s→4s — 采集线程 (mem_get_info/磁盘扫描)
    # 与推理线程抢 GIL, 启动器每秒轮询会加重负载抖动 (实测 /health 负载下
    # 最大 2052ms, 掉线误报根源之一); 忙时 4s 一采, 空闲恢复 1s 细粒度。
    global _stats_collecting
    now = time.time()
    try:
        from adr.models import gsv_engine as _g
        ttl = 4.0 if (_g.synth_busy() or _g.is_loading()) else _STATS_TTL
    except Exception:
        ttl = _STATS_TTL
    with _stats_cache_lock:
        cached = _stats_cache["data"]
        if cached is not None and now - _stats_cache["at"] < ttl:
            return cached
        if _stats_collecting and cached is not None:
            # 已有线程在采集: 直接给上一份快照, 不重复 GPU/磁盘/门禁 IO
            return cached
        _stats_collecting = True
    try:
        data = _collect_stats()
    finally:
        with _stats_cache_lock:
            _stats_collecting = False
    with _stats_cache_lock:
        _stats_cache.update(at=time.time(), data=data)
    return data


# ---------------------------------------------------------------------------
# 声音克隆训练 (gsv_finetune 子进程 + 可选门禁)
# ---------------------------------------------------------------------------

_train_lock = threading.Lock()
_train: dict = {
    "state": "idle",     # idle | running | done | rejected | failed | stopped
    "proc": None,
    "gate": None,
    "exp": "",
    "recipe": "",
    "epochs": 0,
    "started_at": 0.0,
    "exit_code": None,
    "early_stop": False,
    "stage": "",         # F5: gsv_finetune 的 [[STAGE]] 当前步骤 (前端直显)
    "audio_warning": "",  # 录音音量过低提示 (训练可继续, 前端弹桌面横幅)
    "bind_voice": "",    # 批次50: 绑定目标 (收尾相似度结算用)
    "degraded": None,    # 批次50: 收尾退化门结果 {new_sim, old_sim} | None
    "run_id": 0,         # 批次66: 每轮自增代号, 旧 reader 线程据此不碰新一轮状态
    "reader": None,      # 批次66: 本轮 reader 线程; 存活=仍有后代进程占着管道
    "logs": deque(maxlen=400),
}

# 训练等待队列 (内存, 重启清空) — 单卡单训练串行, 忙碌时入队而非 409
_train_queue: list[dict] = []
_train_queue_seq = 0
# 2026-12-06: 排队训练遇引擎占用时延时重试 (秒), 以及「已有计时器」标记。
_QUEUE_RETRY_DELAY = 8.0
_queue_retry_armed = False


# 2026-12-06: 训练状态持久化 — 桌面壳的重启/重置/更新/重试预热守卫不依赖
# HTTP 也能判断「正在训练」。训练期间 CPU/门禁 IO 可能把服务饿住, 壳侧 2s
# 查询超时后会 fail-open, 直接把 sidecar 和训练一起杀掉 (实测事故)。
def _train_state_file() -> Path:
    return OUTPUT_DIR / "train_state.json"


def _train_state_doc_locked() -> dict:
    """调用方须持 _train_lock。"""
    proc = _train.get("proc")
    return {
        "state": _train["state"],
        "exp": _train["exp"],
        "stage": _train.get("stage", ""),
        "run_id": _train["run_id"],
        "started_at": _train["started_at"],
        "exit_code": _train["exit_code"],
        "pid": proc.pid if proc is not None else 0,
        "log_file": _train.get("log_file", ""),
        "interrupted": bool(_train.get("interrupted", False)),
        "note": _train.get("note", ""),
        "updated_at": time.time(),
    }


def _write_train_state(doc: dict) -> None:
    """原子写 (临时文件 + os.replace), 避免壳读到半截 JSON。"""
    path = _train_state_file()
    tmp = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        logger.warning("写入训练状态文件失败", exc_info=True)


def _save_train_state() -> None:
    with _train_lock:
        doc = _train_state_doc_locked()
    _write_train_state(doc)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            import ctypes
            k = ctypes.windll.kernel32
            h = k.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
            if not h:
                return False
            try:
                code = ctypes.c_ulong()
                if not k.GetExitCodeProcess(h, ctypes.byref(code)):
                    return False
                return code.value == 259  # STILL_ACTIVE
            finally:
                k.CloseHandle(h)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _is_python_pid(pid: int) -> bool:
    """F11: Windows 上按镜像名过滤 PID 复用 — 只有 python*.exe 才可能是训练进程。"""
    if sys.platform != "win32":
        return True
    try:
        import ctypes
        from ctypes import wintypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)
        if not h:
            return False
        try:
            buf = ctypes.create_unicode_buffer(1024)
            size = wintypes.DWORD(1024)
            if not k.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                return False
            return Path(buf.value).name.lower().startswith("python")
        finally:
            k.CloseHandle(h)
    except Exception:
        return False


def _looks_like_train(pid: int) -> bool:
    """F11: POSIX 上核对 /proc/<pid>/cmdline 仍是训练脚本, 防 PID 复用误杀。

    Windows 已由 ``_is_python_pid`` 按镜像名过滤; Linux 的 ``killpg`` 无法撤销,
    PID 复用后可能把无关进程组一起杀掉, 这里再核对一次脚本名。
    """
    if sys.platform == "win32":
        return True
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    return b"gsv_finetune.py" in raw.replace(b"\x00", b" ")


def _record_train_pid(proc: subprocess.Popen, exp: str) -> None:
    try:
        TRAIN_PID_FILE.write_text(
            json.dumps({"pid": proc.pid, "exp": exp, "ts": time.time()}),
            encoding="utf-8")
    except OSError:
        logger.warning("写入训练 pid 文件失败", exc_info=True)


def _clear_train_pid(pid: int | None = None) -> None:
    """清登记; 指定 pid 时只在登记仍是该进程时删除, 避免旧 reader 删掉新一轮。"""
    if pid is not None:
        try:
            cur = json.loads(TRAIN_PID_FILE.read_text(encoding="utf-8"))
            if int(cur.get("pid") or 0) != int(pid):
                return
        except (OSError, ValueError, TypeError):
            pass
    TRAIN_PID_FILE.unlink(missing_ok=True)


def reap_orphan_train() -> bool:
    """F11: 启动时回收上次 sidecar 崩溃遗留的训练进程 (独立进程组不会随父退出)。

    只处理"进程仍存活且镜像仍是 python"的登记, 降低 PID 复用误杀风险。
    返回是否真的回收了一个存活的训练进程 (供异常中断提示说明)。
    """
    try:
        meta = json.loads(TRAIN_PID_FILE.read_text(encoding="utf-8"))
        pid = int(meta.get("pid") or 0)
    except (OSError, ValueError, TypeError):
        return False
    killed = False
    if _pid_alive(pid) and _is_python_pid(pid) and _looks_like_train(pid):
        logger.warning("检测到上次遗留的训练进程 pid=%s, 正在回收", pid)
        try:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)],
                               capture_output=True, timeout=15)
            else:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            killed = True
        except Exception:
            logger.warning("回收遗留训练进程失败 pid=%s", pid, exc_info=True)
    _clear_train_pid()
    return killed


def recover_train_state(killed_orphan: bool = False) -> None:
    """启动时恢复上次训练状态: 上次停在 running/starting = 异常退出。

    壳/sidecar 在训练期间崩溃、被强杀或断电时, reader 收尾代码不会执行,
    状态文件会停在 running/starting。``reap_orphan_train`` 已先回收可能残留
    的训练进程; 这里把状态标成 failed 并在日志里留下可读说明, 前端训练页
    显示「上次训练异常中断」并提示查看日志后重试。
    """
    try:
        doc = json.loads(_train_state_file().read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return
    if str(doc.get("state") or "") not in ("running", "starting"):
        return
    exp = str(doc.get("exp") or "")
    stage_at_exit = str(doc.get("stage") or "")
    log_file = str(doc.get("log_file") or "")
    note = ("上次训练异常中断（引擎或应用在训练期间退出），未完成的进度已丢失；"
            "请查看日志后重试")
    with _train_lock:
        _train.update(state="failed", exp=exp, recipe="", epochs=0,
                      started_at=float(doc.get("started_at") or 0.0),
                      exit_code=None, early_stop=False,
                      stage="上次训练异常中断", proc=None, gate=None,
                      interrupted=True, note=note, bind_voice="",
                      degraded=None, audio_warning="", resume_round=0)
        _train["logs"].clear()
        _train["logs"].append(f"[recover] {note}")
        if stage_at_exit:
            _train["logs"].append(f"[recover] 中断时所在阶段: {stage_at_exit}")
        if killed_orphan:
            _train["logs"].append("[recover] 已回收上次遗留的训练进程, 显存已释放")
        if log_file:
            _train["logs"].append(f"[recover] 本轮完整日志: {log_file}")
    logger.warning("上次训练异常中断: exp=%s state=%s (已标记 failed)",
                   exp, doc.get("state"))
    _save_train_state()


def _gate_entries(exp: str) -> list[dict]:
    """读门禁曲线 jsonl (小文件, 每次全量解析)。"""
    path = OUTPUT_DIR / f"train_gate_{exp}.jsonl"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except ValueError:
            continue
    return out


def _train_snapshot() -> dict:
    with _train_lock:
        snap = {
            "state": _train["state"],
            "exp": _train["exp"],
            "recipe": _train["recipe"],
            "epochs": _train["epochs"],
            "elapsed_sec": (round(time.time() - _train["started_at"], 1)
                            if _train["state"] in ("running", "starting") and _train["started_at"]
                            else None),
            "exit_code": _train["exit_code"],
            "stage": _train.get("stage", ""),
            "audio_warning": _train.get("audio_warning", ""),
            "early_stop": _train["early_stop"],
            "bind_voice": _train.get("bind_voice", ""),
            "degraded": _train.get("degraded"),
            # 续训轮次 (0=普通训练, ≥2=第 N 次续训, 前端显示「续训 #N」)
            "resume_round": _train.get("resume_round", 0),
            "log_tail": list(_train["logs"])[-80:],
            # 内存队列 (重启清空): 排队等待中的训练任务
            "queue": [{"id": it["id"], "exp": it["exp"], "epochs": it["epochs"],
                       "recipe": it["recipe"], "bind_voice": it["bind_voice"],
                       "created_at": it["created_at"]} for it in _train_queue],
            "queue_depth": len(_train_queue),
            # 每轮训练的完整日志文件 (本地磁盘, 方便复盘; 前端可提示路径)
            "log_file": _train.get("log_file", ""),
            # 上次训练异常中断 (壳/sidecar 崩溃) — 前端提示一次后回执清除
            "interrupted": bool(_train.get("interrupted", False)),
            "note": _train.get("note", ""),
            "cpu_train": bool(_train.get("cpu_train", False)),
        }
    entries = _gate_entries(snap["exp"]) if snap["exp"] else []
    base = next((e for e in entries if e.get("kind") == "zero_shot"), None)
    scored = [e for e in entries if e.get("kind") != "zero_shot"]
    snap["zero_shot"] = base.get("sim") if base else None
    snap["best_sim"] = max((e["sim"] for e in scored if "sim" in e), default=None)
    snap["gate_curve"] = [{"epoch": e.get("epoch"), "sim": e.get("sim")}
                          for e in scored]
    snap["eta_sec"], snap["progress"] = _train_eta(snap)
    return snap


def _train_eta(snap: dict) -> tuple[float | None, float | None]:
    """训练剩余时间预估: 按 s2 权重 (每轮一个 _e*.pth) 的写盘间隔外推。

    返回 (eta_sec, progress_percent); 首轮尚未出现权重间隔时 eta 为 None。
    仅在 training 的 s2 阶段有意义 — 其余阶段/状态返回 (None, progress)。
    """
    exp, epochs = snap.get("exp") or "", int(snap.get("epochs") or 0)
    if not exp or epochs <= 0:
        return None, None
    try:
        wdir = GSV_DIR / "SoVITS_weights_v2"
        ws = sorted(wdir.glob(f"{exp}_e*.pth"), key=lambda p: p.stat().st_mtime)
        done = min(len(ws), epochs)
        if done <= 0:
            return None, None
        times = [p.stat().st_mtime for p in ws][:epochs]
        progress = round(done / epochs * 100.0, 1)
        if snap.get("state") != "running":
            return None, progress if snap.get("state") == "done" else None
        gaps = [b - a for a, b in zip(times, times[1:]) if b > a]
        if not gaps:
            return None, progress
        avg = sum(gaps) / len(gaps)
        remain = max(0, epochs - done)
        return round(avg * remain, 1), progress
    except Exception:  # noqa: BLE001 - 预估失败不影响训练状态返回
        return None, None


def _win_descendants(root_pid: int) -> list[int]:
    """Windows: 用 Toolhelp32 快照列出 root_pid 的全部后代 (含孙进程)。

    批113: taskkill /T 只按调用瞬间的父子关系枚举; 若父进程被杀时孙进程
    还没创建出来 (刚启动/刚 spawn 的窗口期), 之后出现的孙进程会成为孤儿
    继续握着 stdout 管道, reader 永远等不到 EOF。这里按快照补扫一遍。
    """
    import ctypes
    from ctypes import wintypes

    TH32CS_SNAPPROCESS = 0x00000002
    INVALID = ctypes.c_void_p(-1).value

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    k32 = ctypes.windll.kernel32
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snap in (None, INVALID):
        return []
    pairs: list[tuple[int, int]] = []
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        ok = k32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            pairs.append((int(entry.th32ProcessID), int(entry.th32ParentProcessID)))
            ok = k32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snap)
    children: dict[int, list[int]] = {}
    for pid, ppid in pairs:
        children.setdefault(ppid, []).append(pid)
    out: list[int] = []
    stack = [root_pid]
    while stack:
        for child in children.get(stack.pop(), []):
            out.append(child)
            stack.append(child)
    return out


def _kill_tree(p: subprocess.Popen, graceful: bool = False) -> None:
    """批次66: 连同孙进程整树终止 — gsv_finetune 再起 s2_train 子进程 (批次117
    起 shell=False 列表参数), 只杀父进程时孙进程继续占显卡并握着 stdout 管道,
    reader 永远等不到 EOF。
    Windows: taskkill /T /F (须在父进程存活时调用, 否则查不到子树);
    POSIX: 子进程以 start_new_session 起, 按进程组发信号。"""
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)],
                           capture_output=True, timeout=15,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        except (OSError, subprocess.SubprocessError):
            logger.warning("taskkill 失败, 回落只杀父进程 pid=%s", p.pid, exc_info=True)
        # 补扫: taskkill 之后才出现的后代 (启动/派生窗口期) 按快照追杀,
        # 最多约 1.5s; 正常情况下首轮即为空, 开销仅一次快照。
        for _ in range(6):
            late = _win_descendants(p.pid)
            if not late:
                break
            for pid in late:
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
            time.sleep(0.25)
    else:
        try:
            os.killpg(p.pid, signal.SIGTERM if graceful else signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass  # 整组已退出 / 非组长 (未用 start_new_session 起的进程)
    if p.poll() is None:  # 兜底: 至少保证父进程被处理
        p.terminate() if graceful else p.kill()


def _stop_proc(p: subprocess.Popen | None, timeout: float = 10) -> None:
    """批次66: 整树终止子进程并收割 (先优雅 → 超时强杀), 失败只记日志。"""
    if p is None or p.poll() is not None:
        return
    try:
        _kill_tree(p, graceful=True)
        p.wait(timeout=timeout)
    except Exception:
        try:
            _kill_tree(p)
            p.wait(timeout=5)
        except Exception:
            logger.warning("子进程强杀失败 pid=%s", p.pid, exc_info=True)


# S5: 子进程 (训练/门禁/下载/重建) 不需要服务端凭据; 继承整个 os.environ 会把
# ADR_TTS_API_KEY 等带进任何能被日志/崩溃转储看到的子进程。统一白名单外剔除。
_SENSITIVE_ENV = ("ADR_TTS_API_KEY", "ADR_API_KEY", "ADR_ALLOW_QUERY_API_KEY",
                  "ADR_ADMIN_PASSWORD", "ADR_ACCOUNT_PASSWORD")

# 训练/下载子进程继承的代理变量。开发机常残留已关闭的本地代理
# (如 HTTP_PROXY=http://127.0.0.1:44444), 子进程下载模型时直接 ProxyError。
_PROXY_ENV_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                   "http_proxy", "https_proxy", "all_proxy")


def _proxy_reachable(url: str) -> bool:
    """代理是否可用: 仅探活本机代理; 远端代理交给实际请求再报错。"""
    try:
        from urllib.parse import urlparse
        u = urlparse(url if "://" in url else "http://" + url)
        host = (u.hostname or "").strip().lower()
        if host not in ("127.0.0.1", "localhost", "::1"):
            return True
        import socket as _socket
        with _socket.create_connection((host, u.port or 80), timeout=0.4):
            return True
    except Exception:  # noqa: BLE001 - 探活失败即视为不可用
        return False


def _child_env(extra: dict | None = None) -> dict:
    e = {k: v for k, v in os.environ.items() if k not in _SENSITIVE_ENV}
    # 本机代理不通就摘掉, 否则子进程联网必然 ProxyError; 同时保证回环直连。
    for k in _PROXY_ENV_KEYS:
        v = e.get(k)
        if v and not _proxy_reachable(v):
            logger.warning("子进程代理不可达, 已忽略: %s=%s", k, v)
            e.pop(k, None)
    no_proxy = (e.get("NO_PROXY") or e.get("no_proxy") or "").strip()
    loop = "127.0.0.1,localhost,::1"
    e["NO_PROXY"] = f"{no_proxy},{loop}" if no_proxy else loop
    e.update({"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
              "PYTHONUNBUFFERED": "1"})
    if extra:
        e.update({k: str(v) for k, v in extra.items()})
    return e


def _release_engine_for_train() -> str | None:
    """训练前释放常驻推理引擎, 避免 6/7 训练 OOM (F6)。

    返回 None = 显存已让给训练 (或引擎本就未加载); 返回中文原因 = 现在不能
    安全开始训练 (有合成在跑 / 引擎无法释放), 调用方必须中止本轮。

    2026-12-06: 旧实现在有合成在跑时「保持现状照常训练」, 结果训练子进程与
    常驻推理模型同时驻留显存, 8GB 卡上双 OOM; 现在改为明确拒绝并回传原因。
    """
    try:
        from adr.models import gsv_engine
        busy, queued = gsv_engine.synth_busy(), gsv_engine.queue_depth()
        if busy > 0 or queued > 0:
            return (f"当前有 {busy} 个合成任务正在运行、{queued} 个排队, "
                    "请等合成结束后再开始训练")
        if gsv_engine.is_ready():
            gsv_engine.reset_engine("train")
            logger.info("训练前已释放推理引擎显存")
        elif gsv_engine.is_loading():
            # 预热中: 显存即将被推理模型占用, 现在起训练会与加载竞态 (双 OOM)
            return "推理引擎正在加载中, 请等预热完成后再开始训练"
    except Exception as e:
        logger.warning("训练前释放引擎失败", exc_info=True)
        return (f"无法释放推理引擎显存 ({type(e).__name__}: {e}), "
                "请等合成结束后再开始训练")
    return None


def _train_hold_on() -> None:
    """训练占用门闩置位: 训练期间引擎拒绝懒加载重建 (显存已让给训练)。"""
    try:
        from adr.models import gsv_engine
        gsv_engine.set_train_hold(True)
    except Exception:
        logger.warning("train_hold 置位失败 (训练继续)", exc_info=True)


def _train_hold_off() -> None:
    """训练占用门闩清除: 训练收尾/启动失败后恢复合成路径。"""
    try:
        from adr.models import gsv_engine
        gsv_engine.set_train_hold(False)
    except Exception:
        logger.warning("train_hold 清除失败", exc_info=True)


_ASR_TEXT_RE = re.compile(r"\|[A-Za-z]{2,3}\|")


def _redact_log_line(line: str) -> str:
    """S4/S10: 日志环脱敏 — 本机路径/用户名/ASR 原文不出前端。

    上游 1-get-text / 3-get-semantic 会整行打印「切片路径|exp|LANG|识别原文」,
    识别原文属个人敏感信息, 整行丢弃; 其余行只抹路径前缀。
    """
    try:
        up = str(UPLOAD_DIR.resolve())
        if up and up in line:
            line = line.replace(up, "<UPLOAD>")
        home = str(Path.home())
        if home and home in line:
            line = line.replace(home, "~")
        if _ASR_TEXT_RE.search(line):
            return "[已隐藏 ASR 原文行]"
    except Exception:  # 脱敏失败也不能让 reader 线程退出
        pass
    return line


def _train_reader(proc: subprocess.Popen, gate: subprocess.Popen | None = None,
                  run_id: int | None = None, run_log: Path | None = None) -> None:
    """后台读训练 stdout → 日志环形缓冲; EOF 后收割退出码并收尾门禁。

    批次66: 只收尾本轮自己的 proc/gate; 所有 _train 读写持锁且校验 run_id,
    旧 reader 迟到时不会覆盖/杀掉新一轮。TRAIN_TIMEOUT 看门狗超时强杀。
    2026-11-28: 同时把原始行追加到本轮日志文件 (``run_log``), 供事后复盘。"""
    if run_id is None:
        with _train_lock:
            run_id = _train["run_id"]
    log_fh = None
    if run_log is not None:
        try:
            log_fh = open(run_log, "a", encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001 - 落盘失败不影响训练
            logger.warning("训练日志文件打开失败: %s", run_log, exc_info=True)

    def _mine() -> bool:  # 调用方须持 _train_lock
        return _train["run_id"] == run_id

    # 2026-12-06: 看门狗从「总时长硬超时」改为「无进展超时」— 旧实现不管训练
    # 是否还在推进, 一到 2h 就整树强杀, 合法的大轮次训练会被误杀。现在每读到
    # 一行 stdout 就刷新活动时间, 只有连续 TRAIN_TIMEOUT 秒没有任何新输出才
    # 判定卡死强杀 (仍整树杀, 孙进程不放管道 reader 才能 EOF)。
    last_activity = [time.monotonic()]
    stop_watchdog = threading.Event()

    def _watchdog() -> None:
        interval = max(0.05, min(30.0, TRAIN_TIMEOUT / 4))
        while not stop_watchdog.wait(interval):
            if proc.poll() is not None:
                return
            idle = time.monotonic() - last_activity[0]
            if idle < TRAIN_TIMEOUT:
                continue
            if proc.poll() is not None:  # 收尾竞态: 不碰已退出的进程
                return
            try:
                _kill_tree(proc)  # 整树杀, 孙进程不放管道 reader 才能 EOF
                msg = (f"[timeout] 训练连续 {TRAIN_TIMEOUT:.0f}s 无新输出 "
                       f"(疑似卡死), 已强杀")
            except Exception as e:
                logger.warning("训练超时强杀失败", exc_info=True)
                msg = (f"[timeout] 训练连续 {TRAIN_TIMEOUT:.0f}s 无新输出 "
                       f"(疑似卡死), 强杀失败: {e}")
            with _train_lock:
                if _mine():
                    _train["logs"].append(msg)
            return

    watchdog = threading.Thread(target=_watchdog, daemon=True,
                                name="adr-train-watchdog")
    watchdog.start()
    rc = None
    read_err = ""
    try:
        for line in proc.stdout:
            last_activity[0] = time.monotonic()  # 有任何输出就算有进展
            line = line.rstrip()
            if not line:
                continue
            if log_fh is not None:
                try:
                    log_fh.write(line + "\n")
                    log_fh.flush()
                except Exception:  # noqa: BLE001
                    log_fh = None
            line = _redact_log_line(line)  # S4: 前端日志环不留路径/ASR 原文
            with _train_lock:
                if not _mine():
                    continue
                _train["logs"].append(line)
                # F5: gsv_finetune 每步打印 [[STAGE]] 7/7 xxx, 前端直接展示,
                # 不再只能看滚动日志猜进度
                if line.startswith("[[STAGE]]"):
                    _train["stage"] = line[len("[[STAGE]]"):].strip()
                # 素材音量过低: 不中断训练, 只带上横幅文案给前端
                if line.startswith("[warn] 录音音量偏低"):
                    _train["audio_warning"] = line[len("[warn] "):].strip()
                if "收到训练门禁早停信号" in line:
                    _train["early_stop"] = True
        rc = proc.wait()
    except Exception as e:
        # F9: 管道/解码异常也必须收尾, 否则 state 永远 running、按钮锁死
        read_err = f"{type(e).__name__}: {e}"
        logger.warning("训练日志读取异常", exc_info=True)
        try:
            rc = proc.wait(timeout=5)
        except Exception:
            rc = None
    finally:
        stop_watchdog.set()
        watchdog.join()  # 已触发时等它写完 [timeout] 日志再收尾
        _clear_train_pid(proc.pid)  # F11: 正常收尾后清登记
        # 2026-12-06: 门闩不再在这里清除 — 门禁收尾 (最长 GATE_DRAIN_TIMEOUT)
        # 与排队接力期间若放行合成, 抢进来的合成会让下一轮排队训练启动失败。
        # 门闩保持到「确定没有新一轮训练」后统一清除 (见下方预热之前)。
        if log_fh is not None:
            try:
                log_fh.write(f"\n# 训练结束: exit={rc}\n")
                log_fh.close()
            except Exception:  # noqa: BLE001
                pass
    # F5: 门禁子进程若提前死亡 (OOM/脚本错), 训练会失去早停保护 — 明示出来
    gate_rc = gate.poll() if gate is not None else None
    if gate is not None and gate_rc not in (None, 0):
        with _train_lock:
            if _mine():
                _train["logs"].append(
                    f"[gate] 门禁进程已以 exit={gate_rc} 退出, 本轮无相似度早停")
    # 训练进程先结束时门禁往往还在补打最后 1~3 轮 (CPU 打分慢于 GPU 训练);
    # 直接杀会丢掉尾部 epoch 的分数。先放收尾信号让门禁扫完再退出, 超时兜底。
    gate_exp = ""
    with _train_lock:
        if _mine():
            gate_exp = _train["exp"]
    if gate is not None and gate_rc is None and gate_exp:
        done = _gate_done_path(gate_exp)
        with _train_lock:
            if _mine():
                _train["logs"].append("[gate] 训练已结束, 等待门禁补完剩余轮次…")
        try:
            done.parent.mkdir(parents=True, exist_ok=True)
            done.write_text(f"train_finished {time.time():.0f}", encoding="utf-8")
            gate.wait(timeout=GATE_DRAIN_TIMEOUT)
        except subprocess.TimeoutExpired:
            with _train_lock:
                if _mine():
                    _train["logs"].append(
                        f"[gate] 门禁收尾超过 {GATE_DRAIN_TIMEOUT:.0f}s, 已终止")
        except Exception:  # noqa: BLE001 - 收尾失败不影响训练结果
            logger.warning("门禁收尾等待失败", exc_info=True)
        finally:
            try:
                done.unlink()
            except OSError:
                pass
    _stop_proc(gate)  # 只收本轮门禁, 不读 _train["gate"] (可能已是新一轮的)
    with _train_lock:
        if not _mine():
            return
        _train["exit_code"] = rc
        if _train["state"] == "running":
            if rc == TRAIN_REJECT_EXIT:
                # 素材问题 ≠ 训练失败: 单独状态, 前端提示换素材而不是"重试"
                _train["state"] = "rejected"
                _train["stage"] = "素材检查未通过"
                _train["logs"].append(
                    "[reject] 素材未通过检查 — 请更换更长、更清晰的单人语音 "
                    "(建议 ≥1 分钟, 减少背景音乐/静音) 后重试")
            else:
                _train["state"] = "done" if rc == 0 else "failed"
                if rc != 0:
                    detail = f"exit={rc}" if rc is not None else "无退出码, 进程异常结束"
                    _train["logs"].append(
                        f"[fail] 训练进程异常退出（{detail}），已释放显存；"
                        "请查看上方日志定位原因后重试")
        if read_err:
            _train["logs"].append(f"[abort] 日志读取异常: {read_err}")
        _train["gate"] = None
        exp, bind_voice = _train["exp"], _train.get("bind_voice")
    # 收尾状态落盘: 壳侧据此判定「不再占用」, 下次启动也能识别异常中断
    _save_train_state()
    # 批次50: 退化门收尾 — 训练成功且有绑定档案时, 用门禁最优 sim 结算
    # (与 history[-1].sim 比对, 退化 Δ<-0.05 置标记; voice_library.finalize_bind_sim)
    if rc == 0 and bind_voice:
        degraded, err = None, None
        try:
            from adr.models.voice_library import finalize_bind_sim
            entries = _gate_entries(exp)
            sims = [e["sim"] for e in entries
                    if e.get("kind") != "zero_shot" and "sim" in e]
            if sims:
                degraded = finalize_bind_sim(bind_voice, max(sims))
        except Exception as e:
            logger.exception("训练收尾相似度结算失败")
            err = e
        with _train_lock:
            if _mine():
                _train["degraded"] = degraded
                if err is not None:
                    _train["logs"].append(f"[finalize] 相似度结算失败: {err}")
    # 收尾后自动接力排队中的下一项训练 (内存队列, 重启清空)
    try:
        _drain_train_queue()
    except Exception:
        logger.warning("启动排队训练失败", exc_info=True)

    # 训练前释放了推理引擎; 本轮结束后若没有排队任务, 主动后台预热一次 —
    # 否则引擎一直处于未加载状态, 返回启动器/进控制台都像"后端掉了"。
    # 预热带本次绑定/续训的档案: 用户接下来多半合成这个音色, 若预热成
    # voices[0] 再换权就会多一次整模型重载 (实测显存 2.8GB → 3.8GB)。
    with _train_lock:
        busy = _train["state"] in ("running", "starting") or bool(_train_queue)
        hold_is_current = _mine()
    # 2026-12-06: 门闩保持到门禁收尾与排队接力结束, 确认没有新一轮训练后
    # 再统一清除; 清掉之后预热才能走 _lazy_init (否则被门闩挡住)。
    if hold_is_current and not busy:
        _train_hold_off()
    if not busy:
        try:
            from adr.models import gsv_engine as _gsv
            if not _gsv.is_ready() and not _gsv.is_loading():
                threading.Thread(target=_gsv.prewarm, args=(bind_voice or None,),
                                 daemon=True, name="adr-engine-reload").start()
                with _train_lock:
                    if _mine():
                        _train["logs"].append("[engine] 训练结束后重新预热引擎")
        except Exception:
            logger.warning("训练后重新预热引擎失败", exc_info=True)


class TrainStartReq(BaseModel):
    audio_path: str = ""             # 兼容旧客户端: 单段音频路径
    audio_paths: list[str] = []      # 多段录音: 全部切片合并到同一实验
    exp_name: str = "my_voice"
    epochs: int = 8
    recipe: str = "8gb"      # 8gb: bs4 | 4gb: bs1 + clip≤10s
    gate_on: bool = True
    bind_voice: str = ""
    resume_from: str = ""    # 批次50: 从已有档案续训 (voice:名字 的名字)
    allow_material_reject: bool = False   # 素材检查未通过时仍继续训练


class TrainQueueCancelReq(BaseModel):
    id: str = ""


def _train_busy_locked() -> bool:
    """调用方须持 _train_lock: 是否已有训练/启动中/收尾中的进程。"""
    old, rd = _train["proc"], _train.get("reader")
    return (_train["state"] in ("running", "starting")
            or (old is not None and old.poll() is None)
            or (rd is not None and rd.is_alive()))


def _train_queueable_locked() -> bool:
    """调用方须持 _train_lock: 忙碌是否属于「可排队」的活跃训练现场。

    正常训练/收尾 (reader 仍存活) 可排队; 只有 proc 存活但无 reader 的
    异常残留 (进程未收尾) 仍按 409 拒绝, 避免排进永远不启动的队列。
    """
    rd = _train.get("reader")
    return (_train["state"] in ("running", "starting")
            or bool(_train_queue)
            or (rd is not None and rd.is_alive()))


def _exp_in_use(name: str) -> bool:
    """该实验名是否已有产物 (权重/日志/切片)。"""
    return (bool(list((GSV_DIR / "SoVITS_weights_v2").glob(f"{name}_e*.pth")))
            or (GSV_DIR / "logs" / name).exists()
            or (GSV_DIR / "output" / "slicer_opt" / name).exists())


def _resume_exp_name(base: str) -> tuple[str, int]:
    """续训派生独立实验名 (``base_r2``/``base_r3``…), 返回 (实验名, 轮次)。

    续训若沿用同名实验, gsv_finetune 会清掉 logs/<exp> 并把 s2 epoch 从 1
    重新编号, 新权重与上一轮同名覆盖; 门禁按文件名去重后不再给这些权重打分,
    曲线就停在上一轮 (现场: nori 两轮各 e1-e5, 曲线到 e10 后不动, 而磁盘上
    已有 e11-e13)。独立实验名让切片/日志/权重/门禁曲线各走一份, 曲线自然
    从第 1 轮重画。
    """
    for n in range(2, 100):
        cand = f"{base}_r{n}"
        if not _exp_in_use(cand):
            return cand, n
    # 极端兜底: 同名实验已占满, 用时间戳保证不覆盖
    return f"{base}_r{time.strftime('%m%d%H%M')}", 99


_TRAIN_MAX_AUDIO_FILES = 32   # 一次训练最多合并多少段上传录音


def _prepare_train(body: TrainStartReq, allow_cpu: bool = False) -> dict:
    """无锁校验并构造训练参数 (音频/脚本/档案), 供直接启动或入队复用。

    ``allow_cpu=True`` (无可用 NVIDIA 且用户已在设置里允许 CPU 训练) 时
    追加 ``--allow-cpu-train``, 由 gsv_finetune 放开 CPU 训练并关闭半精度。
    """
    raw_paths: list[str] = []
    for p in (body.audio_paths or []):
        if isinstance(p, str) and p.strip() and p not in raw_paths:
            raw_paths.append(p)
    if body.audio_path and body.audio_path not in raw_paths:
        raw_paths.insert(0, body.audio_path)
    if not raw_paths:
        raise HTTPException(
            400, "缺少音频: 请先通过 /api/adr/v1/train/upload 上传录音")
    if len(raw_paths) > _TRAIN_MAX_AUDIO_FILES:
        raise HTTPException(
            400, f"训练音频最多 {_TRAIN_MAX_AUDIO_FILES} 段, 当前 {len(raw_paths)} 段")
    audios: list[Path] = []
    for p in raw_paths:
        ap = _resolve_upload_audio(p)
        if ap not in audios:
            audios.append(ap)
    audio = audios[0]
    script = REPO / "scripts" / "gsv_finetune.py"
    if not script.exists():
        raise HTTPException(500, f"缺少训练脚本: {script}")
    exp = sanitize_exp_name(body.exp_name)
    epochs = max(1, min(int(body.epochs), 50))
    recipe = body.recipe if body.recipe in ("8gb", "4gb") else "8gb"
    resume_round = 0
    # 批次50: 续训默认绑回同一档案 (训完自动版本化绑定, 闭环)
    bind_voice = body.bind_voice or body.resume_from
    if body.resume_from:
        # 批次50: 续训 — 档案须存在且有微调权重 (CLI --resume-from voice:名)
        from adr.models.voice_library import load_voice
        # 批次66: 按异常类型区分「不存在 / 损坏 / 名称非法 / 读取失败」, 保留异常链
        try:
            rv = load_voice(body.resume_from)
        except FileNotFoundError as e:
            raise HTTPException(400, f"续训档案不存在: {body.resume_from}") from e
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise HTTPException(
                400, f"续训档案 meta.json 损坏: {body.resume_from} ({e})") from e
        except ValueError as e:
            raise HTTPException(400, f"续训档案名非法: {body.resume_from}") from e
        except Exception as e:
            logger.exception("续训档案读取失败: %s", body.resume_from)
            raise HTTPException(
                400, f"续训档案读取失败: {body.resume_from} ({e})") from e
        if not rv.get("vits_weights"):
            raise HTTPException(
                400, f"档案「{body.resume_from}」无微调权重, 无法续训 (先完成一次普通微调)")
        if rv.get("locked"):
            raise HTTPException(
                400, f"档案「{body.resume_from}」是分发式锁定模型"
                     f" (作者: {rv.get('author') or '未署名'}), 不可续训")
        # 续训走独立实验名: 否则与上一轮权重同名, 门禁曲线会停在上一轮
        exp, resume_round = _resume_exp_name(exp)
    if bind_voice and not body.resume_from:
        # 分发式锁定模型不可作为训练后绑定目标 (自动新建的不存在档案照常允许)
        try:
            from adr.models.voice_library import load_voice as _lv
            _bm = _lv(bind_voice)
            if _bm.get("locked"):
                raise HTTPException(
                    400, f"档案「{bind_voice}」是分发式锁定模型, 不可作为训练绑定目标")
        except HTTPException:
            raise
        except Exception:  # noqa: BLE001 - 档案不存在 = 训练完自动新建, 允许
            pass

    cmd = [sys.executable, "-u", str(script), *[str(a) for a in audios],
           "--exp", exp, "--s2-epochs", str(epochs),
           "--batch-size", "1" if recipe == "4gb" else "4",
           "--skip-s1"]  # s1 全量微调降相似度 (实测结论)
    if recipe == "4gb":
        cmd += ["--max-clip-sec", "10"]
    if bind_voice:
        cmd += ["--bind-voice", bind_voice]
    if body.resume_from:
        cmd += ["--resume-from", f"voice:{body.resume_from}"]
    if body.allow_material_reject:
        cmd += ["--allow-material-reject"]
    if allow_cpu:
        cmd += ["--allow-cpu-train"]

    return {"audio": audio, "audios": audios, "exp": exp, "epochs": epochs,
            "recipe": recipe, "bind_voice": bind_voice,
            "gate_on": bool(body.gate_on), "cmd": cmd,
            "resume_round": resume_round, "cpu_train": bool(allow_cpu)}


def _train_log_dir() -> Path:
    """每轮训练的日志目录: ``<数据目录>/logs/train`` (追加归档, 不轮转)。

    内存日志环只有最后 80 行且重启即空; 训练失败后想复盘完整过程, 必须落盘。
    """
    try:
        from adr.core.config import adr_data_dir
        return adr_data_dir() / "logs" / "train"
    except Exception:  # noqa: BLE001 - 数据目录不可用时退回默认输出目录
        return OUTPUT_DIR / "logs"


def _new_train_log(exp: str) -> Path | None:
    """创建本轮训练日志文件并写头 (命令参数脱敏, 不落音频绝对路径)。"""
    try:
        d = _train_log_dir()
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{exp}_{time.strftime('%Y%m%d_%H%M%S')}.log"
        with open(p, "w", encoding="utf-8", errors="replace") as f:
            f.write("# ADR 训练日志\n")
            f.write(f"# 时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# 实验: {exp}\n")
            f.write("# 命令: python -u scripts/gsv_finetune.py <audio> (参数已脱敏)\n\n")
        return p
    except Exception:  # noqa: BLE001 - 日志落盘失败不影响训练
        logger.warning("训练日志文件创建失败", exc_info=True)
        return None


def _gate_done_path(exp: str) -> Path:
    """门禁收尾信号: 训练结束后由 console 写入, 门禁扫完最后一轮权重后自退。

    放在 output/ 而非 logs/<exp>/: 与门禁曲线同目录, 门禁可只凭 --exp 推导。
    """
    return OUTPUT_DIR / f"train_gate_{exp}.done"


def _spawn_train(prep: dict) -> str | None:
    """起一轮训练 (阻塞: 释引擎 → 起门禁 → Popen → 起 reader)。

    调用方须先把 ``_train["state"]`` 置 "starting" 且不得持 _train_lock。
    成功返回 None, 失败返回错误文案 (已回滚门禁)。
    """
    exp = prep["exp"]
    # 2026-12-05: 训练占用门闩 — 置位期间引擎拒绝懒加载重建, 防止训练中途
    # 来的合成请求把整套模型拉回显存与训练子进程争抢 (双 OOM)。训练收尾/
    # 启动失败路径都会清除 (见 _train_hold_off)。
    # 2026-12-06: 先置门闩再释放引擎 — 两步之间进来的合成请求会被门闩挡住,
    # 而不是抢先把模型重新拉回显存。
    _train_hold_on()
    # F6: 训练与合成都吃显存, 训练前主动释放常驻引擎; 有合成在跑 / 释放失败
    # 时中止本轮 (调用方回传错误并清门闩), 不再照常训练。
    err = _release_engine_for_train()
    if err:
        return err

    # 质量门禁: CPU 打分, 与训练并行, sim≥0.80 写 STOP 早停
    gate_proc = None
    gate_err = ""
    if prep["gate_on"]:
        gate_log = OUTPUT_DIR / f"train_gate_{exp}.log"
        gate_cmd = [sys.executable, "-u",
                    str(REPO / "scripts" / "train_gate.py"),
                    "--exp", exp, "--ref", str(prep["audio"]),
                    "--target", "0.80", "--cpu",
                    # 只给本轮新写盘的权重打分: 同名实验重跑时磁盘上仍有上一轮
                    # 的 e1..eN, 不设时间下限会先给旧权重打分并可能立即早停
                    "--since", f"{time.time():.0f}"]
        try:
            # 上一轮异常退出可能残留收尾信号, 否则门禁立刻误判"训练已结束"
            try:
                _gate_done_path(exp).unlink()
            except OSError:
                pass
            # 同名实验重训: 上一轮的曲线/日志存档为 .prev。否则 jsonl 是追加写,
            # _gate_entries 全量读取会把旧分数混进新曲线的 zero_shot 与 best_sim。
            for stale in (OUTPUT_DIR / f"train_gate_{exp}.jsonl", gate_log):
                if stale.exists():
                    try:
                        stale.replace(stale.with_name(stale.name + ".prev"))
                    except OSError:
                        logger.warning("归档旧门禁文件失败: %s", stale, exc_info=True)
            gate_log.parent.mkdir(exist_ok=True)
            # 批次66: 子进程已继承句柄, 父进程 with 退出即关, 不再泄漏/锁日志
            with open(gate_log, "a", encoding="utf-8", errors="replace") as fh:
                gate_proc = subprocess.Popen(
                    gate_cmd, stdout=fh, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace", cwd=str(REPO),
                    start_new_session=True,  # 批次66: POSIX 整组可杀
                    env=_child_env())
        except Exception as e:
            gate_proc = None  # 门禁失败不影响训练, 但批次66 起记日志可见
            gate_err = f"[gate] 质量门禁启动失败, 本轮无门禁: {e}"
            logger.warning("训练质量门禁启动失败", exc_info=True)

    try:
        proc = subprocess.Popen(
            prep["cmd"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            cwd=str(REPO), bufsize=1, start_new_session=True,  # 批次66: POSIX 整组可杀
            env=_child_env())
        # 训练链全 utf-8, 否则 Windows GBK 输出乱码; F5: -u/UNBUFFERED
        # 保证上游 print 立即进管道, 不再长时间空白
    except Exception as e:
        _stop_proc(gate_proc)  # 回滚门禁, 不留孤儿
        return f"训练进程启动失败: {e}"

    run_log = _new_train_log(exp)
    with _train_lock:
        run_id = _train["run_id"] + 1
        reader = threading.Thread(target=_train_reader,
                                  args=(proc, gate_proc, run_id, run_log), daemon=True)
        _train.update(state="running", proc=proc, gate=gate_proc, exp=exp,
                      recipe=prep["recipe"], epochs=prep["epochs"],
                      started_at=time.time(), exit_code=None, early_stop=False,
                      stage="准备中", bind_voice=prep["bind_voice"],
                      degraded=None, run_id=run_id, reader=reader,
                      audio_warning="", resume_round=prep.get("resume_round", 0),
                      cpu_train=bool(prep.get("cpu_train", False)),
                      log_file=str(run_log) if run_log else "",
                      interrupted=False, note="")
        _train["logs"].clear()
        # S4/S6: 不把上传音频绝对路径/音色名写进日志环, 只留可判定的启动标记
        _train["logs"].append("[CMD] gsv_finetune.py 已启动 (音频/音色参数已脱敏)")
        if prep.get("cpu_train"):
            _train["logs"].append(
                "[cpu] 本轮以 CPU 模式训练 (未检测到可用 NVIDIA 显卡), 速度会明显偏慢")
        if prep.get("resume_round"):
            _train["logs"].append(
                f"[resume] 本轮续训使用独立实验 {exp} (第 {prep['resume_round']} 次), "
                "不覆盖上一轮权重")
        if gate_err:
            _train["logs"].append(gate_err)
    _record_train_pid(proc, exp)  # F11: 供下次启动回收孤儿
    _save_train_state()           # 壳侧守卫据此在 HTTP 不可达时仍能拦截中断
    reader.start()
    return None


def _drain_train_queue() -> None:
    """reader 收尾后自动启动下一项排队训练 (在 reader 线程内调用)。"""
    attempts = len(_train_queue) + 1
    for _ in range(attempts):
        with _train_lock:
            if not _train_queue or _train["state"] in ("running", "starting"):
                return
            proc, rd = _train["proc"], _train.get("reader")
            if proc is not None and proc.poll() is None:
                return
            # 当前 reader 仍在跑 (本线程除外) 时不能起下一轮
            if rd is not None and rd.is_alive() and rd is not threading.current_thread():
                return
            item = _train_queue.pop(0)
            _train["state"] = "starting"
            _train["exp"] = item["exp"]
            _train["stage"] = "排队启动中"
            _train["started_at"] = time.time()
            _train["interrupted"] = False
            _train["note"] = ""
            _train["logs"].clear()
            _train["logs"].append(f"[queue] 开始排队任务: {item['exp']}")
        _save_train_state()
        err = _spawn_train(item["_prep"])
        if err is None:
            return
        # 2026-12-06: 引擎仍被合成/预热占用时不能丢队列 — 放回队首并延时重试,
        # 否则门禁 drain 期间抢进来的合成会让排队训练直接消失。
        retryable = ("合成" in err) or ("加载中" in err)
        tries = item.get("_retry", 0) + 1
        if retryable and tries <= 15:
            item["_retry"] = tries
            _requeue_train_after_busy(item, err)
            continue
        with _train_lock:
            _train["state"] = "failed"
            _train["exit_code"] = None
            _train["logs"].append(f"[queue] {err}")
        _save_train_state()
        _train_hold_off()   # 启动失败: 恢复合成路径, 不留门闩
        logger.warning("排队训练启动失败: %s", err)


def _requeue_train_after_busy(item: dict, err: str) -> None:
    """排队训练遇到引擎占用: 放回队首并安排一次延时重试 (同一时刻只留一个计时器)。

    门闩此时保持置位 — 训练仍待启动, 不应再放合成进来抢显存; 已抢进来的
    合成结束后重试即可成功。
    """
    global _queue_retry_armed
    with _train_lock:
        _train_queue.insert(0, item)
        if _train["state"] == "starting":
            _train["state"] = "idle"
        _train["stage"] = "等待合成结束"
        _train["logs"].append(f"[queue] 暂缓启动（{err}），稍后自动重试")
        already = _queue_retry_armed
        _queue_retry_armed = True
    _save_train_state()
    if already:
        return

    def _retry() -> None:
        global _queue_retry_armed
        with _train_lock:
            _queue_retry_armed = False
        try:
            _drain_train_queue()
        except Exception:
            logger.warning("排队训练重试失败", exc_info=True)

    timer = threading.Timer(_QUEUE_RETRY_DELAY, _retry)
    timer.daemon = True
    timer.start()


@router.post("/train/start", summary="启动声音克隆微调 (忙碌时入队)")
async def train_start(body: TrainStartReq):
    # CPU 训练默认关闭: 没有可用 NVIDIA 显卡且用户未显式允许时, 直接拦下
    # (前端也会禁用并提示, 这里兜底防绕过页面直接调接口)。
    # 顺序: 先走参数/音频/档案校验 (返回更具体的错误), 再判设备门禁。
    cuda_ok = await asyncio.to_thread(_cuda_probe)
    allow_cpu = (not cuda_ok) and _cpu_train_allowed()
    prep = _prepare_train(body, allow_cpu=allow_cpu)   # 无锁: 音频/脚本/档案校验
    if not cuda_ok and not allow_cpu:
        raise HTTPException(
            400, "未检测到可用的 NVIDIA 显卡: 如需使用 CPU 训练, 请先在训练页 "
                 "勾选「允许 CPU 训练」并确认后重试 (CPU 训练速度很慢)")
    global _train_queue_seq
    with _train_lock:
        # 2026-12-06: 合成与训练共用显存 — 有合成在跑/排队时直接拒绝 (而不是
        # 照常起训练), 否则两份模型同时驻留, 8GB 卡上双 OOM。
        try:
            from adr.models import gsv_engine as _ge
            synth_busy, synth_queued = _ge.synth_busy(), _ge.queue_depth()
        except Exception:
            synth_busy = synth_queued = 0
        if synth_busy or synth_queued:
            raise HTTPException(
                409, f"当前有 {synth_busy} 个合成任务正在运行、"
                     f"{synth_queued} 个排队, 请等合成结束后再开始训练")
        if _train_busy_locked():
            if not _train_queueable_locked():
                raise HTTPException(409, "已有训练在进行, 请先停止或等待完成")
            _train_queue_seq += 1
            item = {"id": f"q{_train_queue_seq}", "exp": prep["exp"],
                    "epochs": prep["epochs"], "recipe": prep["recipe"],
                    "bind_voice": prep["bind_voice"],
                    "cpu_train": prep.get("cpu_train", False),
                    "created_at": time.time(),
                    "_prep": prep}   # 私有: 启动参数 (不进 status 输出)
            _train_queue.append(item)
            return {"state": "queued", "queue_id": item["id"],
                    "position": len(_train_queue), "exp": prep["exp"]}
        # 占位: 只在锁内切换状态, 释放引擎/起进程都在锁外 (阻塞主因在此)
        _train["state"] = "starting"
        _train["stage"] = "准备中"
        _train["started_at"] = time.time()
        _train["interrupted"] = False
        _train["note"] = ""
    _save_train_state()  # 此刻崩溃也能在下次启动识别为异常中断

    try:
        err = await asyncio.to_thread(_spawn_train, prep)
    except Exception as e:  # 兜底: 任何未预期异常都不能把状态卡在 starting
        logger.exception("训练启动异常")
        err = f"训练进程启动失败: {e}"
    if err:
        with _train_lock:
            _train["state"] = "idle"
            _train["stage"] = ""
            _train["started_at"] = 0.0
            has_queue = bool(_train_queue)
        _save_train_state()
        # 启动失败不能让排队项永久滞留 (旧实现只把状态改回 idle, 队列要等
        # 下一次训练收尾才会被拉起) — 立即接力下一项, 失败也由它自行收尾。
        _train_hold_off()   # _spawn_train 已置门闩: 失败路径必须恢复合成
        if has_queue:
            try:
                _drain_train_queue()
            except Exception:
                logger.warning("启动排队训练失败", exc_info=True)
        # 合成占用/引擎释放失败是「现在不行」的业务状态, 用 409 让前端按提示展示
        code = 409 if err.startswith(("当前有", "无法释放", "推理引擎正在加载")) else 500
        raise HTTPException(code, err)
    return {"state": "running", "exp": prep["exp"], "epochs": prep["epochs"],
            "recipe": prep["recipe"]}


@router.post("/train/queue/cancel", summary="取消排队中的训练任务")
def train_queue_cancel(body: TrainQueueCancelReq):
    with _train_lock:
        for i, it in enumerate(_train_queue):
            if it["id"] == body.id:
                _train_queue.pop(i)
                return {"state": "canceled", "id": body.id}
    raise HTTPException(404, "排队任务不存在 (可能已开始或已取消)")



@router.get("/train/status", summary="训练状态 + 门禁曲线 + 日志尾部")
def train_status():
    # 普通 def (非 async): 要读门禁 jsonl (文件 IO), FastAPI 自动丢线程池,
    # 不占用事件循环 — 前端 2s 轮询 + 合成并发时保持响应 (P7)
    return _train_snapshot()


@router.post("/train/interrupted/ack", summary="确认「上次训练异常中断」提示")
def train_interrupted_ack():
    """前端提示过异常中断后回执, 避免每次打开控制台都重复弹。"""
    with _train_lock:
        if not _train.get("interrupted"):
            return {"state": "ok", "interrupted": False}
        _train["interrupted"] = False
        _train["note"] = ""
    _save_train_state()
    return {"state": "ok", "interrupted": False}


@router.post("/train/stop", summary="停止训练 (含门禁)")
async def train_stop():
    with _train_lock:
        proc = _train["proc"]
        if not proc or proc.poll() is not None:
            raise HTTPException(409, "当前没有进行中的训练")
        run_id = _train["run_id"]
        prev = _train["state"]
        _train["state"] = "stopped"  # 先置位, reader 收尾时不会改写成 failed
    _save_train_state()
    # 批次66: 确认进程真退出才报 stopped; 等待丢线程池, 不卡事件循环
    await asyncio.to_thread(_stop_proc, proc)
    if proc.poll() is None:
        with _train_lock:
            if _train["run_id"] == run_id and _train["state"] == "stopped":
                _train["state"] = prev
        _save_train_state()
        raise HTTPException(500, "停止训练失败: 进程仍在运行")
    return {"state": "stopped"}


# 批次99 (R4-DATA-01): 不接受 .zip — 训练素材下游按单文件探测/切片, 旧实现
# 收下 zip 但无人解压, 建档时才失败; 前端文案同步去掉 zip。
_UPLOAD_EXT = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
_UPLOAD_MAX_SIZE = 500 * 1024 * 1024      # 500MB (训练素材异常上传防呆)
_UPLOAD_MAX_DURATION = 7200.0             # 2h; 训练素材建议 5~30 分钟


def _probe_audio(path: Path) -> dict:
    """音频真伪/时长探测 (批次18 兜底): soundfile 优先, 失败回落 ffprobe
    (m4a/aac 等 libsndfile 不认的格式)。两者都失败 → 抛 ValueError 拒收。"""
    try:
        import soundfile as sf  # 批次66: 移入 try, 缺模块时走 ffprobe 回落而非 500
        info = sf.info(str(path))
        return {"duration_s": round(info.frames / info.samplerate, 1),
                "samplerate": info.samplerate, "via": "soundfile"}
    except Exception:
        pass
    exe = shutil.which("ffprobe")
    if not exe:  # GSV 仓库根通常自带
        for cand in (REPO / "third_party" / "gpt_sovits" / "ffmpeg.exe",
                     REPO / "third_party" / "gpt_sovits" / "ffprobe.exe"):
            if cand.exists():
                exe = str(cand)
                break
    if not exe:
        # 无 ffprobe 无法判定真伪 — 放行 (训练管线 ffmpeg 会再报错), 不阻塞上传
        return {"duration_s": None, "samplerate": None, "via": "none"}
    try:
        r = subprocess.run(
            [exe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True, text=True, timeout=30,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    except (subprocess.TimeoutExpired, OSError) as e:
        # 批次66: 探测超时/不可执行 → 归为 ValueError, 调用方 400 并删落盘文件
        raise ValueError(f"音频文件探测失败 (超时或探测工具不可用): {e}") from e
    try:
        return {"duration_s": round(float(r.stdout.strip()), 1),
                "samplerate": None, "via": "ffprobe"}
    except ValueError:
        raise ValueError("音频文件无法解析 (损坏或编码不支持)")


def _doctor_engine_check() -> dict:
    """批次92: 把引擎启动失败原因/降级状态并入 doctor 报告。

    引擎状态在 models 层, core.doctor 刻意不 import models (单向依赖), 因此
    这项检查由 server 层追加 — UI 一处即可看到"为什么起不来 + 怎么办"。
    """
    from adr.models import gsv_engine as g

    stage = g.stage()
    err = (g.stage_error() or "").strip()
    stalled = g.is_stalled()
    degraded = g.degraded_seconds()
    watchdog = g.watchdog_grace_sec()
    tail = " | ".join(err.splitlines()[-3:]) if err else ""
    if stalled or degraded > 0:
        return {"id": "engine", "name": "引擎运行状态", "status": "warn",
                "detail": f"卡死降级 {degraded:.0f}s (stage={stage})"
                          + (f": {tail}" if tail else ""),
                "fixable": False,
                "hint": f"超过 {watchdog:.0f}s 未恢复将自动重启进程; "
                        "仍不恢复请重启服务并运行完整诊断"}
    if stage == "failed":
        return {"id": "engine", "name": "引擎运行状态", "status": "fail",
                "detail": "启动失败" + (f": {tail}" if tail else " (无错误详情)"),
                "fixable": False,
                "hint": "按上方原因处理后重启服务; 常见为权重下载失败、"
                        "显存不足或模型文件损坏"}
    if g.is_ready():
        return {"id": "engine", "name": "引擎运行状态", "status": "ok",
                "detail": f"已就绪 (看门狗 {watchdog:.0f}s)", "fixable": False,
                "hint": None}
    return {"id": "engine", "name": "引擎运行状态", "status": "info",
            "detail": f"未加载 (stage={stage}); 首次合成会触发加载",
            "fixable": False, "hint": None}


@router.get("/system/gpus", summary="列出本机 NVIDIA 显卡 (设置页显卡选择)")
async def system_gpus():
    """只读: 返回 index/名称/显存/算力/轮子支持级别, 供启动器设置选择。"""
    from adr.core.device import list_cuda_devices

    gpus = await asyncio.to_thread(list_cuda_devices)
    return {"gpus": gpus}


@router.get("/system/doctor", summary="一键环境自检 (fix=true 自动修复可修项)")
async def system_doctor(fix: bool = False,
                        _guard: None = Depends(require_browser_safe)):
    """检测依赖/GPU/权重/档案/端口/磁盘; fix=true 时裁剪超长 ref、清理 STOP 残留。"""
    from adr.core.doctor import run_checks

    # F8: run_checks 内含 GPU 探测/ffmpeg 子进程/磁盘统计, 同步执行会冻住
    # 事件循环 (实测 ~2s), 期间 /health 与流式首包全部停摆 — 丢线程池。
    rep = await asyncio.to_thread(run_checks, fix=fix)
    rep["checks"].append(_doctor_engine_check())
    summary: dict[str, int] = {}
    for c in rep["checks"]:
        summary[c["status"]] = summary.get(c["status"], 0) + 1
    rep["summary"] = summary
    return rep


@router.post("/system/doctor", summary="一键环境自检 (POST; fix=true 自动修复可修项)")
async def system_doctor_post(fix: bool = False,
                             _guard: None = Depends(require_browser_safe)):
    """批次77: 副作用接口的 POST 别名 (浏览器跨站 GET 已由依赖拒绝)。"""
    return await system_doctor(fix)


@router.post("/train/upload", summary="上传克隆录音 (wav/mp3/flac/m4a/ogg)")
async def train_upload(file: UploadFile = File(...),
                       source_declaration: str = Form("")):
    """批次62 上传侧声音安全: ``source_declaration`` 为素材来源声明 (谁的声音/
    授权关系), 只入审计不落业务库; 建档时请在 /profiles/create 再次携带并
    传 ``consent_granted=true``。"""
    from adr.core.audit import log_event, text_fp
    orig = Path(file.filename or "audio.wav")
    ext = orig.suffix.lower()
    if ext not in _UPLOAD_EXT:
        raise HTTPException(
            415, f"不支持的格式 {ext}, 可用: {'/'.join(sorted(_UPLOAD_EXT))}")
    # S4: 落盘名只用 uuid, 不保留原文件名 (可能含人名); 原名只在响应里回显
    fname = f"{uuid.uuid4().hex}{ext}"
    dest = UPLOAD_DIR / fname
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    size = 0
    try:
        with dest.open("wb") as fh:
            while True:
                chunk = await file.read(1 << 20)
                if not chunk:
                    break
                size += len(chunk)
                if size > _UPLOAD_MAX_SIZE:
                    raise HTTPException(
                        413, f"文件超过 {_UPLOAD_MAX_SIZE // (1024 * 1024)}MB 上限"
                             " (训练素材建议 5~30 分钟)")
                fh.write(chunk)
    except BaseException:
        # 批次65 上传回滚: 客户端断连/磁盘满/取消等任何中断都删半截文件
        dest.unlink(missing_ok=True)
        raise
    if size == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, "上传内容为空")
    duration_s = samplerate = None
    try:
        # 批次87 (PERF-02): 探测含 soundfile/ffprobe 子进程, 移出事件循环
        probe = await asyncio.to_thread(_probe_audio, dest)
    except ValueError as e:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, str(e))
    duration_s, samplerate = probe["duration_s"], probe["samplerate"]
    if duration_s and duration_s > _UPLOAD_MAX_DURATION:
        dest.unlink(missing_ok=True)
        raise HTTPException(
                413, f"音频时长 {duration_s / 60:.0f} 分钟超过 "
                     f"{_UPLOAD_MAX_DURATION // 3600} 小时上限; "
                     "训练素材建议 5~30 分钟, 请裁剪后上传")
    # 批次62 上传侧审计: 不记文件名/路径 (可能含人名), 声明只记指纹
    decl = (source_declaration or "").strip()
    log_event("material_upload", ext=ext, size=size,
              decl_fp=text_fp(decl) if decl else None)
    return {"path": str(dest), "size": size, "filename": fname,
            "original_name": orig.name,
            "duration_s": duration_s, "samplerate": samplerate,
            "source_declaration": (source_declaration or "").strip()[:200]}


# ---------------------------------------------------------------------------
# 音色档案建档 (save_voice_auto 后台线程: 长音频扫段需引擎, 约 1-3 分钟)
# ---------------------------------------------------------------------------

_profile_lock = threading.Lock()
_profile_job: dict = {"state": "idle", "name": "", "message": "", "info": None,
                      "started_at": 0.0,
                      # 批次132: 每轮建档自增代号 — 超时判死后旧 worker 迟到
                      # 收尾不得覆盖新一轮 (与训练/下载 run_id 同一模式)
                      "run_id": 0}
# 建档超时 (秒): 引擎卡死/长音频扫段无进展时不能让 working 永久占位
# (占位期间所有新建档请求 409)。到点由请求/轮询侧判失败并作废旧 worker。
_PROFILE_TIMEOUT = _parse_timeout(
    os.environ.get("ADR_PROFILE_TIMEOUT"), 1800.0, "ADR_PROFILE_TIMEOUT")


def _profile_mine_locked(run_id: int) -> bool:
    """调用方须持 ``_profile_lock``: 当前建档任务是否仍属于该轮。"""
    return _profile_job["run_id"] == run_id


def _profile_expire_locked() -> None:
    """调用方须持 ``_profile_lock``: working 超过 _PROFILE_TIMEOUT 判失败。

    作废旧 worker 的方式是自增 run_id: 它之后写 message/终态都会被
    ``_profile_mine_locked`` 拦下, 不会把新一轮改回 failed/done。
    """
    if _profile_job["state"] != "working":
        return
    started = float(_profile_job.get("started_at") or 0.0)
    if started <= 0 or time.time() - started < _PROFILE_TIMEOUT:
        return
    logger.warning("建档任务超过 %.0fs 未完成, 已判失败 (迟到收尾将被忽略)",
                   _PROFILE_TIMEOUT)
    _profile_job.update(
        state="failed", info=None,
        message=f"建档超时 ({_PROFILE_TIMEOUT / 60:.0f} 分钟未完成), 请重试",
        run_id=_profile_job["run_id"] + 1)


def profile_busy(name: str) -> bool:
    """该音色名是否正被后台训练/建档占用 (供删除档案做 409 保护)。"""
    with _train_lock:
        if _train["state"] in ("starting", "running") and (
                _train.get("bind_voice") == name or _train.get("exp") == name):
            return True
        for it in _train_queue:
            if it.get("bind_voice") == name or it.get("exp") == name:
                return True
    with _profile_lock:
        _profile_expire_locked()
        if _profile_job["state"] == "working" and _profile_job.get("name") == name:
            return True
    return False


class ProfileCreateReq(BaseModel):
    name: str
    audio_path: str
    prompt_text: str = ""
    style: str = ""
    language: str = "zh"           # 批次53: 参考音频语种 → 语言默认联动面
    # 批次62 上传侧声音安全: 声纹属个人敏感信息, 建档必须声明来源并勾选权利人同意
    source_declaration: str = ""
    consent_granted: bool = False


def _profile_worker(name: str, audio_path: str, prompt_text: str, style: str,
                    language: str = "zh", source: str = "",
                    consent: dict | None = None,
                    run_id: int | None = None) -> None:
    from adr.models import voice_library

    # run_id=None: 兼容旧调用方 (测试/内部), 采用当前轮次; 指定轮次时先校验
    # 是否已被超时/新任务取代 — 是则整个 worker 直接让位。
    with _profile_lock:
        if run_id is None:
            run_id = _profile_job["run_id"]
        elif not _profile_mine_locked(run_id):
            return
    current_run = int(run_id)

    def _prog(msg: str) -> None:
        with _profile_lock:
            if _profile_mine_locked(current_run):
                _profile_job["message"] = msg

    try:
        vdir, info = voice_library.save_voice_auto(
            name, audio_path, prompt_text, progress=_prog, style=style,
            language=language, source=source, consent=consent)
        with _profile_lock:
            if not _profile_mine_locked(current_run):
                return   # 已超时判死/已开新一轮: 结果丢弃, 不覆盖状态
            _profile_job.update(state="done", info={**info, "path": str(vdir)},
                                message=f"建档完成: {name}")
        # v1.3.x: 首个档案建好即补跑本机采样, 新用户不必等下次启动
        from adr.models.gsv_engine import try_schedule_profile
        try_schedule_profile()
    except Exception as e:
        # S6: 档案名可能是人名 — 日志只留指纹, 与审计口径一致
        from adr.core.audit import text_fp
        logger.exception("控制台建档失败 (profile_fp=%s)", text_fp(name))
        with _profile_lock:
            if _profile_mine_locked(current_run):
                _profile_job.update(state="failed", message=str(e))


@router.post("/profiles/create", summary="从录音新建音色档案 (后台扫段选优)")
async def profile_create(body: ProfileCreateReq):
    from adr.models import voice_library
    # 批次41a: 档案名直接拼档案库路径, 清洗后仍可能残留 ".." (穿越成分),
    # 先做单段纯名校验 (400 + code=profile_invalid), 再查音频存在性
    name = (body.name or "我的声音").strip()
    name = "".join(c for c in name if c not in '\\/:*?"<>|') or "我的声音"
    if not is_safe_name(name):
        raise ProfileNameInvalid(name)
    audio = _resolve_upload_audio(body.audio_path)
    # 批次62 上传侧声音安全: 声纹建档需声音权利人单独同意 (不信任客户端
    # 传入的同意结构, 服务端按声明重组后落 meta/审计)
    if not body.consent_granted:
        raise HTTPException(
            422, "未获得声音权利人同意, 无法建档 (声纹属个人敏感信息); "
                 "请确认你已获授权后传 consent_granted=true")
    decl = (body.source_declaration or "").strip()
    consent = {"granted": True,
               "at": datetime.now().astimezone().isoformat(timespec="seconds"),
               "statement": decl[:200]}
    from adr.core.audit import log_event, text_fp
    # 审计脱敏: 档案名可能含人名, 只记指纹 (与素材上传"不记文件名"同一边界)
    log_event("voice_enroll",
              name_fp=text_fp(name) if name else None,
              decl_fp=text_fp(decl) if decl else None)
    if name in voice_library.list_voices():
        raise HTTPException(409, f"已存在同名声音「{name}」, 请换一个名字")
    with _profile_lock:
        _profile_expire_locked()   # 上一轮卡死超时 → 允许本次重新发起
        if _profile_job["state"] == "working":
            raise HTTPException(409, "已有建档任务在进行, 请稍候")
        run_id = _profile_job["run_id"] + 1
        _profile_job.update(state="working", name=name, message="准备中…",
                            info=None, started_at=time.time(), run_id=run_id)
    threading.Thread(target=_profile_worker,
                     args=(name, str(audio), body.prompt_text.strip(),
                           body.style.strip(),
                           (body.language or "zh").lower().strip(),
                           decl, consent, run_id),
                     daemon=True).start()
    return {"state": "working", "name": name}


@router.get("/profiles/create/status", summary="建档进度")
async def profile_create_status():
    with _profile_lock:
        _profile_expire_locked()   # 轮询侧同样纠正"永久 working"
        return {
            "state": _profile_job["state"],
            "name": _profile_job["name"],
            "message": _profile_job["message"],
            "info": _profile_job["info"],
            "elapsed_sec": (round(time.time() - _profile_job["started_at"], 1)
                            if _profile_job["state"] == "working" else None),
        }


# ---------------------------------------------------------------------------
# 预训练模型管理 (adr.models.hub + adr.cli model download 子进程)
# ---------------------------------------------------------------------------

@router.get("/models", summary="预训练模型清单 + 本地缓存状态")
async def models_list():
    from adr.models.hub import PRETRAINED_REGISTRY, get_hub
    hub = get_hub()
    items = [{
        "name": i.name,
        "filename": i.filename,
        "category": i.category,
        "description": i.description,
        "version": i.version,
        "size_mb": round(i.size_mb),
        "downloaded": hub.is_downloaded(i.name),
    } for i in PRETRAINED_REGISTRY.values()]
    return {"models": items, "cache_dir": str(hub.cache_dir)}


_dl_lock = threading.Lock()
_dl: dict = {"state": "idle", "proc": None, "name": "", "percent": None,
             "exit_code": None, "started_at": 0.0, "logs": deque(maxlen=200),
             # 速度/剩余时间预估 (多线程下载器进度行解析; 未知为 None)
             "speed_mbps": None, "eta_sec": None,
             "downloaded_mb": None, "total_mb": None,
             # 批次132 修复: 每轮下载自增代号 — 取消后立刻重下时, 上一轮的
             # reader/watchdog 迟到收尾不得覆盖新一轮的状态 (旧实现会把
             # 正在下载的新任务误标成 failed, 且新 reader 因状态已变不再置 done)
             "run_id": 0}


def _dl_mine_locked(run_id: int) -> bool:
    """调用方须持 ``_dl_lock``: 当前状态是否仍属于该轮下载。"""
    return _dl["run_id"] == run_id


_TQDM_RE = re.compile(r"(\d{1,3})%")
# 新版多线程下载器进度行: "[dl] 42.3% 320.5/1024.0 MB 2.50 MB/s ETA 00:04:10"
_DL_PCT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)%")
_DL_SPEED_RE = re.compile(r"([\d.]+)\s*MB/s")
_DL_ETA_RE = re.compile(r"ETA\s+(\d+(?::\d+){1,2})")
_DL_MB_RE = re.compile(r"([\d.]+)/([\d.]+)\s*MB")


def _dl_eta_to_sec(txt: str) -> int | None:
    """'mm:ss' / 'h:mm:ss' → 秒。"""
    try:
        parts = [int(x) for x in txt.split(":")]
    except (TypeError, ValueError):
        return None
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    return None


def _dl_parse_progress(line: str) -> dict:
    """从下载日志行解析 {percent, speed_mbps, eta_sec, downloaded_mb, total_mb}。"""
    out: dict = {}
    m = _DL_PCT_RE.search(line)
    if m:
        try:
            out["percent"] = round(float(m.group(1)), 1)
        except ValueError:
            pass
    m = _DL_SPEED_RE.search(line)
    if m:
        try:
            out["speed_mbps"] = float(m.group(1))
        except ValueError:
            pass
    m = _DL_ETA_RE.search(line)
    if m:
        sec = _dl_eta_to_sec(m.group(1))
        if sec is not None:
            out["eta_sec"] = sec
    m = _DL_MB_RE.search(line)
    if m:
        try:
            out["downloaded_mb"] = float(m.group(1))
            out["total_mb"] = float(m.group(2))
        except ValueError:
            pass
    return out
# 批次100 (P2-05): 下载超时看门狗 — 镜像停滞/DNS 挂起时自动放弃,
# 不再让「正在下载」永久占位 (ADR_MODEL_DL_TIMEOUT 秒, 默认 30 分钟)。
MODEL_DL_TIMEOUT = _parse_timeout(
    os.environ.get("ADR_MODEL_DL_TIMEOUT"), 1800.0, "ADR_MODEL_DL_TIMEOUT")


def _dl_watchdog(proc: subprocess.Popen, run_id: int) -> None:
    """超过 MODEL_DL_TIMEOUT 仍未退出则整树终止并把状态落到 failed。"""
    try:
        proc.wait(timeout=MODEL_DL_TIMEOUT)
        return
    except subprocess.TimeoutExpired:
        pass
    except Exception:
        return
    with _dl_lock:
        if _dl["state"] != "downloading" or not _dl_mine_locked(run_id):
            return  # 已被取消/已完成/已换轮, 不覆盖终态
        _dl["state"] = "failed"
        _dl["exit_code"] = -1
        _dl["logs"].append(
            f"下载超过 {MODEL_DL_TIMEOUT:.0f}s 未完成, 已自动中止")
    logger.warning("模型下载超时 (%.0fs), 已终止 pid=%s",
                   MODEL_DL_TIMEOUT, proc.pid)
    _kill_tree(proc)


def _dl_reader(proc: subprocess.Popen, run_id: int) -> None:
    rc = None
    try:
        for line in proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            with _dl_lock:
                if not _dl_mine_locked(run_id):
                    continue   # 旧一轮: 不污染新一轮的日志/进度
                _dl["logs"].append(line)
                _dl.update(_dl_parse_progress(line))
                if _dl["percent"] is None:
                    m = _TQDM_RE.search(line)
                    if m:
                        _dl["percent"] = int(m.group(1))
        rc = proc.wait()
    except Exception:
        # F9: 管道异常时也必须落地终态, 否则下载面板永远 downloading
        logger.warning("模型下载日志读取异常", exc_info=True)
        try:
            rc = proc.wait(timeout=5)
        except Exception:
            rc = None
    with _dl_lock:
        if not _dl_mine_locked(run_id):
            return   # 已被取消后重下: 新一轮自行收尾, 本线程只做管道回收
        _dl["exit_code"] = rc
        if _dl["state"] == "downloading":
            _dl["state"] = "done" if rc == 0 else "failed"
            if rc == 0:
                _dl["percent"] = 100


class ModelDownloadReq(BaseModel):
    name: str
    force: bool = False


@router.post("/models/download", summary="后台下载预训练模型")
async def models_download(body: ModelDownloadReq):
    from adr.models.hub import PRETRAINED_REGISTRY, download_urls, get_hub
    if body.name not in PRETRAINED_REGISTRY:
        raise HTTPException(404, f"未知模型: {body.name}")
    if get_hub().is_downloaded(body.name) and not body.force:
        return {"state": "already", "name": body.name}
    with _dl_lock:
        if _dl["state"] == "downloading":
            raise HTTPException(409, "已有下载在进行")
        info = PRETRAINED_REGISTRY[body.name]
        target = get_hub().cache_dir / info.filename
        try:
            from adr.core import settings_store
            threads = int(settings_store.get_settings()["download"]["threads"])
        except Exception:  # noqa: BLE001 - 设置读不到按默认 4 路
            threads = 4
        # 直接以文件路径启动纯标准库下载器 (不 import adr → 不加载 torch),
        # 点击下载后秒级出进度, 不再空等 CLI 启动几十秒
        cmd = [sys.executable, "-u", str(REPO / "adr" / "core" / "downloader.py"),
               "--name", body.name, "--dest", str(target),
               "--sha256", info.sha256 or "", "--threads", str(threads),
               "--size-mb", str(info.size_mb)]
        for u in download_urls(info):
            cmd += ["--url", u]
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
                cwd=str(REPO), bufsize=1,
                env=_child_env(),  # 过滤接口密钥等敏感环境变量
                start_new_session=True)  # 批次99 (P3-04): 与训练/门禁一致, POSIX 整组可杀
        except Exception as e:
            raise HTTPException(500, f"下载进程启动失败: {e}")
        run_id = _dl["run_id"] + 1
        _dl.update(state="downloading", proc=proc, name=body.name,
                   percent=None, exit_code=None, started_at=time.time(),
                   speed_mbps=None, eta_sec=None,
                   downloaded_mb=None, total_mb=None, run_id=run_id)
        _dl["logs"].clear()
    threading.Thread(target=_dl_reader, args=(proc, run_id), daemon=True).start()
    threading.Thread(target=_dl_watchdog, args=(proc, run_id), daemon=True).start()
    return {"state": "downloading", "name": body.name}


@router.post("/models/download/cancel", summary="取消模型下载")
async def models_download_cancel():
    """批次100 (P2-05): 用户主动取消 — 整树终止后状态记 cancelled。"""
    with _dl_lock:
        proc = _dl["proc"]
        if _dl["state"] != "downloading" or proc is None:
            return {"state": _dl["state"]}
        _dl["state"] = "cancelled"
        _dl["logs"].append("用户取消下载")
    _kill_tree(proc)
    return {"state": "cancelled"}


@router.get("/models/download/status", summary="模型下载进度")
async def models_download_status():
    with _dl_lock:
        return {
            "state": _dl["state"],
            "name": _dl["name"],
            "percent": _dl["percent"],
            "speed_mbps": _dl["speed_mbps"],
            "eta_sec": _dl["eta_sec"],
            "downloaded_mb": _dl["downloaded_mb"],
            "total_mb": _dl["total_mb"],
            "exit_code": _dl["exit_code"],
            "elapsed_sec": (round(time.time() - _dl["started_at"], 1)
                            if _dl["state"] == "downloading" else None),
            "log_tail": list(_dl["logs"])[-30:],
        }


_MODEL_CHUNK = 1024 * 1024


def _model_target(name: str) -> Path:
    from adr.models.hub import PRETRAINED_REGISTRY, get_hub
    if name not in PRETRAINED_REGISTRY:
        raise HTTPException(404, f"未知模型: {name}")
    return get_hub().cache_dir / PRETRAINED_REGISTRY[name].filename


@router.post("/models/{name}/verify", summary="校验本地模型文件 SHA256")
async def models_verify(name: str):
    from adr.models.hub import PRETRAINED_REGISTRY
    info = PRETRAINED_REGISTRY.get(name)
    target = _model_target(name)
    if not target.is_file():
        raise HTTPException(404, "本地未找到该模型文件")

    def _digest() -> tuple[str, int]:
        sha = hashlib.sha256()
        size = 0
        with open(target, "rb") as f:
            for chunk in iter(lambda: f.read(_MODEL_CHUNK), b""):
                sha.update(chunk)
                size += len(chunk)
        return sha.hexdigest(), size

    # 大文件哈希放到线程里, 不阻塞事件循环 (合成/进度轮询保持响应)
    actual, size = await asyncio.to_thread(_digest)
    if not info.sha256:  # 注册表无官方校验值: 只做存在性+体积检查
        return {"ok": size > 1024, "checked": "size", "sha256": actual,
                "expected": None, "size_bytes": size}
    return {"ok": actual == info.sha256, "checked": "sha256", "sha256": actual,
            "expected": info.sha256, "size_bytes": size}


@router.delete("/models/{name}", summary="删除本地模型缓存")
async def models_delete(name: str):
    target = _model_target(name)
    with _dl_lock:
        if _dl["state"] == "downloading" and _dl["name"] == name:
            raise HTTPException(409, "该模型正在下载, 请稍后再删")
    removed = 0
    for p in (target, target.with_suffix(target.suffix + ".part")):
        if not p.is_file():
            continue
        try:
            p.unlink()
        except OSError as e:
            # Windows 下引擎/训练/杀软可能正持有句柄: 500 堆栈对用户无意义
            raise HTTPException(
                409, f"模型文件正被占用, 请先停止引擎或下载后重试: {e}")
        removed += 1
    return {"state": "deleted" if removed else "absent", "name": name}


def _model_import_cap(info) -> int:
    """模型导入的上传总量上限: 以注册表体积为基准留 25% 余量。

    路由层没有全局 body 上限 (分段上传被中间件跳过), 循环里不累计就会
    被无鉴权客户端无限写入直到写满磁盘。
    """
    try:
        mb = float(getattr(info, "size_mb", 0) or 0)
    except (TypeError, ValueError):
        mb = 0.0
    if mb <= 0:
        mb = 4096.0
    return int(mb * 1.25 * (1 << 20)) + (16 << 20)


@router.post("/models/{name}/import", summary="导入本地权重 (离线恢复, SHA256 校验)")
async def models_import(name: str, file: UploadFile = File(...)):
    from adr.models.hub import PRETRAINED_REGISTRY
    info = PRETRAINED_REGISTRY.get(name)
    target = _model_target(name)
    if Path(file.filename or "").name != info.filename:
        raise HTTPException(400, f"文件名不匹配: 该模型应为 {info.filename}")
    with _dl_lock:
        if _dl["state"] == "downloading":
            raise HTTPException(409, "已有下载在进行")

    # 原子写入: 先落 .part, 校验通过才 os.replace, 失败不破坏已有文件
    part = target.with_suffix(target.suffix + ".part")
    sha = hashlib.sha256()
    total = 0
    cap = _model_import_cap(info)
    try:
        with open(part, "wb") as out:
            while True:
                chunk = await file.read(_MODEL_CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                if total > cap:
                    raise HTTPException(
                        413, f"文件超过上限 {cap // (1 << 20)} MB, 已中止写入")
                sha.update(chunk)
                out.write(chunk)
        actual = sha.hexdigest()
        if total <= 1024:
            raise HTTPException(400, "文件过小, 不是有效权重")
        if info.sha256 and actual != info.sha256:
            raise HTTPException(
                400,
                f"SHA256 校验失败: 期望 {info.sha256[:12]}…, 实际 {actual[:12]}…")
        os.replace(part, target)
    except HTTPException:
        part.unlink(missing_ok=True)
        raise
    except Exception as e:
        part.unlink(missing_ok=True)
        raise HTTPException(500, f"导入失败: {e}")
    return {"state": "imported", "name": name, "size_bytes": total,
            "verified": bool(info.sha256), "sha256": actual}


# ---------------------------------------------------------------------------
# 退出回收 (批次90 / R3-LIFE-01)
# ---------------------------------------------------------------------------

def stop_background_procs() -> None:
    """服务退出时回收训练/门禁/下载子进程 (可重复调用)。

    这些子进程以 ``start_new_session=True`` 起 (POSIX setsid / Windows 独立
    进程组), 父进程退出不会传导终止信号 — 不主动回收就会留下孤儿训练继续
    写输出目录并占住 GPU 显存, 下次训练直接 OOM。由 FastAPI lifespan 的
    shutdown 阶段与 atexit 兜底调用。
    """
    with _train_lock:
        procs = [_train["proc"], _train.get("gate")]
    with _dl_lock:
        procs.append(_dl["proc"])
    try:
        from adr.server import components_api
        components_api.stop_background_proc()
    except Exception:
        logger.warning("退出回收积木任务失败", exc_info=True)
    for p in procs:
        try:
            _stop_proc(p)
        except Exception:
            logger.warning("退出回收子进程失败 pid=%s",
                           getattr(p, "pid", None), exc_info=True)


# ---------------------------------------------------------------------------
# 静态控制台页 (同源挂载: 无 CORS, 浏览器可直达)
# ---------------------------------------------------------------------------

def register_pages(app) -> None:
    """把静态控制台页挂到服务根: / → index, /pro, /easy, /call, /settings。

    2026-12-20: 静态页/JS/CSS 一律 no-store。此前无缓存头, 覆盖安装升级后
    WebView2 按 Last-Modified 启发式缓存直接命中旧 pro/easy.html/js (新版本
    页面仍按旧 URL 加载), 用户看到的是没有多段上传/新功能的老界面。
    """
    _no_store = {"Cache-Control": "no-store, max-age=0", "Pragma": "no-cache"}

    @app.get("/", include_in_schema=False)
    async def _index():
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html",
                            headers=_no_store)

    @app.get("/pro", include_in_schema=False)
    async def _pro():
        return FileResponse(STATIC_DIR / "pro.html", media_type="text/html",
                            headers=_no_store)

    @app.get("/easy", include_in_schema=False)
    async def _easy():
        return FileResponse(STATIC_DIR / "easy.html", media_type="text/html",
                            headers=_no_store)

    @app.get("/call", include_in_schema=False)
    async def _call():
        return FileResponse(STATIC_DIR / "call.html", media_type="text/html",
                            headers=_no_store)

    @app.get("/settings", include_in_schema=False)
    async def _settings():
        return FileResponse(STATIC_DIR / "settings.html", media_type="text/html",
                            headers=_no_store)

    @app.get("/components", include_in_schema=False)
    async def _components():
        return FileResponse(STATIC_DIR / "components.html", media_type="text/html",
                            headers=_no_store)

    # 批次54: 控制台中英文切换运行时 (页面统一引用 /i18n.js, 同源不撞 CSP)
    @app.get("/i18n.js", include_in_schema=False)
    async def _i18n_js():
        return FileResponse(STATIC_DIR / "i18n.js", media_type="application/javascript",
                            headers=_no_store)

    # 批次54: 各页字典 /i18n-easy.js /i18n-pro.js /i18n-call.js /i18n-settings.js (白名单, 缺文件 404)
    @app.get("/i18n-{page}.js", include_in_schema=False)
    async def _i18n_dict_js(page: str):
        if page not in ("easy", "pro", "call", "index", "settings", "components"):
            raise HTTPException(status_code=404)
        f = STATIC_DIR / f"i18n-{page}.js"
        if not f.is_file():
            raise HTTPException(status_code=404)
        return FileResponse(f, media_type="application/javascript",
                            headers=_no_store)

    # UI 主题层运行时 (default/classic 双主题, 缺省 default; 页面 <head> 同步引用防闪烁)
    @app.get("/theme.js", include_in_schema=False)
    async def _theme_js():
        return FileResponse(STATIC_DIR / "theme.js", media_type="application/javascript",
                            headers=_no_store)

    # 统一外壳层: 顶栏 / 全局导航 / 文档抽屉 (各页 </head> 前引用, 覆盖页面排版)
    @app.get("/app-shell.css", include_in_schema=False)
    async def _app_shell_css():
        return FileResponse(STATIC_DIR / "app-shell.css", media_type="text/css",
                            headers=_no_store)

    @app.get("/app-shell.js", include_in_schema=False)
    async def _app_shell_js():
        return FileResponse(STATIC_DIR / "app-shell.js", media_type="application/javascript",
                            headers=_no_store)

    # 界面音效 (与桌面壳 desktop/src/assets/sfx 同一套, 白名单防目录穿越)
    _sfx_names = ("enter", "ok", "err", "warn", "notify")

    @app.get("/assets/sfx/{name}.wav", include_in_schema=False)
    async def _sfx(name: str):
        if name not in _sfx_names:
            raise HTTPException(status_code=404)
        f = STATIC_DIR / "assets" / "sfx" / f"{name}.wav"
        if not f.is_file():
            raise HTTPException(status_code=404)
        return FileResponse(f, media_type="audio/wav", headers=_no_store)
