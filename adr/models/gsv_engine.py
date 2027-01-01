"""GPT-SoVITS 官方预训练套壳引擎 (保底路线 - 说话克隆腿)。

定位: 零样本音色克隆 TTS 基线 (5 秒参考音频 → 克隆朗读)。
与 DiffSinger 引擎互补: 那个管唱歌, 这个管说话。

权重 (HF lj1995/GPT-SoVITS):
- s1bert25hz-2kh-longer-epoch=68e-step=50232.ckpt (GPT 语义)
- s2G488k.pth / s2D488k.pth (VITS 声学)
- chinese-hubert-base / chinese-roberta-wwm-ext-large (特征)

设计注记 (不能完全抄, 快速克隆优势不能丢):
- 引擎只做推理保底; 数据预处理 / QLoRA 微调 / WebUI 流程仍是 ADR 自己的
- GPT-SoVITS 官方支持 s1/s2 微调, 后续可由 ADR 训练管线接管定制音色
"""
from __future__ import annotations

import contextlib
import io
import logging
import math
import os
import pickle
import re
import sys
import threading
import time
import zipfile
from collections import OrderedDict
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass
from pathlib import Path

from adr.core import settings
from adr.core.audit import log_event
from adr.core.exceptions import EngineLoadingError, EngineStalledError
from adr.core.scheduler import SynthesisScheduler
from adr.models.gsv_coalescer import _Coalescer

# 批次26: 段缓存拆至 gsv_runtime, 此处 re-export 保持既有访问面不变
# (tests 直接用 gsv_engine._SEG_CACHE / _seg_cache_clear 等)
from adr.models.gsv_runtime import (  # noqa: F401
    _SEG_CACHE,
    _seg_cache_clear,
    _seg_cache_enabled,
    _seg_cache_get,
    _seg_cache_key,
    _seg_cache_put,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
GSV_DIR = REPO_ROOT / "third_party" / "gpt_sovits"

# Track B 收口: chdir 是进程级全局状态, GSV third_party 代码用相对路径
# 定位权重, chdir 无法消除, 只能串行化整个 chdir 窗口 — 否则线程 A 刚
# 进入 GSV 上下文, 线程 B 的 finally 恢复 cwd 会把 A 踩进错误目录。
# RLock: synthesize_stream 的 _gsv_context 内嵌套 _ensure_weights 再开
# _gsv_context, 必须可重入。
_CHDIR_LOCK = threading.RLock()

# 批次82 (#1): 流式消费端断连后的清理预算。producer 可能卡在上游 run() 里
# 迟迟不退出, 消费端不能无限期等 _DONE (旧实现 q.get() 无超时 + join(30)
# 超时后直接返回, worker 仍持引擎锁存活)。超时即标记引擎降级, 下次重建模型。
_STREAM_DRAIN_SEC = 30.0
# 复审 #6: 流式音频块队列背压上限 — 消费端停摆最多等这么久即判卡死 (防内存堆积+防持锁死等)
_STREAM_QUEUE_WAIT_SEC = 60.0
_STREAM_JOIN_SEC = 5.0

# 批次86 (CON-01): 引擎锁等待上限。卡死的 worker 会长期持有 _lock, 旧实现用
# 无超时 ``with self._lock`` → 后续请求全部永久排队, 表现为全站假死。
# 超时统一转 EngineStalledError (503 可重试), 进程保持可响应。
_LOCK_WAIT_SEC = 55.0
# 批次86 (CON-01): 流式消费端静默上限 — 上游 run() 这么久没有产出即判定卡死,
# 主动取消 + 降级, 让 finally 里的 _mark_stalled 能真正执行到。
_STREAM_IDLE_SEC = 120.0

# 批次90 (R3-CON-01): 合批 future 等待上限。合批 worker 卡在上游 run() 时
# future 永不完成, 旧实现 ``.result()`` 无超时 → 请求线程与准入槽永久挂起
# (anyio 线程池被逐个耗尽)。这里兜"future 永不完成"这一半; 单纯慢请求不会
# 走到 — 整轮拿不到 _engine_lock 时 55s 内已经 503。
_COALESCE_WAIT_SEC = 600.0

# 批次94 (R3-CON-02): 非流式 solo 合成静默上限。上游 run() 卡死时同步调用会让
# 请求线程永久停在 run() 里, 既不置降级标记, 看门狗与 /readyz 也全盲。这里把
# 调用挪到 daemon 线程 + 有界等待; 上限与合批 future 对齐, 长文本正常合成不受
# 影响 (超过该时长仍无返回视为上游卡死)。
_NONSTREAM_IDLE_SEC = 600.0

# 批次90 (R3-OBS-01 / CON-01): 进程级看门狗。卡死 worker 同时持有 _lock 与
# _CHDIR_LOCK, Python 线程无法安全强杀 → 进程内重建永远拿不到锁, 全站永久
# 503。唯一可靠收口是交给外部守护重启 (Docker restart policy / 桌面壳
# supervise 检测到退出后自动拉起)。ADR_ENGINE_WATCHDOG_SEC 为降级容忍秒数,
# 0 = 关闭; 看门狗只由服务入口启动, 库/测试调用不启用。
_WATCHDOG_POLL_SEC = 15.0
_WATCHDOG_DEFAULT_SEC = 300.0
_WATCHDOG_EXIT_CODE = 75          # EX_TEMPFAIL: 与崩溃退出码区分, 便于排障
_WATCHDOG_LOCK = threading.Lock()
_WATCHDOG_STARTED = False

# 批次87 (SEC-02): 权重安全校验结果缓存。旧实现每个带 t2s_weights/vits_weights
# 的请求都在线程池里整文件 torch.load + 慢路径 f.read() (峰值 2× 文件体积),
# 稳态调用/并发几次即 OOM。与 _ensure_weights 同一指纹 (路径 + mtime_ns +
# size): 文件被换掉指纹变化 → 自动重校验, 不会漏检。
_WEIGHTS_CHECKED: OrderedDict[tuple[str, int, int], None] = OrderedDict()
_WEIGHTS_CHECKED_LOCK = threading.Lock()
_WEIGHTS_CHECKED_MAX = 256


def is_cuda_oom(e: BaseException) -> bool:
    """异常是否 torch CUDA OOM (批次57 兼容性第二批)。不引 torch —
    按类型名 + 模块前缀判定, 供 API 层零成本分流 (引擎进程 torch 必已加载)。"""
    return (type(e).__name__ == "OutOfMemoryError"
            and getattr(type(e), "__module__", "").startswith("torch"))


def resolve_runtime_device(device: str) -> str:
    """设备可用性优先于用户选择 (批次122): 要求 cuda 但 CUDA 不可用时回落 cpu。

    CPU 包 + 设置中心里选了 "CUDA" 是必崩组合: GSV 的 ``init_t2s_weights`` 用
    ``torch.load(..., map_location=self.configs.device)`` 反序列化权重, CUDA
    不可用时 torch 直接抛 "Attempting to deserialize object on a CUDA device"
    (2026-11-14 实机首启报错)。这里只降不升: cpu 设置永不被改成 cuda。
    """
    if not str(device).startswith("cuda"):
        return device
    try:
        import torch
        if not torch.cuda.is_available():
            logging.getLogger("adr").warning(
                "[gpu] 配置要求 CUDA, 但当前轮子 (torch %s) 的 CUDA 不可用 — 已回落 CPU"
                " (CPU 包或驱动缺失时不要在设置里选 CUDA)", torch.__version__)
            return "cpu"
        # P106/P104 等 Pascal 卡配 CUDA 12.8+ 轮子时 is_available() 仍为 True,
        # 但没有 sm_61 的 SASS → 第一个 kernel 即崩; 以轮子架构对账为准。
        from adr.core.device import cuda_callable, probe_gpu_compat
        if cuda_callable():
            return device
        _why = probe_gpu_compat().get("reason") or "当前轮子不含该卡的编译架构"
        logging.getLogger("adr").warning(
            "[gpu] 检测到 CUDA 设备但无法调用: %s — 已回落 CPU", _why)
    except Exception:
        logging.getLogger("adr").warning("[gpu] torch 不可用 — 已回落 CPU")
    return "cpu"


def _half_supported_on_cuda() -> bool:
    """当前 GPU 是否支持 fp16 推理 (Maxwell 5.x 不支持, 见 GPU_ARCHS)。"""
    try:
        import torch

        from adr.core.device import describe_arch
        cap = torch.cuda.get_device_capability(0)
        meta = describe_arch((int(cap[0]), int(cap[1])))
        return bool(meta.get("fp16", True))
    except Exception:
        return True


def _is_cuda_runtime_error(e: BaseException) -> bool:
    """是否 GPU/CUDA 运行时不可用类异常 (OOM 除外 — OOM 需用户降负载而非降 CPU)。"""
    if is_cuda_oom(e):
        return False
    msg = str(e).lower()
    return any(k in msg for k in (
        "cuda", "no kernel image", "cudnn", "cublas", "cufft",
        "not compiled with", "deserialize object on a cuda",
        "not implemented for 'half'", "device-side assert",
    ))


_OOM_STREAK_LOCK = threading.Lock()
_OOM_LAST_AT = 0.0
_OOM_STREAK = 0
# 连续 OOM 自愈窗口: 120s 内累计 3 次 → 重置模型 (碎片/池膨胀只能靠重建)。
_OOM_RESET_WINDOW_SEC = 120.0
_OOM_RESET_THRESHOLD = 3


def _maybe_reset_after_oom() -> bool:
    """连续 OOM 达阈值时重置引擎 (自愈); 返回是否触发重置。

    仅在窗口内累计计数, 单次偶发 OOM 仍走原来的"释放缓存 + 503 提示"。
    重置用 1s 锁等待: OOM 请求必须快速返回, 抢不到锁 (命中其他合成) 就跳过,
    由下一次 OOM 或用户手动重启处理。
    """
    global _OOM_LAST_AT, _OOM_STREAK
    now = time.monotonic()
    with _OOM_STREAK_LOCK:
        if now - _OOM_LAST_AT <= _OOM_RESET_WINDOW_SEC:
            _OOM_STREAK += 1
        else:
            _OOM_STREAK = 1
        _OOM_LAST_AT = now
        streak = _OOM_STREAK
        if streak < _OOM_RESET_THRESHOLD:
            return False
        _OOM_STREAK = 0
    try:
        return bool(reset_engine("cuda_oom_streak", wait_sec=1.0))
    except Exception as exc:
        logging.getLogger("adr").warning("[oom] 自动重置引擎失败: %s", exc)
        return False


def handle_cuda_oom(e: BaseException) -> str:
    """CUDA OOM 统一善后 (单点): 立即 empty_cache 释放碎片显存 — 否则显存
    碎片化后后续请求持续 OOM; 落警告日志; 返回用户可读提示 (API 层包 503/cuda_oom)。"""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    logging.getLogger("adr").warning(
        "[oom] CUDA 显存不足: %s — 已自动释放缓存",
        (str(e).splitlines() or [""])[0])
    if _maybe_reset_after_oom():
        logging.getLogger("adr").warning(
            "[oom] 连续 %d 次显存不足: 已重置引擎, 下次请求重建模型以清理碎片",
            _OOM_RESET_THRESHOLD)
    return ("GPU 显存不足 (CUDA out of memory): 已自动释放缓存。"
            "建议缩短合成文本、避免并发请求, 或在 设置 → 高级 → 设备 改为 cpu 后重试。")


# 批次74: 英文 G2P 离线依赖 (build_runtime 4c 随包到 python/nltk_data)
_NLTK_RESOURCES = ("corpora/cmudict", "taggers/averaged_perceptron_tagger_eng")

NLTK_MISSING_MESSAGE = (
    "英文合成依赖的 NLTK 语料缺失 (cmudict / averaged_perceptron_tagger): "
    "安装包未随附且当前离线、无法自动下载。请联网后重启应用自动补齐, "
    "或改用完整版安装包; 中文 / 日文 / 粤语合成不受影响。")


def nltk_missing_reason() -> str:
    """英文 G2P 依赖的 nltk 语料是否随包 (批次74)。齐全返回 "", 否则返回缺失清单。
    只查本地 nltk_data — 不联网、不抛异常 (供启动期体检与 API 层复用)。"""
    try:
        import nltk
    except Exception:
        return "nltk 未安装"
    missing = []
    for res in _NLTK_RESOURCES:
        try:
            nltk.data.find(res)
        except Exception:
            missing.append(res)
    return ", ".join(missing)


def is_nltk_missing(e: BaseException) -> bool:
    """异常是否由 nltk 语料缺失导致 (批次74)。按类型名 + 资源名判定,
    不 import nltk — 供 API 层零成本分流。"""
    if type(e).__name__ != "LookupError":
        return False
    msg = str(e).lower()
    return any(k in msg for k in ("cmudict", "averaged_perceptron", "nltk"))


def _nvidia_driver_version() -> str | None:
    """nvidia-smi 查驱动版本 (批次57, 零依赖): 驱动未装/不在 PATH → None。
    排障关键: "驱动已装但 CUDA 不可用" = 驱动版本低于 torch 轮子所需。"""
    import subprocess
    try:
        kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, **kw)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip().splitlines()[0].strip() or None
    except Exception:
        pass
    return None


def _weights_max_bytes() -> int:
    """权重文件大小上限 (批次86 / SEC-01): ADR_TTS_WEIGHTS_MAX_MB, 默认 2048MB。
    GSV 权重常见 500MB~1.5GB, 留足余量; 超限只可能是误传/攻击。"""
    try:
        mb = int(os.environ.get("ADR_TTS_WEIGHTS_MAX_MB", "2048"))
    except ValueError:
        mb = 2048
    return (mb if mb > 0 else 2048) * 1024 * 1024


def resolve_weights_path(weights_path: str) -> str:
    """权重路径 → 绝对路径 (批次99 / R4-API-01)。

    相对路径统一按 GSV_DIR 解析。此前预检按 GSV_DIR、实际加载按进程 cwd
    解析, 服务进程 cwd ≠ GSV 目录时 ``GPT_weights_v2/xxx.ckpt`` 这类文档化
    写法会"预检通过、加载 not found"。预检、换权、合成入口必须共用本函数。
    """
    path = Path(str(weights_path))
    if not path.is_absolute():
        path = GSV_DIR / path
    return str(path.resolve())


def _precheck_weights_path(weights_path: str) -> str:
    """整文件读入前的本地路径预检, 返回解析后的绝对路径 (批次86 / SEC-01)。

    v2 的 GET /tts 默认无鉴权, 旧实现把 query 里的路径直接丢给 torch.load /
    f.read(): 任意本地大文件可打爆内存, UNC 路径 (\\\\host\\share\\x) 还会让
    服务主动发起 SMB 连接。这里先拒绝 UNC/设备路径 + stat 校验 (存在、普通
    文件、大小上限), 通过后才进入 pickle 预检。

    相对路径解析统一走 resolve_weights_path (按 GSV 目录), 与 _ensure_weights
    实际加载时同一基准。
    """
    p = str(weights_path or "")
    if not p or "\x00" in p:
        raise ValueError("weights path is empty or invalid")
    if p.startswith(("\\\\", "//", "\\\\?\\", "\\\\.\\")):
        raise ValueError("UNC/device weights path is not allowed")
    path = Path(resolve_weights_path(p))
    if not path.is_file():
        raise ValueError(f"weights file not found or not a regular file: {path}")
    size = path.stat().st_size
    limit = _weights_max_bytes()
    if size > limit:
        raise ValueError(
            f"weights file too large: {size} bytes (limit {limit} bytes, "
            f"see ADR_TTS_WEIGHTS_MAX_MB)")
    return str(path)


def _weights_check_cached(stamp: tuple[str, int, int]) -> bool:
    """批次87 (SEC-02): 校验结果缓存命中? (路径 + mtime_ns + size 指纹)"""
    with _WEIGHTS_CHECKED_LOCK:
        return stamp in _WEIGHTS_CHECKED


def _weights_check_remember(stamp: tuple[str, int, int]) -> None:
    """记一次校验通过 (FIFO 上限 256, 防无界增长)。"""
    with _WEIGHTS_CHECKED_LOCK:
        _WEIGHTS_CHECKED[stamp] = None
        _WEIGHTS_CHECKED.move_to_end(stamp)
        while len(_WEIGHTS_CHECKED) > _WEIGHTS_CHECKED_MAX:
            _WEIGHTS_CHECKED.popitem(last=False)


def validate_weights_file(weights_path: str) -> None:
    """权重文件安全预检 (Track B 收口; 批次38 收编为引擎单点): 防恶意 pickle RCE。

    引擎热换最终走 GSV third_party 内部的 torch.load (无 weights_only,
    third_party 不可改), 恶意 pickle 文件会在其加载时执行任意代码。
    两段式校验 (批次43):

    1) 快路径 torch.load(weights_only=True) — 官方预训练等纯 torch 权重
       直接通过;
    2) 慢路径受限 pickle 扫描 — GPT-SoVITS 训练产物把 config 存成第三方
       utils.HParams 对象, torch>=2.6 的 weights_only=True 默认拒绝
       (官方预训练的 config 是纯 dict, 不受影响), 导致安装态 prewarm /
       换权全挂 ("tts failed")。慢路径按 GLOBAL 白名单扫描 pickle 流:
       白名单外一律拒绝 (os.system 等 RCE 载荷进不来), 白名单内对象
       stub 化 — 不 import 模块、不执行类体, storage 一律 stub; 顶层
       仍须为 dict。安全性不降, 训练产物放行。

    唯一强收口点在 _ensure_weights 换权分支内 (覆盖 v2 请求级热换 /
    v3 档案 / native / openai / set_*_weights 全部入口); v2 层另有
    请求入口早检, 仅为了流式请求能在响应头发出前给出干净的 400。

    批次86 (SEC-01): 进入反序列化前先过 _precheck_weights_path —
    UNC/设备路径拒绝、非普通文件拒绝、超过 ADR_TTS_WEIGHTS_MAX_MB 拒绝。
    批次87 (SEC-02): 同一指纹 (路径+mtime_ns+size) 只校验一次, 结果缓存。
    批次90 (SEC-01 残留): 快路径加 ``mmap=True`` — 仅校验时不把张量整体读进
    RAM (此前快路径本身就是一次整文件加载)。
    """
    weights_path = _precheck_weights_path(weights_path)
    stamp = weights_stamp(weights_path)
    if _weights_check_cached(stamp):
        return
    import torch
    try:
        try:
            obj = torch.load(weights_path, map_location="cpu",
                             weights_only=True, mmap=True)
        except TypeError:  # 老版本 torch 无 mmap= 参数
            obj = torch.load(weights_path, map_location="cpu", weights_only=True)
    except Exception:
        try:
            _restricted_weights_scan(weights_path)
        except Exception as slow_err:
            raise ValueError(
                f"weights file rejected by safe loader: {type(slow_err).__name__}: "
                f"{slow_err} ({weights_path})") from slow_err
        _weights_check_remember(stamp)
        return  # 慢路径通过: 含 HParams 的 GSV 训练产物
    if not isinstance(obj, dict):
        raise ValueError("weights file top-level must be a dict of tensors")
    _weights_check_remember(stamp)


def safe_torch_load(path, map_location="cpu",
                    allow_globals: tuple[tuple[str, str], ...] = ()):
    """受限反序列化 (批次87 / SEC-03): 优先 weights_only=True, 需要时按白名单回落。

    ADR 自己的训练产物把 ``TrainerConfig`` 等本仓 dataclass 存进了 checkpoint,
    ``weights_only=True`` 会拒; 直接 ``weights_only=False`` 又是 RCE 面。这里
    先受限扫描 pickle GLOBAL (白名单外一律拒绝), 再以 weights_only=False 真正
    加载 —— 能落地的只有白名单内的类型。

    allow_globals: 额外放行的 (module, name), 只应列本仓自有类。
    """
    import torch
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        _restricted_weights_scan(str(path), allow_globals=allow_globals)
        return torch.load(path, map_location=map_location, weights_only=False)


def _is_trusted_weights_global(module: str, name: str,
                               extra: tuple[tuple[str, str], ...] = ()) -> bool:
    """慢路径 GLOBAL 白名单 (批次43, 探针实测真实权重文件 GLOBAL 并集)。

    - collections.OrderedDict: torch.save 顶层容器 (真类, 保顶层 dict 校验)
    - torch.*Storage: zip 权重 persistent_id 元组里的 storage 类型
    - torch._utils._rebuild_*: torch 张量重建函数
    - utils.HParams: GPT-SoVITS 训练产物 config 的第三方类型 (唯一放行的
      非 torch GLOBAL; stub 化, 不 import third_party)
    - extra: 调用方显式放行的 (module, name) — 仅本仓训练产物用
      (批次87 / SEC-03)
    """
    if (module, name) in extra:
        return True
    if module == "collections" and name == "OrderedDict":
        return True
    if module == "torch" and name.endswith("Storage"):
        return True
    if module == "torch._utils" and name in (
        "_rebuild_tensor_v2",
        "_rebuild_tensor",
        "_rebuild_parameter",
        "_rebuild_device_tensor_from_numpy",
    ):
        return True
    return module == "utils" and name == "HParams"


class _WeightsScanStub:
    """GLOBAL 白名单内对象的 no-op 替身: 不 import 模块、不执行任何代码,
    只让 pickle 流走完 (REDUCE / BUILD / SETITEMS / APPENDS 全部吞掉)。"""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return _WeightsScanStub()

    def __setitem__(self, key, value):
        pass

    def __getitem__(self, key):
        return None

    def __setstate__(self, state):
        pass

    def append(self, value):
        pass

    def __len__(self):
        return 0


class _WeightsScanUnpickler(pickle.Unpickler):
    """受限 Unpickler: 白名单外 GLOBAL 直接抛 UnpicklingError。"""

    def __init__(self, *args, allow_globals: tuple[tuple[str, str], ...] = ()):
        super().__init__(*args)
        self._allow = allow_globals

    def find_class(self, module, name):
        if module == "collections" and name == "OrderedDict":
            return OrderedDict  # 标准库纯容器, 真类以保顶层 dict 校验
        if _is_trusted_weights_global(module, name, self._allow):
            return _WeightsScanStub
        raise pickle.UnpicklingError(
            f"forbidden global in weights pickle: {module}.{name}")

    def persistent_load(self, pid):
        # 只验结构不读 storage: zip 权重的张量数据不进入内存
        return _WeightsScanStub()


# 批次90 (R3 SEC-01 残留): 慢路径不再整文件读入。data.pkl 是唯一进内存的成员,
# 给它设解压后大小上限 — 压缩炸弹可以把 zf.read() 撑爆。
_WEIGHTS_PKL_MAX = 256 * 1024 * 1024
# 截头 zip 自愈必须整读文件补 "PK", 只对足够小的文件启用: 真实权重 GB 级,
# 大文件还缺 zip 头只能是损坏或构造的攻击样本。
_WEIGHTS_PATCH_MAX = 64 * 1024 * 1024


@contextlib.contextmanager
def _open_weights_zip(weights_path: str):
    """打开 torch zip 权重; 截头文件仅在足够小时自愈 (批次90)。"""
    with open(weights_path, "rb") as f:
        head = f.read(2)
    if head == b"PK":
        zf = zipfile.ZipFile(weights_path)
    else:
        # GSV 生态常见的截头 zip 自愈 (与 third_party process_ckpt.load_sovits_new
        # 同款补头); 真 legacy 非 zip 格式会在 BadZipFile 处被拒绝。
        size = os.path.getsize(weights_path)
        if size > _WEIGHTS_PATCH_MAX:
            raise pickle.UnpicklingError(
                "weights file is not a zip archive (header missing, "
                f"{size} bytes too large to patch)")
        with open(weights_path, "rb") as f:
            zf = zipfile.ZipFile(io.BytesIO(b"PK" + f.read()))
    try:
        yield zf
    finally:
        zf.close()


def _restricted_weights_scan(weights_path: str,
                             allow_globals: tuple[tuple[str, str], ...] = ()) -> None:
    """慢路径: 受限 Unpickler 扫描 torch zip 权重的 data.pkl (不加载张量)。

    批次90 (SEC-01 残留): 旧实现 ``f.read()`` 整文件 + BytesIO → 单请求峰值约
    2× 文件体积 (默认上限 2GB → 4GB+)。现在 zip 走磁盘流式中央目录, 只有
    data.pkl 一个成员进内存, 且解压后大小有硬上限。
    """
    try:
        with _open_weights_zip(weights_path) as zf:
            pkl_names = [n for n in zf.namelist() if n.endswith("data.pkl")]
            if len(pkl_names) != 1:
                raise pickle.UnpicklingError(
                    f"expected exactly one data.pkl in weights zip, got {len(pkl_names)}")
            info = zf.getinfo(pkl_names[0])
            if info.file_size > _WEIGHTS_PKL_MAX:
                raise pickle.UnpicklingError(
                    f"data.pkl too large: {info.file_size} bytes "
                    f"(limit {_WEIGHTS_PKL_MAX})")
            data = zf.read(info)
    except zipfile.BadZipFile as e:
        raise pickle.UnpicklingError(
            "not a torch zip weights file (legacy non-zip format not accepted)") from e
    obj = _WeightsScanUnpickler(
        io.BytesIO(data), allow_globals=allow_globals).load()
    if not isinstance(obj, dict):
        raise pickle.UnpicklingError(
            "weights file top-level must be a dict of tensors")


def weights_stamp(path: str) -> tuple[str, int, int]:
    """权重文件指纹 (批次77 / CODE_REVIEW #6): 路径 + mtime_ns + size。

    只用路径做幂等键时, 音色包导入 / 训练产物用 ``os.replace`` 覆盖同一路径
    后仍会被判为"已加载", 既跳过 ``validate_weights_file`` 的安全预检,
    也继续用旧权重合成。mtime_ns + size 能感知文件被换掉。文件不可 stat
    (不存在 / 无权限) 时返回零值 — 后续 validate/加载会给出真正的错误。
    """
    try:
        st = os.stat(path)
        return (path, st.st_mtime_ns, st.st_size)
    except OSError:
        return (path, 0, 0)


def _resolve_fragment_interval(fragment_interval: float | None) -> float:
    """Track E (批次33): 句末静音秒数解析 — None → env ADR_TTS_FRAGMENT_INTERVAL
    (默认 0.3 = GSV 原行为); 显式传入钳到 [0, 2] (负数会使下游 np.zeros 崩)。
    (批次36: env 读取委托 settings 单源)"""
    fi = fragment_interval
    if fi is None:
        fi = settings.fragment_interval_default()
    return max(0.0, min(float(fi), 2.0))


@dataclass
class GSVEngineConfig:
    """GPT-SoVITS 套壳引擎配置。"""
    gsv_dir: Path = GSV_DIR
    version: str = "v2"           # v1/v2 权重已下载; v3/v4 需另下
    device: str = "auto"
    half: bool = True             # 8GB 卡半精度
    bert_onnx: str = "auto"       # auto=仅 CPU 设备启用 / on / off


class _OnnxBertFeat:
    """批次5: ORT 版 BERT 特征提取 (纯 CPU 档 ~1.4x, 实测 bench_bert_onnx.py)。

    模仿 BertForMaskedLM 调用面: res = model(**inputs, output_hidden_states=True)
    GSV 消费面只有 res["hidden_states"][-3] (倒数第 3 层, TextPreprocessor
    get_bert_feature)。其余层不导出 — 一次前向只算一层。
    惰性: 首次调用建 ORT 会话; onnx 模型不存在时自动导出并缓存。
    """

    def __init__(self, bert_dir: str, cache_path: Path, fallback=None):
        self.bert_dir = str(bert_dir)
        self.cache_path = Path(cache_path)
        self._sess = None
        # 批次66: ORT 不可用时的 torch BERT 回退; 传入 GSV 已加载的原模型免重复占内存
        self._fallback = fallback
        self._torch = None
        self._init_lock = threading.Lock()

    def _ensure_session(self):
        if self._sess is not None or self._torch is not None:
            return
        with self._init_lock:   # 批次66: 惰性建会话串行化, 防并发重复导出写坏缓存
            if self._sess is not None or self._torch is not None:
                return
            from transformers import AutoModel
            created = not self.cache_path.exists()
            m = self._fallback
            if created:
                # 便携 runtime 不含 onnx/onnxscript: 直接回退 torch, 不再
                # 重复加载一份 BERT 模型 (CPU 内存翻倍且拖慢首句)。
                try:
                    import onnx  # noqa: F401
                except Exception:
                    logging.getLogger("adr").info(
                        "[gsv] onnx 未安装, BERT 特征使用 torch 版")
                    self._torch = (self._fallback if self._fallback is not None
                                   else AutoModel.from_pretrained(
                                       self.bert_dir).eval())
                    return
            _export_dev = None
            try:
                if created:
                    self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                    if m is None:
                        m = AutoModel.from_pretrained(self.bert_dir).eval()
                    # torch.onnx.export 的 dummy 输入在 CPU 上: 若 BERT 在 CUDA 上,
                    # 先临时移到 CPU 导出; 失败时在 except 移回原设备供 torch 回退
                    import torch
                    _export_dev = next((p.device for p in m.parameters()),
                                       torch.device("cpu"))
                    if _export_dev.type != "cpu":
                        m.to("cpu")
                    self._export(m)
                from onnxruntime import GraphOptimizationLevel, InferenceSession, SessionOptions
                opts = SessionOptions()
                opts.graph_optimization_level = GraphOptimizationLevel.ORT_ENABLE_ALL
                self._sess = InferenceSession(str(self.cache_path), opts,
                                              providers=["CPUExecutionProvider"])
                self._fallback = None   # 批次66: ORT 就绪即释放 torch BERT 内存
            except Exception:
                # 批次66: 导出需 onnx/onnxscript (all/m1 extra 未声明)、ORT 缺失或
                # 缓存损坏 → 回退 torch BERT, 不让首次合成崩溃
                logging.getLogger("adr").warning(
                    "[gsv] ONNX BERT 不可用, 回退 torch 版", exc_info=True)
                if created:   # 半截导出文件会让后续每次都失败
                    self.cache_path.unlink(missing_ok=True)
                if _export_dev is not None and self._fallback is m:
                    try:
                        m.to(_export_dev)
                    except Exception:
                        logging.getLogger("adr").warning(
                            "[gsv] BERT 移回原设备失败, 回退版保留在 CPU",
                            exc_info=True)
                self._torch = (self._fallback if self._fallback is not None
                               else m if m is not None
                               else AutoModel.from_pretrained(self.bert_dir).eval())

    def _export(self, m) -> None:
        import torch

        class _Feat(torch.nn.Module):
            def __init__(self, mm):
                super().__init__()
                self.m = mm

            def forward(self, input_ids, attention_mask, token_type_ids):
                out = self.m(input_ids, attention_mask=attention_mask,
                             token_type_ids=token_type_ids,
                             output_hidden_states=True)
                return out.hidden_states[-3]

        dummy = torch.ones(1, 8, dtype=torch.long)
        torch.onnx.export(
            _Feat(m), (dummy, dummy, dummy), str(self.cache_path),
            input_names=["input_ids", "attention_mask", "token_type_ids"],
            output_names=["feat"],
            dynamic_axes={n: {0: "b", 1: "s"} for n in
                          ["input_ids", "attention_mask", "token_type_ids",
                           "feat"]},
            opset_version=17, do_constant_folding=True)

    def __call__(self, *, input_ids=None, attention_mask=None,
                 token_type_ids=None, **_kw):
        import torch
        self._ensure_session()
        if self._sess is None:
            # 批次66: torch 回退, 输入已由 GSV 放到原模型设备上, 不搬运;
            # 输出面与 ORT 版一致 (只取倒数第 3 层)
            with torch.no_grad():
                out = self._torch(input_ids=input_ids,
                                  attention_mask=attention_mask,
                                  token_type_ids=token_type_ids,
                                  output_hidden_states=True)
            return {"hidden_states": [out.hidden_states[-3], None, None]}
        feed = {"input_ids": input_ids.cpu().numpy(),
                "attention_mask": attention_mask.cpu().numpy(),
                "token_type_ids": token_type_ids.cpu().numpy()}
        feat = self._sess.run(["feat"], feed)[0]
        # 模仿 hidden_states 元组: GSV 取 [-3:-2] (倒数第 3 层), 3 元素列表
        # 的首位即 [-3]; 其余占位 (只有这一层被消费)
        return {"hidden_states": [torch.from_numpy(feat), None, None]}


class _RuntimeProbe:
    """v1.3.x Runtime 闭环探针: 持槽后计时, 退出时把 RTF / 首包 / 显存峰值
    交给 runtime.record。客户端断连 (GeneratorExit) 不算失败也不计样本;
    record 内部吞异常, 探针永不影响合成。"""

    def __init__(self, stream: bool):
        self.stream = stream
        self.samples = 0
        self.sr = 0
        self.ttfb_ms: int | None = None

    def __enter__(self):
        self.start()
        return self

    def start(self) -> None:
        """(重新) 起表 + 清显存峰值; 模型就绪后再调一次, 排除懒加载耗时。"""
        import time
        try:   # sys.modules 查: 不为探针主动导入 torch
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        self._t0 = time.perf_counter()

    def chunk(self, n: int, sr: int) -> None:
        import time
        if self.ttfb_ms is None:
            self.ttfb_ms = int((time.perf_counter() - self._t0) * 1000)
        self.samples += int(n)
        self.sr = int(sr) or self.sr

    def __exit__(self, exc_type, exc, tb):
        import time
        if exc_type is GeneratorExit:      # 客户端断连: 不计样本
            return False
        try:
            from adr.core import runtime
            mem_mb = None
            try:
                torch = sys.modules.get("torch")
                if torch is not None and torch.cuda.is_available():
                    mem_mb = int(torch.cuda.max_memory_allocated() / 1048576)
            except Exception:
                pass
            audio_s = self.samples / self.sr if self.sr else 0.0
            runtime.record(ok=exc_type is None and self.samples > 0,
                           elapsed_s=time.perf_counter() - self._t0,
                           audio_s=audio_s, ttfb_ms=self.ttfb_ms,
                           mem_mb=mem_mb, stream=self.stream)
        except Exception:
            pass
        return False


class GSVEngine:
    """GPT-SoVITS 推理引擎 (懒加载 + 锁 + cwd 上下文, 同 DiffSingerEngine 模式)。"""

    def __init__(self, config: GSVEngineConfig | None = None):
        self.config = config or GSVEngineConfig()
        self._tts = None
        self._lock = threading.Lock()
        self._loaded = {"t2s": None, "vits": None}   # 值 = weights_stamp 指纹 (批次9幂等跳过)
        # 批次82 (#1): 流式 worker 超时未退出 → 置位, 下次 _lazy_init 重建模型
        self._stalled = False
        # 批次90 (R3-OBS-01): 降级起点 (monotonic)。只有模型真正重建成功才清零 —
        # 卡死 worker 持锁时 _stalled 会先被 _drop_stalled_model 清掉, 但重建会
        # 卡在 _lock/_CHDIR_LOCK 上, 单看 _stalled 会漏判"永久不可用"。
        self._degraded_since: float | None = None
        # 批次63 第三子批 (m10 ④): N=1 硬预算调度 — 排队/预算/调度报告收口到
        # SynthesisScheduler; _lock 仍是引擎态硬闸 (旁路调度者也被串行化)。
        # 批次64 第一子批: N=2 固定份额调度层, 放宽准入到 2 槽; _lock 仍串行化,
        # 真并行需第二子批 t2s 连续批处理内核 (bs>1, per-seq RNG, 音质门)
        self._sched = SynthesisScheduler(settings.scheduler_max_concurrency())
        # 批次 67 (m10 N=2 第三子批): 跨请求合批 worker — 同签名请求合并
        # 段池走 t2s 批解码; 实际生效还需 ADR_T2S_COALESCE=1 (默认开) +
        # 行种子桥 ADR_T2S_BATCH_RNG=1 + 调度并发 >=2 (见 synthesize 门控),
        # 默认配置下三条件不同时满足 → 合成行为不变
        self._coalescer = _Coalescer(self)
        # v1.3.x Policy (conservative-v1): 只应用不影响音质的 overrides
        # (线程数 / 流式分块), 显式 env 优先; 构造时应用, 首个请求的切分即生效
        try:
            from adr.core import policy
            policy.apply()
        except Exception as e:
            print(f"[ADR] policy 应用失败, 走默认值: {e}")

    def queue_depth(self) -> int:
        """正在排队等待合成的请求数 (批次23 引入, 批次63 委托调度器)。"""
        return self._sched.waiting

    def synth_busy(self) -> int:
        """正在合成 (持预算槽) 的请求数 (批次23 引入, 批次63 委托调度器)。"""
        return self._sched.busy

    def sched_stats(self) -> dict:
        """调度报告 (批次63 第三子批): 预算/排队/等待时延统计快照。
        v1.3.x 起附 runtime 闭环报告 (窗口 RTF / 微调 / 回退事件)。"""
        st = self._sched.stats()
        try:
            from adr.core import runtime
            st["runtime"] = runtime.report()
        except Exception:
            pass
        return st

    @contextlib.contextmanager
    def _admit(self):
        """调度准入 (批次63 第三子批): N=1 硬预算排队 + 调度报告落审计。

        批次86 (CON-01): 排队也带上限 — 卡死的流式 worker 会一直占着槽位,
        无界排队会让后续请求全部永久挂起 (全站假死)。超时转 503 可重试。
        log_event 内部吞异常降级, 审计失败不影响合成。
        """
        admitted = False
        try:
            with self._sched.slot(timeout=_LOCK_WAIT_SEC) as tk:
                admitted = True
                log_event("schedule", wait_ms=tk.wait_ms,
                          waiting=tk.waiting, busy=tk.busy)
                yield
        except TimeoutError as e:
            if admitted:
                raise   # 合成体自己抛的 TimeoutError, 不当作准入超时
            if _LOADING:
                log_event("engine_loading_admit", wait_s=_LOCK_WAIT_SEC)
                raise EngineLoadingError(
                    f"合成引擎正在预热 (排队等待 {_LOCK_WAIT_SEC:.0f}s), "
                    f"请稍后重试") from e
            log_event("engine_admit_timeout", wait_s=_LOCK_WAIT_SEC)
            raise EngineStalledError(
                f"合成引擎忙或已卡死 ({_LOCK_WAIT_SEC:.0f}s 未获得调度准入), "
                f"请稍后重试") from e

    @property
    def is_ready(self) -> bool:
        # 批次82 (#1): 卡死的流式 worker 可能还占着模型 → 对外报不可用,
        # 下次 _lazy_init 会重建
        return self._tts is not None and not self._stalled

    @contextlib.contextmanager
    def _gsv_context(self):
        """进入 GSV 代码上下文 (sys.path + cwd, 其代码用相对路径找权重)。"""
        code_dir = str(self.config.gsv_dir)
        inner = str(self.config.gsv_dir / "GPT_SoVITS")
        # 兼容补丁: NLTK 离线下载默认 72s/次, 收紧到 5s 快速失败走内置回退
        # 发音。F12: 借 context 的作用域在退出时还原, 不再污染全进程默认值
        # (预热后 bootstrap/HF 下载曾被 5s 秒杀)。
        import socket
        old_timeout = socket.getdefaulttimeout()
        socket.setdefaulttimeout(5)
        # Track B: 全程持锁覆盖 chdir 窗口, 进出后 cwd 恒等于原值
        with _CHDIR_LOCK:
            old_cwd = os.getcwd()
            for p in (code_dir, inner):
                if p not in sys.path:
                    sys.path.insert(0, p)
            os.chdir(code_dir)
            try:
                yield
            finally:
                os.chdir(old_cwd)
                socket.setdefaulttimeout(old_timeout)

    @contextlib.contextmanager
    def _engine_lock(self):
        """批次86 (CON-01): 带超时获取引擎锁。

        卡死的流式 worker 可能正持着 ``_lock``; 旧实现的无超时 ``with
        self._lock`` 会让后续请求永久排队。这里超时即转 503 (engine_stalled),
        由调用方重试, 不再拖住整个进程。
        """
        if not self._lock.acquire(timeout=_LOCK_WAIT_SEC):
            # F7: 预热线程持锁是正常状态 (下载/加载/编译可能数分钟),
            # 不能报"卡死"让客户端/看门狗误判; 给 503 engine_loading 让其重试。
            if _LOADING:
                log_event("engine_loading_wait", wait_s=_LOCK_WAIT_SEC)
                raise EngineLoadingError(
                    f"合成引擎正在预热 (等待 {_LOCK_WAIT_SEC:.0f}s), 请稍后重试")
            logging.getLogger("adr").error(
                "[gsv] 等待引擎锁 %.0fs 超时: 可能有流式 worker 卡死",
                _LOCK_WAIT_SEC)
            log_event("engine_lock_timeout", wait_s=_LOCK_WAIT_SEC)
            raise EngineStalledError(
                f"合成引擎忙或已卡死 ({_LOCK_WAIT_SEC:.0f}s 未获得锁), 请稍后重试")
        try:
            yield
        finally:
            self._lock.release()

    def _mark_stalled(self, worker: threading.Thread | None,
                      where: str = "流式") -> None:
        """批次82 (#1): 流式 worker 超时未退出 — 标记引擎不可复用。

        这里不抢 ``_lock`` (卡死的 worker 可能正持着它), 只置降级标记;
        下一次 ``_lazy_init()`` 在持有 ``_lock`` 后丢弃模型并重建。

        批次90: 同时记录降级起点, 供进程级看门狗判定"永久不可恢复" —
        ``_drop_stalled_model`` 会提前清掉 ``_stalled``, 但重建会卡在
        ``_lock`` / ``_CHDIR_LOCK`` 上, 计时必须保留到 TTS 真正重建成功。

        批次94 (R3-CON-02): ``where`` 区分卡死路径 (流式 / 非流式 / 合批),
        非流式路径此前同步调用 run(), 卡死时永远不会走到这里。
        """
        name = worker.name if worker is not None else "?"
        self._stalled = True
        if self._degraded_since is None:
            self._degraded_since = time.monotonic()
        logging.getLogger("adr").error(
            "[gsv] %s合成 worker %s 超时未退出, 引擎降级: 下次请求重建模型",
            where, name)
        log_event("stream_stall", worker=name, where=where)

    def _drop_stalled_model(self) -> bool:
        """批次82 (#1): 上次流式卡死 → 丢弃模型与权重指纹, 本次强制重建。

        调用方须持有 ``_lock``。
        """
        if not self._stalled:
            return False
        self._stalled = False
        self._tts = None
        self._loaded = {"t2s": None, "vits": None}
        return True

    def reset(self, reason: str = "manual", wait_sec: float = _LOCK_WAIT_SEC) -> bool:
        """丢弃已加载模型并释放显存, 下次预热/合成按需重建。

        手动重启与自愈 (连续 OOM) 共用。带超时取 ``_lock``:
        - 正常空闲: 立即完成, 返回 True;
        - 卡死 worker 持锁: 超时后抛 ``EngineStalledError`` (转 503), 不会把
          请求线程无限挂住; OOM 自愈路径传更小的 ``wait_sec`` 以便快速返回。
        未加载过模型时只清降级计时, 返回 False。
        """
        if self._tts is None and not self._stalled:
            self._degraded_since = None
            return False
        global _STAGE, _STAGE_ERROR
        if not self._lock.acquire(timeout=wait_sec):
            log_event("engine_reset_timeout", reason=reason, wait_s=wait_sec)
            raise EngineStalledError(
                f"合成引擎忙或已卡死 ({wait_sec:.0f}s 未获得锁), 无法重置, 请稍后重试")
        try:
            self._tts = None
            self._loaded = {"t2s": None, "vits": None}
            self._stalled = False
            self._degraded_since = None
            # 2026-11-28: 重置后必须清掉上一轮预热留下的 stage —
            # 否则 /health 会一直报 engine_stage="ready" 而 engine_ready=false,
            # 启动器/控制台据此显示"状态正常", 实际引擎已卸载 (训练后必现)。
            _STAGE = ""
            _STAGE_ERROR = ""
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                logging.getLogger("adr").debug(
                    "[gsv] 重启时释放显存失败", exc_info=True)
            logging.getLogger("adr").warning(
                "[gsv] 引擎已重置 (%s): 下次请求重新加载模型", reason)
            log_event("engine_reset", reason=reason)
            return True
        finally:
            self._lock.release()

    def _lazy_init(self):
        """F7: 加载期计时交给进程看门狗, 卡在 import/ensure_weights 也能重启恢复。

        批次132 修复: 降级标记必须在本函数早退**之前**处理。旧实现把
        ``_drop_stalled_model()`` 放在 ``_lazy_init_inner``, 而本函数在
        ``_tts`` 非空时直接返回 —— 流式/非流式超时置位 ``_stalled`` 后
        ``_tts`` 仍在, 重建路径永远走不到: ``is_ready`` 恒 False,
        ``/readyz`` 恒 503, 看门狗 300s 后把整个进程退出 (连带杀掉训练)。
        调用方均持 ``_lock``, 能执行到这里说明卡死 worker 已释放锁, 丢弃
        旧模型不会与它争显存。
        """
        if self._stalled and self._drop_stalled_model():
            logging.getLogger("adr").warning(
                "[gsv] 上次合成 worker 超时未退出, 强制重建模型")
        if self._tts is not None:
            return
        # 2026-12-05: 训练进行中不许懒加载重建推理引擎 — 训练已让出显存,
        # 此时来合成请求会把全套模型拉回来跟训练子进程抢显存 (双方都可能
        # OOM, 用户感知为"训练时引擎掉线/训练崩")。给 503 engine_loading
        # 让客户端稍后重试; 训练收尾 console 会自动重新预热。
        if _TRAIN_HOLD:
            raise EngineLoadingError(
                "声音克隆训练进行中, 显存已让给训练; 训练结束后会自动恢复合成")
        global _STAGE, _STAGE_ERROR
        _mark_loading_start("lazy")
        try:
            self._lazy_init_inner()
        except BaseException:
            # F7: 半初始化 (TTS 实例已建、后续补丁/ONNX/soundfile 步骤失败)
            # 不能留给下次直接复用 — 置空让下次请求完整重建, 并回收显存。
            self._tts = None
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            raise
        else:
            # 懒加载成功 = 引擎可用: 清掉上一轮预热失败留下的 stage,
            # 否则 /health 会长期报 failed (doctor / 预热页据此误判)。
            _STAGE = "ready"
            _STAGE_ERROR = ""
        finally:
            _mark_loading_end("lazy")

    def _lazy_init_inner(self):
        if self._drop_stalled_model():
            logging.getLogger("adr").warning(
                "[gsv] 上次流式合成 worker 超时未退出, 强制重建模型")
        if self._tts is not None:
            return
        # 批次10: t2s CUDA Graph 桥 — AR 提速 3.77x 但官方 SDPA 实现下 AR 分布
        # 漂移 (同输入 45→254 token, 音频时长翻倍), 默认关闭; 需上游修复后
        # 可设 ADR_T2S_CUDAGRAPH=1 启用 (诊断记录见内部批次计划 批次10)
        os.environ.setdefault("ADR_T2S_CUDAGRAPH", "0")
        # 批次63: t2s 静态 KV Cache 桥 — decode 每步 cat 重建 KV (O(L^2) 拷贝)
        # 换预分配 buffer + 原地写, 与原路径逐 token 位等; 默认关闭
        os.environ.setdefault("ADR_T2S_STATIC_KV", "0")
        # 批次63: 分桶 CUDA Graph — 仅在 ADR_T2S_CUDAGRAPH=1 时生效; 非空非 "0"
        # 时桥改用分桶 runner ("1"/"default" = 默认 9 档, 或逗号分隔档位)
        os.environ.setdefault("ADR_T2S_CUDAGRAPH_BUCKETS", "")
        # 兼容补丁: NLTK (英文 G2P 依赖) 离线环境下载默认超时 72s/次 —
        # 已在 _gsv_context 内收紧到 5s 并在退出时还原 (F12)。
        # 批次74: 英文 G2P 离线依赖体检 — 缺 cmudict/标注器时英文文本会在
        # g2p_en 抛 LookupError (无外网机器无法自动补下载), 这里提前落日志 +
        # 审计事件, 便于排障; 不影响启动, 中/日/粤合成照常。
        _nltk_missing = nltk_missing_reason()
        if _nltk_missing:
            logging.getLogger("adr").warning(
                "[nltk] 英文合成依赖缺失: %s — 英文文本将合成失败 "
                "(中文 / 日文 / 粤语不受影响)", _nltk_missing)
            log_event("nltk", ready=False, missing=_nltk_missing)
        else:
            log_event("nltk", ready=True)
        with self._gsv_context():
            import torch
            # Track E (批次33): AR 解码 tqdm 每句 1500 迭代渲染 stderr,
            # TQDM_DISABLE 对 tqdm 4.67 实测无效 — monkeypatch __init__ 注入
            # disable=True。第三方 `from tqdm import tqdm` 绑定同一类对象,
            # 补类属性即全局生效; 必须在 TTS 导入前打。ADR_TTS_KEEP_TQDM=1 保留。
            if not settings.keep_tqdm():
                try:
                    import tqdm as _tqdm

                    _tqdm_init = _tqdm.tqdm.__init__

                    def _silent_tqdm_init(_tq, *a, **k):
                        k.setdefault("disable", True)
                        _tqdm_init(_tq, *a, **k)

                    _tqdm.tqdm.__init__ = _silent_tqdm_init
                except Exception:
                    pass
            from TTS_infer_pack.TTS import TTS, TTS_Config

            # 批次49: 低配机器线程上限 (核少机器跑满会抢系统资源), 越早设越好
            _th = settings.torch_threads()
            if _th > 0:
                torch.set_num_threads(_th)
            device = self.config.device
            _forced = device != "auto"   # config 显式指定 = 用户主动选择 (批次57 review)
            _forced_dev = str(device).strip().lower() if _forced else ""
            if device == "auto":
                # 批次49: ADR_TTS_DEVICE 决定 auto 的走向 (壳设置中心/低配机器
                # 强制 CPU); config 显式传参不受影响
                env_dev = settings.tts_device()
                if env_dev != "auto":
                    device = env_dev
                    _forced = True       # env 强制 CPU 同理
                    _forced_dev = str(env_dev).strip().lower()
                else:
                    device = "cuda" if torch.cuda.is_available() else "cpu"
            # 批次122: 强制 cuda 但 CUDA 不可用 (CPU 包 / 驱动缺失) 必须回落 ——
            # 否则 GSV 用 map_location=cfg.device 反序列化权重时直接抛
            # "Attempting to deserialize object on a CUDA device"。
            device = resolve_runtime_device(device)
            # 批次57: GPU 档案落日志 (排障关键: N 卡型号/算力/显存/驱动代际一目了然)
            if device == "cuda":
                # 批次102 首启向导 ⑤⑥: 单进程显存上限 (占总显存比例)。
                # 超限时 torch 直接抛 OOM (走既有 cuda_oom 善后), 而不是把
                # 整机拖进交换。未设置 = 不限制。
                _frac = settings.gpu_mem_fraction()
                if _frac is not None:
                    try:
                        torch.cuda.set_per_process_memory_fraction(_frac, 0)
                        logging.getLogger("adr").info(
                            "[gpu] 显存上限 %.0f%% (ADR_GPU_MEM_FRACTION)", _frac * 100)
                    except Exception:
                        logging.getLogger("adr").warning(
                            "[gpu] 显存上限设置失败 (ADR_GPU_MEM_FRACTION)", exc_info=True)
                try:
                    _cap = torch.cuda.get_device_capability(0)
                    _props = torch.cuda.get_device_properties(0)
                    _cc = f"{_cap[0]}.{_cap[1]}"
                    _drv = _nvidia_driver_version()
                    logging.getLogger("adr").info(
                        "[gpu] %s, 算力 %s, 显存 %.1fGB, CUDA runtime %s, 驱动 %s",
                        _props.name, _cc, _props.total_memory / 1024 ** 3,
                        torch.version.cuda, _drv or "未知")
                    if _cap < (7, 0):
                        # Pascal/Maxwell: 无高效 fp16, CTranslate2 也不提供该架构
                        # 的 CUDA 内核 (ASR 会自动降级 CPU)。GSV 主推理此时能走到
                        # 这里说明 cuda_callable() 已实测可用, 不能再误报"建议用
                        # CPU 版"(cu126 旧卡包在 P106 上被这条警告误导过)。
                        logging.getLogger("adr").info(
                            "[gpu] 算力 %s (Pascal/Maxwell) — CUDA 推理可用但 fp16 "
                            "效率低; faster-whisper 将自动走 CPU", _cc)
                except Exception:
                    logging.getLogger("adr").debug("[gpu] 诊断信息获取失败", exc_info=True)
            elif torch.version.cuda:
                _drv = _nvidia_driver_version()
                if _forced and _forced_dev.startswith("cpu"):
                    # 用户/设置主动选 CPU: 不是故障, 不误报"无法调用/回落"
                    logging.getLogger("adr").info("[gpu] 已按配置指定使用 CPU 运行")
                elif torch.cuda.is_available():
                    # 驱动可见但轮子架构 / kernel 不可调用 (resolve 已落具体原因)
                    logging.getLogger("adr").info(
                        "[gpu] CUDA 设备可见但无法调用 — 已回退 CPU 运行")
                elif _drv and _forced:
                    logging.getLogger("adr").info(
                        "[gpu] 配置要求 CUDA 但当前轮子不可用 — 已回落 CPU 运行 "
                        "(N 卡驱动 %s 正常)", _drv)
                elif _drv:
                    # 经典故障: 装了 CUDA 轮子但驱动过旧 → is_available()=False 静默回退 CPU
                    logging.getLogger("adr").warning(
                        "[gpu] N 卡驱动 %s 已装但 CUDA 不可用 — 当前轮子 (CUDA %s) 通常"
                        "要求更高驱动, 请升级 NVIDIA 驱动或改用 CPU 版",
                        _drv, torch.version.cuda)
                else:
                    logging.getLogger("adr").info(
                        "[gpu] 未走 CUDA (不可用或强制 CPU); 未检出 N 卡驱动")
            else:
                logging.getLogger("adr").info("[gpu] CPU 版 torch (无 CUDA 轮子), 以 CPU 运行")
            # 工作实际模式 (启动器展示): 记录本轮实际推理设备/显卡
            _RUNTIME_INFO["device"] = device
            if device == "cuda":
                try:
                    _RUNTIME_INFO["gpu_name"] = torch.cuda.get_device_name(0)
                except Exception:
                    _RUNTIME_INFO["gpu_name"] = ""
            else:
                _RUNTIME_INFO["gpu_name"] = ""
            # 批次4 yaml 漂移修复: GSV 的 init_vits_weights 会把热换权重写回
            # tts_infer.yaml 的 custom 段 (实测两次进程启动基线 0.812→0.759 漂移,
            # 任何引擎重启都会静默换权重)。对策: 只取 yaml 的 v2 原始段 (预训练
            # 权重) 构造 dict 传入 — 每次进程启动都从干净状态出发; 并把写回
            # 路径重定向到私有 scratch 文件, 共享 yaml 永不被改。
            import yaml as _yaml
            _cfgp = self.config.gsv_dir / "GPT_SoVITS" / "configs" / "tts_infer.yaml"
            _raw = _yaml.safe_load(_cfgp.read_text(encoding="utf-8"))
            cfg = TTS_Config({"v2": _raw["v2"]})
            cfg.device = device
            cfg.is_half = self.config.half and device == "cuda"
            if cfg.is_half and not _half_supported_on_cuda():
                # cu126 覆盖的 Maxwell 5.x 无 fp16 计算内核, 强开 half 会在
                # 推理第一个算子报错 — 按算力收口为 fp32。
                logging.getLogger("adr").warning(
                    "[gpu] 当前显卡算力不支持 fp16 — 已关闭半精度改用 fp32 推理")
                cfg.is_half = False
            cfg.version = self.config.version
            self._tts = TTS(cfg)
            # 批次90: 模型重建成功 = 降级结束 (看门狗计时清零)
            self._degraded_since = None
            # 热换权重触发的 save_configs 写到私有文件, 不再污染共享配置
            _scratch = self.config.gsv_dir / "TEMP" / "tts_infer_adr_scratch.yaml"
            _scratch.parent.mkdir(exist_ok=True)
            self._tts.configs.configs_path = str(_scratch)
            # Track E (批次33): run() finally 每句 empty_cache (gc.collect +
            # cuda.empty_cache) — 句间停顿来源之一, 且清缓存后下一步分配要重新
            # cudaMalloc。改为每 16 次调用真清理一次 (防显存碎片兜底保留)。
            # ADR_TTS_KEEP_EMPTY_CACHE=1 回退每句清理。
            if not settings.keep_empty_cache():
                _orig_empty_cache = self._tts.empty_cache
                _ec_calls = {"n": 0}

                def _throttled_empty_cache():
                    # 实时读 env (经 settings): A/B 基准可在同进程切腿
                    # (KEEP_EMPTY_CACHE=1 即旧每句清)
                    if settings.keep_empty_cache():
                        _orig_empty_cache()
                        return
                    _ec_calls["n"] += 1
                    if _ec_calls["n"] % 16 == 0:
                        _orig_empty_cache()

                self._tts.empty_cache = _throttled_empty_cache

            # 批次5: 纯 CPU 档用 ORT 版 BERT (组件级 ~1.4x, 端到端 ~10%)
            if ((device == "cpu" and self.config.bert_onnx == "auto")
                    or self.config.bert_onnx == "on"):
                try:
                    self._tts.bert_model = _OnnxBertFeat(
                        self._tts.bert_model.config._name_or_path,
                        self.config.gsv_dir / "TEMP" / "bert_feat_cpu.onnx",
                        fallback=self._tts.bert_model)
                    # TextPreprocessor 在 TTS.__init__ 时已持有原 BERT 引用 —
                    # 必须同步替换, 否则 ORT 包装形同虚设且原模型无法释放。
                    if getattr(self._tts, "text_preprocessor", None) is not None:
                        self._tts.text_preprocessor.bert_model = self._tts.bert_model
                except Exception:  # 批次66: 导出/ORT 失败在首调时回退, 此处只兜构造
                    pass

            # 兼容补丁: 新版 torchaudio.load 依赖 torchcodec (无 Windows 轮子),
            # 用 soundfile shim 替换 (返回 (C,T) float tensor, 与原版一致)
            import soundfile as _sf
            import torch as _torch
            import torchaudio as _ta

            def _sf_load(path, *a, **k):
                data, sr = _sf.read(str(path), dtype="float32", always_2d=True)
                return _torch.from_numpy(data.T), sr

            _ta.load = _sf_load

    def warmup(self, vits_weights: str | None = None,
               t2s_weights: str | None = None,
               ref_audio: str | None = None):
        """预热: 后台线程调用, 把权重加载从首次合成挪到启动期 (A1)。

        传权重时额外热换到目标权重 — 否则首次流式调用要付 ~12s 的
        init_vits_weights 罚金 (实测 bench_stream_variance)。

        传 ref_audio 时再做前向 dry-run: 把 CUDA kernel 编译 / BERT /
        HuBERT 首跑开销消化在启动期。实测 (2027-01-01 eval_full_report.json):
        无前向预热时首个业务请求 TTFB 20~50s; 预热后稳态首包 1.5~2s。

        批次134 双路径预热: 流式 dry-run 会被上游自动关闭并行推理 + 分桶
        处理, 而非流式路径的"并行推理 + 分桶处理"首次启用另有一次性 JIT
        编译开销 (实测首个非流式请求 RTF 1.51, 稳态 0.83~0.92) — 两条
        路径各跑一次短句, 换首个业务请求干净。注意 dry-run 必须在引擎锁外
        — 它内部走调度准入 + 引擎锁, 而 ``_lock`` 不可重入 (prewarm 原
        _kernel_warm 语义: 流式只取首块即弃, 剩余段由生成器 finally
        cancel + drain)。
        """
        with self._engine_lock():
            self._lazy_init()
            self._ensure_weights(vits_weights, t2s_weights)
        if ref_audio:
            for _ in self.synthesize_stream("引擎预热。", ref_audio,
                                            vits_weights=vits_weights,
                                            split_method="cut0"):
                break
            self.synthesize("引擎预热。", ref_audio,
                            vits_weights=vits_weights,
                            t2s_weights=t2s_weights,
                            split_method="cut0")

    def _ensure_weights(self, vits_weights: str | None,
                        t2s_weights: str | None):
        """热换到目标权重, 同指纹幂等跳过 (批次 9; 批次77 改指纹)。

        上游 init_vits_weights/init_t2s_weights 无条件完整重载 — 稳态下
        连续合成同一音色每次白付 1~3s 权重重载。幂等键含 (路径, mtime, size):
        同路径文件被覆盖时能感知变化, 不会跳过安全预检与重载。
        调用方须持有 self._lock。
        """
        if not (vits_weights or t2s_weights):
            return
        # 批次99 (R4-API-01): 与预检同一基准 (GSV_DIR), 不再按进程 cwd 解析
        vw = resolve_weights_path(vits_weights) if vits_weights else None
        tw = resolve_weights_path(t2s_weights) if t2s_weights else None
        changed = False
        with self._gsv_context():
            if vw:
                vstamp = weights_stamp(vw)
                if self._loaded.get("vits") != vstamp:
                    # 批次38: 安全预检收编到唯一换权点 — 恶意 pickle 在 third_party
                    # torch.load 前拒绝, 覆盖 v2 请求级 / v3 档案 / set_* 全部入口
                    validate_weights_file(vw)
                    # F10: 先失效再加载 — init 中途抛错时上游可能已卸载旧模型,
                    # 若保留旧指纹, 下次同权重请求会误判"已加载"直接用它合成。
                    self._loaded["vits"] = None
                    self._tts.init_vits_weights(vw)
                    self._loaded["vits"] = vstamp
                    changed = True
            if tw:
                tstamp = weights_stamp(tw)
                if self._loaded.get("t2s") != tstamp:
                    validate_weights_file(tw)
                    self._loaded["t2s"] = None
                    self._tts.init_t2s_weights(tw)
                    self._loaded["t2s"] = tstamp
                    changed = True
        if changed:
            # 批次88 (CACHE-01): 换权后段缓存里的 PCM 已属于上一套权重;
            # 旧实现只清 tts_cache, 段缓存默认 128 条/256MB 会继续回放旧人声。
            _seg_cache_clear()
            self._reclaim_after_swap()

    def _reclaim_after_swap(self) -> None:
        """换权后归还旧权重的显存 (实测训练后再合成比冷启动多占 ~1GB)。

        上游 init_* 只做替换: 旧张量引用立即归零, 但 CUDA 缓存分配器会把
        这些块留在保留池里, ``mem_get_info`` 仍算已用。换权是低频操作, 这里
        付一次 gc + empty_cache 的代价, 稳态推理不受影响。
        """
        try:
            import gc
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            logging.getLogger("adr").debug("[gsv] 换权后回收显存失败", exc_info=True)

    @staticmethod
    def _sanitize_text(text: str) -> str:
        """前端符号清洗: '-'/'—'/'~' 在非英文单词内 -> ','(GSV 会把 '-' 读成"减");
        换行 -> ','。英文词内连字符 (GPT-SoVITS) 保留。"""
        import re
        # 任一侧是中文字符即视为分隔符; 两侧皆英文/数字 (GPT-SoVITS) 保留
        text = re.sub(r"(?<=[一-鿿])[-—–~]|[-—–~](?=[一-鿿])", "，", text)
        text = text.replace("\n", "，").replace("\r", "")
        return re.sub(r"，{2,}", "，", text).strip("，")

    @staticmethod
    def _stream_head_split(text: str, max_head: int = 14) -> tuple:
        """W1 首包优化: 从长文本切出短首段 (句末标点优先, 逗号次之)。

        实测 (output/bench_stream.json): 首块延迟 ∝ 首段长度, 45 字长句
        cut1 首包 5.3s / cut0 25.3s。批次 9 再收紧 30→14 字: 首段 AR 生成
        token 数减半 (首包 4.4s→~2.5s), 逗号层 min 6 字早生效 — 2s 级短句
        (16~20 字) 也能在逗号处切出短首段。返回 (首段, 剩余); 无需切分时
        剩余为空串。
        """
        if len(text) <= max_head:
            return text, ""
        win = text[:max_head]
        cut = max((i for i, ch in enumerate(win) if ch in "。！？!?；;"), default=-1)
        if cut >= 6:
            return text[: cut + 1], text[cut + 1:]
        cut = next((i for i, ch in enumerate(win) if ch in "，,、：" and i >= 6), -1)
        if cut >= 6:
            return text[: cut + 1], text[cut + 1:]
        return text, ""

    @staticmethod
    def _split_long(text: str, max_len: int = 40) -> list:
        """批次20 长句优化: 无句读超长段细分, 救 GSV cut 切不开的最坏情况。

        GSV 内部 split (cut1/3/5) 依赖标点 — 一整段无句号的"单长句"会整段
        一次 AR decode: 耗时线性膨胀且发散 (电音/加字) 概率随长度陡增。
        有句读的段交给 GSV 自切 (保留其凑句/分段优化); 仅对无句读且超
        max_len 的段按停顿标点细分, 完全无标点按 max_len+15 硬切兜底。
        """
        if len(text) <= max_len or any(c in text for c in "。！？!?；;"):
            return [text]
        segs, buf = [], ""
        for ch in text:
            buf += ch
            if len(buf) >= max_len and ch in "，,、：:—…" or len(buf) >= max_len + 15:
                segs.append(buf)
                buf = ""
        if buf:
            segs.append(buf)
        return segs

    def synthesize_stream(
        self,
        text: str,
        ref_audio: str,
        prompt_text: str = "",
        text_lang: str = "zh",
        prompt_lang: str = "zh",
        t2s_weights: str | None = None,
        vits_weights: str | None = None,
        split_method: str = "cut3",
        head_seed: int = -1,
        top_k: int = 15,
        top_p: float = 1.0,
        temperature: float = 1.0,
        speed_factor: float = 1.0,
        fragment_interval: float | None = None,
    ):
        """流式合成: 逐块 yield (wav_chunk float32 [-1,1], sr)。

        官方 streaming_mode: 语义 token 分段解码, 首块延迟远小于整段。
        首包优化: 先合成预切的 ≤30 字短首段, 再合成剩余 (W1, 实测首包
        25.3s→2.7s 级)。split_method: cut3 按句号切(默认, 首包最优)
              / cut1 凑四句一切 / cut0 不切 / cut5 按标点切
        head_seed: ≥0 时固定首段采样种子 — 首包延迟从 2.7~4.9s 方差
              收敛到确定值 (后续段仍随机, 不伤韵律多样性)
        top_k / top_p / temperature: GPT 采样参数。默认 (15, 1.0, 1.0)
              为上游流式历史行为; 偏发散, 档案可配保守值压电音 (批次20)
        speed_factor: 语速 (批次21)。仅 ≠1.0 时注入 GSV inputs —
              GSV 流式路径对语速支持不稳, ==1.0 保持历史行为字节级一致
        fragment_interval: 句末静音秒数 (批次33)。None → env
              ADR_TTS_FRAGMENT_INTERVAL (默认 0.3 = GSV 原行为); 置 0 可
              消除句间停顿 (Track E)
        """
        import queue as _queue

        import numpy as np

        text = self._sanitize_text(text)
        ref_audio = str(Path(ref_audio).resolve())
        # 批次99 (R4-API-01): 权重按 GSV_DIR 解析, 与 _ensure_weights 指纹一致
        t2s_weights = resolve_weights_path(t2s_weights) if t2s_weights else None
        vits_weights = resolve_weights_path(vits_weights) if vits_weights else None
        head, rest = self._stream_head_split(text, settings.stream_head_chars())
        segments = ([head, *self._split_long(rest, settings.split_max_chars())]
                    if rest else [text])

        # 批次65 死锁修复: StreamingResponse 在 anyio 线程池逐 next() 迭代本
        # 生成器, 每次 next 可能换线程。旧实现持 _CHDIR_LOCK(RLock)跨 yield,
        # 恢复线程 != 加锁线程 → release 抛 "cannot release un-acquired lock",
        # _CHDIR_LOCK 永久卡死 (批次64 放宽到 N=2 并发后必现)。改法: 持锁的
        # 合成体全程跑在单一 worker 线程 (chdir 窗口仍串行化, RLock 同线程
        # acquire/release), 音频块入队; 本生成器只在锁外取队列并 yield。
        # _admit/_RuntimeProbe/seg 缓存语义不变, 只是归属 worker 线程。
        # 批次82 (#1): 旧 maxsize=8 时消费端停止迭代会让 worker 卡死在 q.put,
        # 而它正持着引擎 _lock → 全站永久阻塞。复审 #6 收口: 改**有界 + 带时限
        # 背压** — 音频块队列按 ADR_TTS_STREAM_QUEUE_MAX (默认 256) 封顶, 满时
        # 生产者最多等 _STREAM_QUEUE_WAIT_SEC, 期间仍响应 cancel; 消费端彻底
        # 停摆则判卡死抛 EngineStalledError 退出, 既不无限堆内存也不永久持锁。
        # 控制帧 (异常/_DONE) 走 _put_ctl, 最多短等几秒绝不无限阻塞。
        try:
            q_max = max(16, int(os.environ.get("ADR_TTS_STREAM_QUEUE_MAX", "256")))
        except ValueError:
            q_max = 256
        q: _queue.Queue = _queue.Queue(maxsize=q_max)
        cancel = threading.Event()
        _DONE = object()

        def _put_ctl(item):
            for _ in range(50):
                try:
                    q.put(item, timeout=0.1)
                    return
                except _queue.Full:
                    if cancel.is_set():
                        return

        def _put_chunk(item):
            deadline = time.perf_counter() + _STREAM_QUEUE_WAIT_SEC
            while not cancel.is_set():
                try:
                    q.put(item, timeout=0.2)
                    return
                except _queue.Full:
                    if time.perf_counter() >= deadline:
                        raise EngineStalledError(
                            f"stream consumer stalled: audio queue full for "
                            f"{_STREAM_QUEUE_WAIT_SEC:.0f}s (max {q_max} chunks)")
            # cancel 置位: 消费端已断连, 丢弃剩余块


        def _produce():
            try:
                with self._admit(), _RuntimeProbe(stream=True) as probe:
                    with self._engine_lock():
                        self._lazy_init()
                        probe.start()   # 计时从模型就绪起: 懒加载不计入 RTF
                        inputs = {
                            "text": head,
                            "text_lang": text_lang,
                            "ref_audio_path": ref_audio,
                            "prompt_text": prompt_text,
                            "prompt_lang": prompt_lang,
                            "top_k": top_k,
                            "top_p": top_p,
                            "temperature": temperature,
                            "text_split_method": split_method,
                            "streaming_mode": True,
                            "parallel_infer": True,
                        }
                        if speed_factor != 1.0:
                            inputs["speed_factor"] = speed_factor
                        fi = _resolve_fragment_interval(fragment_interval)
                        inputs["fragment_interval"] = fi
                        with self._gsv_context():
                            self._ensure_weights(vits_weights, t2s_weights)
                            # 批次85 (#18): 参考音频版本指纹 — 同名档案重建
                            # ref.wav 后 mtime/size 变化, 不再回放旧缓存人声
                            ref_stamp = weights_stamp(ref_audio)
                            # 批次88 (CACHE-01): 权重同样带指纹入 key
                            t2s_stamp = (weights_stamp(t2s_weights)
                                         if t2s_weights else ())
                            vits_stamp = (weights_stamp(vits_weights)
                                          if vits_weights else ())
                            for i, seg in enumerate(segments):
                                if cancel.is_set():   # 断连: 与旧语义一致, 探针不计样本
                                    raise GeneratorExit
                                inputs["text"] = seg
                                seg_seed = (head_seed
                                            if (i == 0 and head_seed >= 0)
                                            else -1)
                                inputs["seed"] = seg_seed
                                ckey = None
                                if _seg_cache_enabled():
                                    ckey = _seg_cache_key(
                                        seg, ref_audio, prompt_text, text_lang,
                                        prompt_lang, split_method, top_k, top_p,
                                        temperature, speed_factor, fi,
                                        t2s_weights, vits_weights,
                                        ref_stamp, seg_seed,
                                        t2s_stamp=t2s_stamp,
                                        vits_stamp=vits_stamp)
                                    hit = _seg_cache_get(ckey)
                                    if hit is not None:
                                        pcm, hit_sr = hit
                                        buf = np.frombuffer(pcm, dtype=np.int16)
                                        probe.chunk(len(buf), int(hit_sr))
                                        _put_chunk(
                                            (buf.astype(np.float32) / 32767.0,
                                             int(hit_sr)))
                                        continue
                                seg_chunks: list = []
                                seg_sr = 32000
                                for sr, chunk in self._tts.run(inputs):
                                    if cancel.is_set():
                                        raise GeneratorExit
                                    chunk = np.asarray(chunk, dtype=np.float32)
                                    if np.abs(chunk).max() > 1.5:
                                        chunk = chunk / 32768.0
                                    seg_chunks.append(chunk)
                                    seg_sr = int(sr)
                                    probe.chunk(len(chunk), seg_sr)
                                    _put_chunk((chunk, int(sr)))
                                if ckey is not None and seg_chunks:
                                    full = (seg_chunks[0] if len(seg_chunks) == 1
                                            else np.concatenate(seg_chunks))
                                    _seg_cache_put(
                                        ckey,
                                        (np.clip(full, -1.0, 1.0) * 32767)
                                        .astype(np.int16).tobytes(),
                                        seg_sr)
            except GeneratorExit:
                pass   # 消费端已断连, 无人读错误
            except BaseException as e:   # noqa: BLE001 — 转发到消费线程重抛
                _put_ctl(("__error__", e))
            finally:
                _put_ctl(_DONE)

        worker = threading.Thread(target=_produce, name="adr-gsv-stream",
                                  daemon=True)
        worker.start()
        done_seen = False
        idle_stalled = False
        out_gain = None   # 输出响度增益 (首块估算后固定)
        try:
            while True:
                try:
                    item = q.get(timeout=_STREAM_IDLE_SEC)
                except _queue.Empty:
                    # 批次86 (CON-01): 上游 run() 卡死时旧实现的 q.get() 无超时,
                    # 消费端永远停在循环里, finally 里的 _mark_stalled 根本执行
                    # 不到 → 引擎锁被永久占住, 后续请求全部排队 (全站假死)。
                    # 静默超时即判定卡死: 主动取消 + 降级, 并把 503 交给调用方。
                    idle_stalled = True
                    raise EngineStalledError(
                        f"合成上游 {_STREAM_IDLE_SEC:.0f}s 无输出, 已判定卡死")
                if item is _DONE:
                    done_seen = True
                    break
                if isinstance(item[0], str) and item[0] == "__error__":
                    raise item[1]
                chunk, sr = item
                # 2026-11-28: 输出响度 — 按首块估算统一增益 (只提升不衰减),
                # 流式逐块同增益, 避免逐块变化带来"抽气"感。
                if out_gain is None:
                    out_gain = _loudness_gain(chunk)
                yield _apply_gain(chunk, out_gain), sr
        finally:
            # 批次82 (#1): 清理带 deadline。旧实现 q.get() 无超时 + join(30)
            # 超时后直接返回: worker 若卡在上游 run() 里就永久持锁, 而且调用
            # 方永远拿不回控制权。现在排空到 deadline 为止 (无界队列下正常
            # 路径不会阻塞), join 有界; 仍未退出则判定引擎卡死并降级。
            cancel.set()
            # 批次86 (CON-01): 已因静默超时判定卡死时跳过 30s 排空 — worker
            # 不会再产出, 直接 join + 降级, 让调用方尽快拿到 503。
            deadline = time.monotonic() + (0.0 if idle_stalled
                                           else _STREAM_DRAIN_SEC)
            while not done_seen:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    # 短超时轮询: 不能用 remaining 一把等死, 要留出
                    # deadline 到点后走 join + 降级判定的机会
                    if q.get(timeout=min(remaining, 0.5)) is _DONE:
                        done_seen = True
                except _queue.Empty:
                    continue
            worker.join(timeout=_STREAM_JOIN_SEC)
            # worker 已退出 = 没有卡死 (deadline 最后一刻完成的也算);
            # 仍存活说明卡在上游 run() 或持锁逻辑里, 不能再复用它。
            if worker.is_alive():
                self._mark_stalled(worker)

    def _run_nonstream(self, inputs: dict) -> tuple:
        """非流式 ``_tts.run`` 的有界等待 (批次94, R3-CON-02)。

        上游卡死时同步调用会让请求线程永久停在 ``run()`` 里: 既不置降级标记,
        看门狗与 ``/readyz`` 也无从判定 → 进程只能等外部超时。这里把调用挪到
        daemon 线程, 调用线程按 ``_NONSTREAM_IDLE_SEC`` 有界等待; 超时即
        ``_mark_stalled`` 并转 ``EngineStalledError`` (503 可重试)。
        """
        import queue as _queue

        q: _queue.Queue = _queue.Queue()
        box: dict = {}

        def _produce():
            try:
                sr, audio = None, None
                for sr, audio in self._tts.run(inputs):
                    pass  # 非流式只 yield 一次完整音频
                box["value"] = (sr, audio)
            except BaseException as e:   # noqa: BLE001 — 转发到调用线程重抛
                box["error"] = e
            finally:
                q.put(None)   # 哨兵: 生产线程已结束

        worker = threading.Thread(target=_produce, name="adr-gsv-nonstream",
                                  daemon=True)
        worker.start()
        try:
            q.get(timeout=_NONSTREAM_IDLE_SEC)
        except _queue.Empty:
            self._mark_stalled(worker, where="非流式")
            raise EngineStalledError(
                f"合成上游 {_NONSTREAM_IDLE_SEC:.0f}s 未返回, 已判定卡死")
        worker.join(timeout=_STREAM_JOIN_SEC)
        if worker.is_alive():
            self._mark_stalled(worker, where="非流式")
            raise EngineStalledError("合成 worker 未正常退出, 已判定卡死")
        if "error" in box:
            raise box["error"]
        return box["value"]

    def synthesize(
        self,
        text: str,
        ref_audio: str,
        prompt_text: str = "",
        text_lang: str = "zh",
        prompt_lang: str = "zh",
        speed_factor: float = 1.0,
        seed: int = -1,
        t2s_weights: str | None = None,   # C2: 微调后的 s1 ckpt
        vits_weights: str | None = None,  # C2: 微调后的 s2 pth
        split_method: str = "cut1",          # 切句方式, 见 synthesize_stream
        top_k: int = 15,
        top_p: float = 1.0,
        temperature: float = 1.0,
        fragment_interval: float | None = None,
    ) -> tuple:
        """零样本克隆朗读: (text, 参考音频) → (wav, sr)。

        Args:
            text: 要朗读的文本
            ref_audio: 参考音频路径 (3-10 秒干净人声最佳)
            prompt_text: 参考音频的文本 (可空, 空则弱化文本条件)
            text_lang / prompt_lang: zh/en/ja/ko/yue 等
            speed_factor: 语速 (1.0 原速)
            seed: -1 随机
            top_k / top_p / temperature: GPT 采样参数 (短句可收 top_k 降跑偏)
        """
        import numpy as np

        text = self._sanitize_text(text)
        # 绝对路径: _gsv_context 会 chdir, 相对路径会丢
        ref_audio = str(Path(ref_audio).resolve())
        # 批次99 (R4-API-01): 权重按 GSV_DIR 解析, 与 _ensure_weights 指纹一致
        t2s_weights = resolve_weights_path(t2s_weights) if t2s_weights else None
        vits_weights = resolve_weights_path(vits_weights) if vits_weights else None
        # 批次63 第三子批: 调度准入 (N=1 硬预算), 计数/报告由调度器持有
        # 批次 67: 跨请求合批门控 — 总开关 (默认开) × 行种子桥 (行隔离
        # 内核, 默认关) × 调度并发 >=3 — 默认配置走 solo。
        # 2027-01-01 实测 (output/eval_full): N=2 时合批纯回退 — solo
        # 9.55s/吞吐 1.24x vs 合批 11.01s/1.07x (凑批等待 + worker 轮次
        # 开销 > 批边际收益, N=2 每轮最多凑 2 行本就无批可合); 并发 >=3
        # 起一轮才可能凑 >2 行, 合批才可能转正。
        coalesce_on = (settings.t2s_coalesce_enabled()
                       and settings.t2s_batch_rng()
                       and settings.scheduler_max_concurrency() >= 3)

        def _build_inputs(with_weights: bool) -> dict:
            d = {
                "text": text,
                "text_lang": text_lang,
                "ref_audio_path": str(ref_audio),
                "prompt_text": prompt_text,
                "prompt_lang": prompt_lang,
                "top_k": top_k,
                "top_p": top_p,
                "temperature": temperature,
                "speed_factor": speed_factor,
                "seed": seed,
                "text_split_method": split_method,
                "return_fragment": False,
                "streaming_mode": False,
                "parallel_infer": True,
                "fragment_interval": _resolve_fragment_interval(fragment_interval),
            }
            if with_weights:
                # 合批 worker 按 (t2s_weights, vits_weights) 热换/分组
                d["t2s_weights"] = t2s_weights
                d["vits_weights"] = vits_weights
            return d

        with self._admit(), _RuntimeProbe(stream=False) as probe:
            if coalesce_on:
                # 请求线程不懒加载 (锁语义与 solo 相反): 懒加载由 worker
                # 轮内持 _lock 完成 — 冷启动 burst 若 12 个请求线程各自
                # 抢锁, 会与 prewarm 争锁串行成数十秒停顿 (实测 50s);
                # 直接排队, 由 worker 单点等待, 请求侧零阻塞。
                probe.start()
                inputs = _build_inputs(with_weights=True)
                # 批次 65 第二子批: 段合批大小 (ADR_TTS_BATCH_SIZE, >1 时
                # to_batch 把多段合成 bs>1 批; 默认 1 不注入 = stock 字节级一致)
                bs = settings.tts_batch_size()
                if bs > 1:
                    inputs["batch_size"] = bs
                # 批次90 (R3-CON-01): 有界等待 — 合批 worker 卡在上游时 future
                # 永不完成, 旧实现无超时 → 请求线程 + 准入槽永久挂起。
                fut = self._coalescer.submit(inputs)
                try:
                    sr, audio = fut.result(timeout=_COALESCE_WAIT_SEC)
                except FuturesTimeout as e:
                    # 批次94 (R3-CON-02): future 永不完成 = worker 多半卡在上游
                    # run() 里; 旧实现只抛 503 不置降级 → 看门狗与 /readyz 全盲
                    self._mark_stalled(None, where="合批")
                    log_event("coalesce_wait_timeout",
                              wait_s=_COALESCE_WAIT_SEC)
                    raise EngineStalledError(
                        f"合批合成等待超时 ({_COALESCE_WAIT_SEC:.0f}s), "
                        f"引擎可能卡住, 请稍后重试") from e
            else:
                with self._engine_lock():
                    self._lazy_init()
                    probe.start()
                    inputs = _build_inputs(with_weights=False)
                    # 批次 65 第二子批: 段合批大小 (ADR_TTS_BATCH_SIZE, >1 时
                    # to_batch 把多段合成 bs>1 批; 默认 1 不注入 = stock 字节级一致)
                    bs = settings.tts_batch_size()
                    if bs > 1:
                        inputs["batch_size"] = bs
                    self._ensure_weights(vits_weights, t2s_weights)
                    with self._gsv_context():
                        # 批次94 (R3-CON-02): 去程有界 — 上游 run() 卡死时不再
                        # 永久占住请求线程, 超时置降级交给看门狗收口
                        sr, audio = self._run_nonstream(inputs)
            if audio is not None:
                probe.chunk(len(audio), int(sr))
        if audio is None:
            raise RuntimeError("GPT-SoVITS 未返回音频")
        audio = np.asarray(audio, dtype=np.float32)
        # 官方返回 int16 量程 (rms ~1600), 归一化到 [-1,1]
        if np.abs(audio).max() > 1.5:
            audio = audio / 32768.0
        # 2026-11-28: 输出响度 — 完整音频一次估算增益, 只提升不衰减
        audio = _apply_gain(audio, _loudness_gain(audio))
        return audio, int(sr)


# ---------------------------------------------------------------------------
# 输出响度 (2026-11-28): 合成结果偏小时按目标 RMS 提升音量。
# - 只增益不衰减 (保留原始动态), 上限 4x, 峰值软限幅 0.98 防爆音
# - 流式用首块估算统一增益, 避免逐块变化造成"抽气"感
# - 记录原始 dBFS / 增益, 供 /system/stats 透传给启动器做"声音偏小"提示
# ---------------------------------------------------------------------------
_SYNTH_TARGET_RMS = 0.10      # ≈ -20 dBFS
_SYNTH_MAX_GAIN = 4.0
_SYNTH_LOW_DBFS = -28.0       # 低于此值视为"声音偏小"
_LAST_SYNTH_DBFS = 0.0
_LAST_SYNTH_GAIN = 1.0


def _loudness_gain(audio) -> float:
    """按目标 RMS 计算增益 (>=1.0, <=4.0), 并记录最近一次的原始响度。"""
    global _LAST_SYNTH_DBFS, _LAST_SYNTH_GAIN
    try:
        import numpy as np

        a = np.asarray(audio, dtype=np.float32)
        rms = float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0
        _LAST_SYNTH_DBFS = 20 * math.log10(max(rms, 1e-8))
        if rms <= 1e-6:
            _LAST_SYNTH_GAIN = 1.0
            return 1.0
        g = min(max(_SYNTH_TARGET_RMS / rms, 1.0), _SYNTH_MAX_GAIN)
        _LAST_SYNTH_GAIN = g
        return g
    except Exception:  # noqa: BLE001 - 响度处理失败不影响出音
        return 1.0


def _apply_gain(audio, gain: float):
    """应用增益 + 峰值限幅 (gain<=1 原样返回, 不额外拷贝)。"""
    if gain <= 1.0001:
        return audio
    import numpy as np

    return np.clip(np.asarray(audio, dtype=np.float32) * float(gain), -0.98, 0.98)


def synth_level_state() -> dict:
    """最近一次合成的原始响度/增益 (只读, 不触发加载)。"""
    return {
        "dbfs": round(_LAST_SYNTH_DBFS, 1),
        "gain": round(_LAST_SYNTH_GAIN, 2),
        "low": bool(_LAST_SYNTH_DBFS < _SYNTH_LOW_DBFS and _LAST_SYNTH_GAIN >= 2.0),
    }


_ENGINE: GSVEngine | None = None
_ENGINE_LOCK = threading.Lock()  # 批次41a: 单例创建锁 (多线程首次并发防多实例)
_LOADING = False   # 后台预热进行中 (服务启动期, 供控制台显示引擎三态)
# F7: 模型加载墙钟起点 — lazy_init 卡在 import/权重下载时也纳入看门狗
_LOADING_SINCE = 0.0
_LOAD_TOKEN: object | None = None
_LOAD_STALL_SEC = 3600.0  # 加载/预热持续超过 1h 视为卡死 (正常首启 < 10min)

# 2026-12-05: 训练占用门闩 — 训练前 console 释放推理引擎并置位; 训练收尾
# (或启动失败/停止) 清除。置位期间 _lazy_init 拒绝懒加载重建, 防止合成请求
# 在训练中途把整套模型拉回显存与训练子进程争抢 (双 OOM 源)。
_TRAIN_HOLD = False
_TRAIN_HOLD_LOCK = threading.Lock()
# 训练占用期间看门狗每轮都会命中「降级/加载卡死」判定; 只在首次命中时告警,
# 否则每 15s 刷一条 warning 把真正的训练日志淹掉。
_HOLD_WARNED = False


def set_train_hold(on: bool) -> None:
    """训练开始/结束时由 console 调用: 置位期间禁止懒加载重建推理引擎。"""
    global _TRAIN_HOLD, _HOLD_WARNED
    with _TRAIN_HOLD_LOCK:
        _TRAIN_HOLD = bool(on)
        if not on:
            _HOLD_WARNED = False  # 训练收尾后允许下一次卡死重新告警
    logging.getLogger("adr").info("[gsv] train_hold = %s", _TRAIN_HOLD)


def _mark_loading_start(token: object) -> None:
    global _LOADING_SINCE, _LOAD_TOKEN
    if _LOADING_SINCE <= 0:
        _LOADING_SINCE = time.monotonic()
        _LOAD_TOKEN = token


def _mark_loading_end(token: object) -> None:
    global _LOADING_SINCE, _LOAD_TOKEN
    if _LOAD_TOKEN is token:
        _LOADING_SINCE = 0.0
        _LOAD_TOKEN = None


def loading_seconds() -> float:
    """F7: 当前模型加载/预热已持续秒数 (0 = 未在加载)。"""
    return 0.0 if _LOADING_SINCE <= 0 else max(
        0.0, time.monotonic() - _LOADING_SINCE)


_STAGE = ""        # 预热细分阶段: queued/importing/loading/kernel/failed (供前端实时显示)
# 工作实际模式: 引擎本轮实际落地的推理设备与显卡 (未加载时为空, 由 runtime_info 推断)
_RUNTIME_INFO: dict = {"device": "", "gpu_index": 0, "gpu_name": ""}
# 批次73: 预热失败原因摘要 (traceback 末几行, 最多 1200 字)。原实现 failed 只
# log.warning, 前端与壳只见"失败"二字, 用户无从判断是缺权重 / 显存不足 / 依赖坏。
_STAGE_ERROR = ""


def is_loading() -> bool:
    """引擎后台预热是否进行中 (进程级, 不触发加载)。"""
    return _LOADING


def is_ready() -> bool:
    """引擎是否已就绪可合成 (_tts 权重已加载, 不触发加载)。

    批次88 (BUG-05): 与实例属性 `is_ready` 对齐, 降级标记置位后不再报 ready,
    否则 CON-01 卡死后 /health 与桌面壳探活仍持续放流量进来。
    """
    return (_ENGINE is not None and _ENGINE._tts is not None
            and not _ENGINE._stalled)


def is_stalled() -> bool:
    """引擎是否处于卡死降级态 (批次90, 供 /readyz 与看门狗; 不触发加载)。"""
    return _ENGINE is not None and bool(_ENGINE._stalled)


def runtime_info() -> dict:
    """工作实际模式快照 (不触发加载): 实际设备/显卡; 未加载时按配置推断。"""
    info = dict(_RUNTIME_INFO)
    if not info.get("device"):
        dev = "cpu"
        try:
            d = settings.tts_device()
            if d == "auto":
                t = sys.modules.get("torch")
                if t is not None:
                    # 与引擎实际选择同口径: 驱动看得到但轮子不含该架构时按 CPU 报
                    from adr.core.device import cuda_callable
                    dev = "cuda" if cuda_callable() else "cpu"
            elif d == "cuda":
                # torch 已加载则按实际可调用性汇报 (设置选 cuda 但回退 CPU 时
                # 不能再显示 cuda, 否则总览与真实运行设备不一致)
                t = sys.modules.get("torch")
                if t is None:
                    dev = "cuda"
                else:
                    from adr.core.device import cuda_callable
                    dev = "cuda" if cuda_callable() else "cpu"
            elif d == "cpu":
                dev = "cpu"
        except Exception:
            dev = "cpu"
        info["device"] = dev
    return info


def degraded_seconds() -> float:
    """引擎连续降级时长 (秒), 0 = 未降级 (批次90, 供 /readyz 与看门狗)。

    只认 ``_degraded_since``: 卡死 worker 持锁时 ``_stalled`` 会被
    ``_drop_stalled_model`` 提前清掉, 但重建会卡在 ``_lock`` / ``_CHDIR_LOCK``
    上, 引擎实际仍不可用 — 计时起点必须保留到 TTS 真正重建成功。
    """
    eng = _ENGINE
    if eng is None or eng._degraded_since is None:
        return 0.0
    return max(0.0, time.monotonic() - eng._degraded_since)


def watchdog_grace_sec() -> float:
    """看门狗降级容忍秒数 (ADR_ENGINE_WATCHDOG_SEC, 默认 300; 0 = 关闭)。"""
    raw = os.environ.get("ADR_ENGINE_WATCHDOG_SEC", "")
    try:
        return max(0.0, float(raw) if raw.strip() else _WATCHDOG_DEFAULT_SEC)
    except ValueError:
        return _WATCHDOG_DEFAULT_SEC


def start_watchdog(on_exit=None) -> bool:
    """启动进程级看门狗 (批次90, 幂等; 已在跑返回 False)。

    只应由服务入口 (``python -m adr.server``) 调用 — 库/测试不启动, 避免测试
    进程被误杀。``on_exit`` 是退出前清理回调 (回收训练/门禁/下载子进程)。
    """
    global _WATCHDOG_STARTED
    grace = watchdog_grace_sec()
    if grace <= 0:
        logging.getLogger("adr").info(
            "[watchdog] 已关闭 (ADR_ENGINE_WATCHDOG_SEC=0)")
        return False
    with _WATCHDOG_LOCK:
        if _WATCHDOG_STARTED:
            return False
        _WATCHDOG_STARTED = True
    threading.Thread(target=_watchdog_loop, args=(grace, on_exit),
                     name="adr-engine-watchdog", daemon=True).start()
    logging.getLogger("adr").info(
        "[watchdog] 已启动: 引擎降级超过 %.0fs 未恢复即退出进程 (exit %d, "
        "交由 Docker restart policy / 桌面壳 supervise 重启)",
        grace, _WATCHDOG_EXIT_CODE)
    return True


def _watchdog_bail(what: str, waited: float, threshold: float, on_exit,
                   **fields) -> None:
    """看门狗统一退出路径: critical 日志 + 审计事件 + 清理回调 + 硬退出。"""
    # 2026-12-06: 训练占用期间引擎按设计是「已重置/未加载」, 降级与加载卡死
    # 判定都失去意义; 此时硬退会连同训练子进程整树杀掉, 训练白跑。让看门狗
    # 本轮静默跳过, 训练收尾 (门闩清除) 后若仍异常再走正常退出。
    if _TRAIN_HOLD:
        global _HOLD_WARNED
        if not _HOLD_WARNED:
            _HOLD_WARNED = True
            logging.getLogger("adr").warning(
                "[watchdog] %s %.0fs (阈值 %.0fs) 但训练占用中, 暂不退出进程"
                " (训练期间仅提示一次)", what, waited, threshold)
        return
    logging.getLogger("adr").critical(
        "[watchdog] %s %.0fs (阈值 %.0fs): 无法在进程内回收,"
        "退出进程交由外部守护重启", what, waited, threshold)
    log_event("engine_watchdog", action="exit", waited_s=round(waited, 1),
              threshold_s=threshold, **fields)
    if on_exit is not None:
        try:
            on_exit()
        except Exception:
            logging.getLogger("adr").warning(
                "[watchdog] 退出前清理子进程失败", exc_info=True)
    try:
        logging.shutdown()
    except Exception:
        pass
    os._exit(_WATCHDOG_EXIT_CODE)


def _watchdog_loop(grace: float, on_exit) -> None:
    while True:
        time.sleep(_WATCHDOG_POLL_SEC)
        waited = degraded_seconds()
        if waited >= grace:
            _watchdog_bail("引擎已降级", waited, grace, on_exit,
                           degraded_s=round(waited, 1))
        # F7: lazy_init / prewarm 卡在 import / 权重下载 / 编译时
        # ``_degraded_since`` 永不置位, 旧看门狗对此全盲 — 按加载墙钟单独兜住。
        loading_for = loading_seconds()
        if loading_for >= _LOAD_STALL_SEC:
            _watchdog_bail("模型加载卡死", loading_for, _LOAD_STALL_SEC, on_exit,
                           loading_s=round(loading_for, 1))


def stage() -> str:
    """预热细分阶段 (人读字符串, 不触发加载): ready 优先, 其余见 _STAGE。"""
    if is_ready():
        return "ready"
    return _STAGE


def stage_error() -> str:
    """预热失败原因摘要 (批次73; 非 failed 阶段返回空串, 不触发加载)。

    取 traceback 末几行 (异常类型 + 消息 + 最后两帧), 截断到 1200 字:
    过长的栈在预热页展开区反而看不清, 用户要的是"哪一步因为什么炸了"。
    """
    return _STAGE_ERROR if _STAGE == "failed" else ""


def _error_summary(exc: BaseException) -> str:
    """把异常整理成人读摘要 (纯函数, 单测覆盖)。

    审计 S2/S10: /health 免鉴权, 原实现直接回 traceback 末 6 行 — 其中
    "File \"C:\\Users\\<用户名>\\...\"" 会泄露本机绝对路径与安装形态。
    这里只保留 "异常类型: 消息", 再抹掉盘符路径/用户目录, 不返回任何栈帧。
    """
    msg = str(exc).strip().replace("\r", " ")
    txt = f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__
    # 抹掉 Windows 盘符绝对路径与 POSIX 绝对路径 (保留文件名部分便于定位)
    txt = re.sub(r"[A-Za-z]:\\[^\s\"']+", lambda m: Path(m.group(0)).name, txt)
    txt = re.sub(r"(?<![\w.])/(?:[\w.\-]+/)+[\w.\-]+",
                 lambda m: Path(m.group(0)).name, txt)
    if len(txt) > 1200:
        txt = "…" + txt[-1200:]
    return txt


def stage_text() -> str:
    """downloading 阶段的实时进度文案 (批次44 下载提示), 其余阶段返回空串。

    由 server stats 透传 → 桌面壳轮询 → prewarm 页显示下载进度。
    """
    if _STAGE != "downloading":
        return ""
    try:
        from adr.models import gsv_bootstrap

        st = gsv_bootstrap.status()
    except Exception:
        return "正在下载预训练模型…"
    b = st.get("stage")
    if b == "downloading":
        done, total = st.get("downloaded", 0), st.get("total", 0)
        mb = done / 1048576
        if total > 0:
            txt = (f"正在下载 {st.get('file', '')} "
                   f"{mb:.1f}/{total / 1048576:.1f} MB ({int(done * 100 / total)}%)")
            spd = st.get("speed_bps") or 0
            if spd > 0:
                try:
                    from adr.core.downloader import fmt_eta
                    txt += f" · {spd / 1048576:.2f} MB/s · 剩余 {fmt_eta(st.get('eta_sec'))}"
                except Exception:  # noqa: BLE001 - 文案附加项失败不影响主进度
                    pass
            return txt
        return f"正在下载 {st.get('file', '')} {mb:.1f} MB"
    if b == "extracting":
        return f"正在解压 {st.get('file', '')}…"
    if b == "verifying":
        return f"正在校验 {st.get('file', '')}…"
    return "正在下载预训练模型…"


def queue_depth() -> int:
    """进程级排队数 (批次23, 引擎未初始化时 0)。"""
    return _ENGINE.queue_depth() if _ENGINE is not None else 0


def synth_busy() -> int:
    """进程级合成中请求数 (批次23, 引擎未初始化时 0)。"""
    return _ENGINE.synth_busy() if _ENGINE is not None else 0


def sched_stats() -> dict | None:
    """进程级调度报告 (批次63, 引擎未初始化时 None, 不触发加载)。"""
    return _ENGINE.sched_stats() if _ENGINE is not None else None


def get_gsv_engine() -> GSVEngine:
    """进程级单例 (批次41a: 双重检查锁 — 已初始化后走无锁快路径,
    多线程首次并发调用只创建一个实例)。"""
    global _ENGINE
    if _ENGINE is None:
        with _ENGINE_LOCK:
            if _ENGINE is None:
                _ENGINE = GSVEngine()
    return _ENGINE


def reset_engine(reason: str = "manual", wait_sec: float = _LOCK_WAIT_SEC) -> bool:
    """重置已创建的引擎实例 (不新建; 未初始化返回 False)。

    只丢弃模型与权重指纹, 不拉起加载 — 调用方 (手动重启 / OOM 自愈) 决定
    是否随后 ``prewarm()`` 重建。
    """
    eng = _ENGINE
    if eng is None:
        return False
    return eng.reset(reason, wait_sec=wait_sec)


def prewarm(default_profile: str | None = None) -> None:
    """后台预热入口 (批次26): 阻塞调用, 放后台线程跑。

    状态机 queued→importing→loading→kernel→ready/failed 由本函数独占管理
    (_LOADING/_STAGE 只在模块内部读写, 外部经 is_loading()/stage() 只读观察)。
    服务端 (server/app.py) 启动线程调用; 桌面壳 prewarm 页面轮询 stage() 显示。
    失败不致命 (首次合成时仍会按需加载), 只打日志。
    """
    global _LOADING, _STAGE, _STAGE_ERROR
    log = logging.getLogger("adr.models.gsv_engine")
    _LOADING = True
    _mark_loading_start("prewarm")  # F7: 预热也纳入看门狗加载计时
    _STAGE_ERROR = ""  # 批次73: 重试时清掉上一轮失败原因
    _STAGE = "queued"
    try:
        _STAGE = "importing"  # import torch + GSV 模块 (最耗时可达 20s)
        from adr.models.voice_library import list_voices, load_voice

        prof_name = default_profile
        if not prof_name:
            voices = list_voices()
            prof_name = voices[0] if voices else None
        kw: dict = {}
        prof = None
        if prof_name:
            try:
                prof = load_voice(prof_name)
                kw = {"vits_weights": prof.get("vits_weights"),
                      "t2s_weights": prof.get("t2s_weights")}
                # S6: 档案名可能是人名 — 日志只留指纹
                from adr.core.audit import text_fp
                log.info("[prewarm] 用音色档案 (fp=%s) 的权重预热",
                         text_fp(prof_name))
            except Exception:
                prof = None  # 档案损坏 → 退回纯预训练权重
        # 批次44: 预训练资源 bootstrap — 便携包不含底模, 首启按需下载+解压
        # (已就位时 pending() 为空, 零开销直接过)
        from adr.models import gsv_bootstrap

        if gsv_bootstrap.pending():
            _STAGE = "downloading"  # 进度经 stage_text() → stats → 壳透传
            gsv_bootstrap.ensure()
        # 批次127: ASR 模型 (whisper medium / Fun-ASR-Nano / fsmn-vad) 首启下齐
        # 并做 sha256 校验 — 不在训练时才联网, 避免代理/网络抖动让训练在 2/7 失败。
        # 失败只记日志: TTS 不依赖它们, 训练时仍会走一次现场下载。
        if gsv_bootstrap.asr_needs_work():
            _STAGE = "downloading"
            log.info("[prewarm] ASR 模型缺失或指纹过期, 开始下载/校验…")
            try:
                failed_models = gsv_bootstrap.ensure_asr_models()
                if failed_models:
                    log.warning("[prewarm] ASR 模型未就绪 (训练时将重试): %s",
                                ", ".join(failed_models))
            except Exception as e:  # noqa: BLE001 - 预取异常不阻断 TTS
                log.warning("[prewarm] ASR 模型预取异常: %s", e)
        _STAGE = "loading"    # 权重加载进显存
        eng = get_gsv_engine()
        weights = {k: v for k, v in kw.items() if v}

        def _kernel_warm() -> bool:
            # kernel JIT 预热: 否则首次合成再付 ~14s CUDA 编译 (只取首块)。
            # 收口到 engine.warmup(ref_audio=...) — 引擎级统一入口 (服务/
            # 评测/测试共用), 语义与原 dry-run 等价 (权重已热换则幂等跳过)。
            if not prof:
                return False
            eng.warmup(vits_weights=kw.get("vits_weights"),
                       ref_audio=prof["ref_audio"])
            return True

        def _fallback_cpu(reason: BaseException) -> None:
            """GPU 预热/内核阶段失败 → 丢弃 GPU 模型, 固定 CPU 重建。

            防止"显示有卡、运行崩溃": 预热报 ready 但每次合成都在第一个
            kernel 抛异常。只降不升; 之后进程按 CPU 跑 (重启后重新探测)。
            """
            log.warning("[prewarm] GPU 不可用, 降级 CPU 重建引擎: %s",
                        _error_summary(reason))
            log_event("gpu_fallback", stage="prewarm",
                      reason=_error_summary(reason))
            reset_engine("gpu-fallback", 0)
            try:
                eng.config.device = "cpu"
            except Exception:
                pass
            _RUNTIME_INFO["device"] = ""
            _RUNTIME_INFO["gpu_name"] = ""

        try:
            eng.warmup(**weights)
        except Exception as e:
            # F12: 档案权重文件损坏/不兼容时不让整个预热失败 — 退回预训练权重
            if not weights:
                if (_RUNTIME_INFO.get("device") == "cuda"
                        and _is_cuda_runtime_error(e)):
                    _fallback_cpu(e)
                    eng.warmup()
                else:
                    raise
            else:
                log.warning("[prewarm] 档案权重加载失败, 退回预训练权重: %s",
                            _error_summary(e))
                log_event("prewarm", degraded=True, reason=_error_summary(e))
                kw = {}
                # 注意: reset_engine 是模块级函数, 不是 GSVEngine 的方法
                # (此前写成 eng.reset_engine 会在"档案权重降级"分支直接 AttributeError,
                #  整个预热以 failed 收场, 前端只能看到引擎未就绪)。
                reset_engine("prewarm-degraded", 0)
                try:
                    eng.warmup()
                except Exception as e2:
                    if (_RUNTIME_INFO.get("device") == "cuda"
                            and _is_cuda_runtime_error(e2)):
                        _fallback_cpu(e2)
                        eng.warmup()
                    else:
                        raise
        log.info("[prewarm] GPT-SoVITS 引擎就绪")
        try:
            _STAGE = "kernel"
            if _kernel_warm():
                log.info("[prewarm] kernel 预热完成, 首次合成即秒级")
            else:
                log.info("[prewarm] 无可用参考音频, 跳过 kernel 预热")
        except Exception as e:
            log.warning("[prewarm] kernel 预热失败 (不影响功能): %s", e)
            if (_RUNTIME_INFO.get("device") == "cuda"
                    and _is_cuda_runtime_error(e)):
                try:
                    _fallback_cpu(e)
                    eng.warmup(**{k: v for k, v in kw.items() if v})
                    _kernel_warm()
                    log.info("[prewarm] GPU 内核预热失败, 已降级 CPU 完成预热")
                except Exception as e2:
                    log.warning("[prewarm] CPU 降级预热失败: %s",
                                _error_summary(e2))
                    _STAGE = "failed"
                    _STAGE_ERROR = _error_summary(e2)
                    return
            elif not eng.is_ready:
                # 上游 run() 超时会置降级位: 这时必须报 failed, 报 ready 会让
                # /health 自相矛盾 (stage=ready / engine_ready=false), 桌面壳
                # 也会据此提前放行到控制台。交给 failed 分支 + 看门狗收口。
                _STAGE = "failed"
                _STAGE_ERROR = _error_summary(e)
                return
        _STAGE = "ready"
        # 空闲期后台 profile + policy (仅 ready 态调度, failed 不触发)
        _schedule_idle_profile()
    except Exception as e:
        _STAGE = "failed"
        # 批次73: 保留失败摘要并经 stage_error() → health → 预热页展示,
        # 不再只落一行 warning 让用户对着"预热失败"猜原因。
        _STAGE_ERROR = _error_summary(e)
        # 显存上限过低的直接后果是加载期 OOM, 而 health 只会显示 torch 原文
        # ("819.15 MiB allowed"), 用户看不出是自己在向导里填的百分比导致 —
        # 补一句可操作的归因 (只在上限已配置时追加, 默认不限的机器不受影响)。
        _frac = settings.gpu_mem_fraction()
        if _frac is not None and is_cuda_oom(e):
            _STAGE_ERROR += (f"\n显存上限被设置为总显存的 {_frac * 100:.0f}%"
                             " (首启向导/设置里的「显存上限」): 模型加载约需 2GB,"
                             " 超出上限即报此错。请调高上限或留空(不限制)后重启。")
        log.warning("[prewarm] GSV 预热失败 (首次合成时将现场加载): %s\n%s",
                    e, _STAGE_ERROR)
    finally:
        _LOADING = False
        _mark_loading_end("prewarm")


_PROFILE_IDLE_DELAY = 10.0  # 秒: 预热 ready 后的空闲期, 之后再启动后台采样
_PROFILE_BUILD_DELAY = 3.0  # 秒: 建档后的短缓冲 (让建档请求的响应先回)
_PROFILE_LOCK = threading.Lock()
# idle=可调度 / running=采样中 / done=本进程不再调度 (已有 profile、已测完或失败)
_PROFILE_STATE = "idle"


def _start_profile(delay: float) -> bool:
    """调度后台 profile + policy; 非 idle 态不重复启动。返回是否启动了线程。"""
    global _PROFILE_STATE
    with _PROFILE_LOCK:
        if _PROFILE_STATE != "idle":
            return False
        _PROFILE_STATE = "running"
    threading.Thread(target=_idle_profile_worker, args=(delay,),
                     name="adr-idle-profile", daemon=True).start()
    return True


def _schedule_idle_profile() -> None:
    """预热 ready 后调度后台 profile + policy。

    daemon 线程: 先等空闲期, 再等引擎无排队/无合成。本机已有 profile 则
    本进程不再调度; 档案库为空 (profiler 至少需要一个档案) 则退回 idle,
    建档后由 try_schedule_profile 当场补跑, 不必等下次启动。
    采样经引擎调度器排队, 期间到来的用户请求排队等本次测完。
    """
    _start_profile(_PROFILE_IDLE_DELAY)


def try_schedule_profile() -> None:
    """建档 / 导入档案成功后调用: 本机尚无 profile 则当场调度后台采样。

    调用方 (save_voice_auto / import_voice) 不应因此失败, 故吞掉一切异常。
    """
    try:
        _start_profile(_PROFILE_BUILD_DELAY)
    except Exception as e:
        logging.getLogger("adr.models.gsv_engine").warning(
            "[profile] 建档后调度采样失败 (不影响建档): %s", e)


def _idle_profile_worker(delay: float = _PROFILE_IDLE_DELAY) -> None:
    import time
    global _PROFILE_STATE
    log = logging.getLogger("adr.models.gsv_engine")
    final = "done"
    try:
        time.sleep(delay)
        from adr.core import policy, profiler

        existing = profiler.load_profile()
        if existing is not None:
            log.info("[profile] 本机已有 profile, 跳过后台采样")
            # 换包后当前设备画像已在, 但 policy.json 是另一设备生成的: 就地重新生成
            pol = policy.load()
            if pol is None or not policy._device_matches(pol):
                policy.generate(existing)
                policy.apply()
                log.info("[profile] policy 与当前设备不一致, 已按本设备画像重新生成")
            return
        from adr.models.voice_library import list_voices

        if not list_voices():
            final = "idle"   # 建档后可再调度
            log.info("[profile] 档案库为空, 跳过后台采样 (建档后自动补跑)")
            return
        eng = get_gsv_engine()
        while eng.queue_depth() > 0 or eng.synth_busy() > 0:
            time.sleep(1.0)
        log.info("[profile] 服务端空闲, 开始后台采样")
        result = profiler.run_profile()
        # 先落盘 profile: 否则下次启动 load_profile 仍为空, 每次都重采
        profiler.save_profile(result)
        # 采样完成立即生成 policy 并应用, 后续请求即受益
        policy.generate(result)
        policy.apply()
        log.info("[profile] 采样完成, policy 已生成并应用")
    except Exception as e:
        log.warning("[profile] 后台采样失败 (不影响功能): %s", e)
    finally:
        with _PROFILE_LOCK:
            _PROFILE_STATE = final
