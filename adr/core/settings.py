"""服务与运行时开关配置单源 (批次36)。

所有 ``ADR_`` 前缀环境变量的**变量名、默认值、解析口径**只在本文件出现
一次; 各面 (server / models) 的裸 ``os.environ`` 读取统一改调这里的具名
函数。排查配置问题时只看这一个文件。

刻意做成**函数式读取**而非启动快照:
1. tests 大量 monkeypatch.setenv 后即时调 create_app / 缓存函数
   (test_server_api / test_server_security / test_gsv_seg_cache),
   快照会让 setenv 静默失效;
2. 运行中切腿语义有意保留 — gsv_engine 的 empty_cache 节流实时读 env
   支持同进程 A/B 基准 (批次33)。

不在此收编:
- ADR_DATA_DIR / ADR_CONFIG / ADR_PRESET — 已有各自单点 (core/config.py);
- rvc_engine 的 weight_root 等 / HF_HUB_CACHE — 第三方库桥接变量, 非配置面;
- ADR_T2S_CUDAGRAPH / ADR_T2S_STATIC_KV / ADR_T2S_CUDAGRAPH_BUCKETS — 是写默认值
  (setdefault) 的引擎启动行为, 留在 gsv_engine。

**这些例外以及全仓所有 ``ADR_*`` 变量统一登记在下方 ENV_REGISTRY**（M1）:
新增变量必须同时登记, 否则 ``tests/test_env_registry.py`` 失败。

Policy (core/policy.py, v1.3.x) 只会往 env 写 ADR_TORCH_THREADS /
ADR_TTS_STREAM_HEAD / ADR_TTS_SPLIT_MAX, 且不覆盖显式 env; 本文件读取口径不变。

各函数解析口径与被替换的原地读取**逐字等价** (含容错回退), 不统一不重构。
"""
from __future__ import annotations

import logging
import math
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

_log = logging.getLogger("adr.settings")


def ensure_runtime_bins_on_path() -> None:
    """批次71 (依赖自包含): 把 ``REPO_ROOT/bin`` 前置进 PATH。

    安装环境 REPO_ROOT = runtime 根, bin\\ 随包带 ffmpeg.exe / ffprobe.exe
    (build_runtime.ps1 Step6)。GSV 训练切片 (tools/my_utils.py) 与 uvr5 裸调
    ``"ffmpeg"`` 只认 PATH; audio_codec / doctor / console._probe_audio 也经
    shutil.which 定位 — 不注入则随包 ffmpeg 对所有调用点不可见。

    幂等 (PATH 精确条目比对); 开发/容器环境无 bin\\ 时 no-op。
    """
    b = REPO_ROOT / "bin"
    if not b.is_dir():
        return
    bs = str(b)
    parts = os.environ.get("PATH", "").split(os.pathsep)
    if bs not in parts:
        os.environ["PATH"] = bs + os.pathsep + os.pathsep.join(parts)


# 模块级执行: server / console / doctor 等所有入口最终都 import 本模块,
# 收口在这里才能覆盖全部启动路径 (python -m adr.server、server.bat、壳拉起)
ensure_runtime_bins_on_path()

# ===== 环境变量登记表 (M1, 批次129) =====
# 全仓 ``ADR_*`` 环境变量的唯一名单。新增 / 删除变量必须同步本表:
# ``tests/test_env_registry.py`` 双向断言 —— 源码有而表缺、表有而源码无, 均失败。
#
# 取值 = 读取方 (用于排查"这个变量归谁管"), 不是默认值:
#   settings  本文件 (服务/引擎开关单源)
#   config    数据目录 / 预设推导 (core/config.py)
#   server    adr/server 就地读取 (启动校验 / 日志 / 参数归一 / 上传上限)
#   engine    adr/models 引擎与内核补丁
#   training  训练侧 (DataLoader / 进程数)
#   console   控制台训练·模型·自检
#   import    音色包导入上限 (models/voice_package.py)
#   bootstrap 底模下载与引导
#   cli       推理管线上限 (inference/pipeline.py)
#   shell     Tauri 壳读取或注入 (desktop/src-tauri)
ENV_REGISTRY: dict[str, str] = {
    # --- 服务面鉴权 / CORS / 请求体 ---
    "ADR_TTS_API_KEY": "settings",
    "ADR_ALLOW_QUERY_API_KEY": "settings",
    # 历史凭据名 / 访问日志开关: 只作为子进程 env 清除名单与入口开关出现
    "ADR_API_KEY": "console",
    "ADR_ADMIN_PASSWORD": "console",
    "ADR_ACCOUNT_PASSWORD": "console",
    "ADR_ACCESS_LOG": "server",
    "ADR_ALLOW_UNAUTHENTICATED": "server",
    "ADR_CORS_ORIGINS": "settings",
    "ADR_ALLOWED_HOSTS": "settings",
    "ADR_TTS_AUDIO_ROOTS": "settings",
    "ADR_MAX_BODY_MB": "settings",
    "ADR_PROFILE_IMPORT_MAX_MB": "server",
    "ADR_FFMPEG_TIMEOUT_SEC": "server",
    "ADR_LOG_LEVEL": "server",
    # 界面语言 (壳 config.rs 注入, settings_store 默认值回退)
    "ADR_UI_LANG": "shell",
    "ADR_ENGINE_WATCHDOG_SEC": "engine",
    # 文档中心在线拉取基址 (adr/server/docs_api.py, 默认官方仓库 main 分支)
    "ADR_DOCS_ONLINE_BASE": "server",
    # --- 合成参数上限 ---
    "ADR_TTS_MAX_TEXT_CHARS": "server",
    "ADR_TTS_MAX_QUEUE": "server",
    "ADR_TTS_REF_MAX_MB": "server",
    "ADR_TTS_COALESCE_QUEUE_MAX": "engine",
    "ADR_TTS_STREAM_QUEUE_MAX": "engine",
    "ADR_TTS_SPEED_MIN": "server",
    "ADR_TTS_SPEED_MAX": "server",
    "ADR_TTS_WEIGHTS_MAX_MB": "engine",
    # 权重搜索目录追加 (adr/models/voice_library.py, os.pathsep 分隔)
    "ADR_WEIGHTS_DIRS": "engine",
    "ADR_INFER_MAX_TEXT_CHARS": "cli",
    "ADR_INFER_MAX_TIMESTEPS": "cli",
    # --- 缓存 ---
    "ADR_TTS_CACHE": "settings",
    "ADR_TTS_CACHE_DIR": "settings",
    "ADR_TTS_CACHE_MAX": "settings",
    "ADR_TTS_CACHE_MB": "settings",
    # 单条缓存体积上限 (默认 64MB; 0 = 不限制)
    "ADR_TTS_CACHE_ENTRY_MB": "settings",
    "ADR_TTS_CACHE_TTL_DAYS": "settings",
    "ADR_SEG_CACHE": "settings",
    "ADR_SEG_CACHE_MAX": "settings",
    "ADR_SEG_CACHE_MB": "settings",
    # --- 引擎 / 设备 / 加速 ---
    "ADR_TTS_DEVICE": "settings",
    "ADR_TORCH_THREADS": "settings",
    "ADR_GPU_MEM_FRACTION": "settings",
    "ADR_TTS_DEFAULT_PROFILE": "settings",
    "ADR_TTS_FRAGMENT_INTERVAL": "settings",
    "ADR_TTS_KEEP_TQDM": "settings",
    "ADR_TTS_KEEP_EMPTY_CACHE": "settings",
    "ADR_TTS_BATCH_SIZE": "settings",
    "ADR_T2S_BATCH_RNG": "settings",
    "ADR_T2S_COALESCE": "settings",
    "ADR_T2S_COALESCE_BATCH": "settings",
    "ADR_T2S_CUDAGRAPH": "engine",
    "ADR_T2S_CUDAGRAPH_BUCKETS": "engine",
    "ADR_T2S_STATIC_KV": "engine",
    "ADR_AR_SYNC_EVERY": "engine",
    "ADR_AR_SYNC_LEGACY": "engine",
    "ADR_AR_DEBUG_TOKENS": "engine",
    # --- 调度 / 流式 / Runtime 闭环 ---
    "ADR_SCHED_MAX_CONCURRENCY": "settings",
    "ADR_TTS_STREAM_HEAD": "settings",
    "ADR_TTS_SPLIT_MAX": "settings",
    "ADR_RUNTIME_AUTOTUNE": "settings",
    # --- 训练 ---
    "ADR_S2_NUM_WORKERS": "training",
    "ADR_TRAIN_TIMEOUT": "console",
    "ADR_MODEL_DL_TIMEOUT": "console",
    # 建档任务超时 (秒): 超过判失败, 释放 working 占位并作废旧 worker
    "ADR_PROFILE_TIMEOUT": "console",
    # 训练结束后等待门禁进程补完末尾轮次的上限 (秒)
    "ADR_GATE_DRAIN_TIMEOUT": "console",
    # --- 声音安全 / 条款 ---
    "ADR_SAFETY_AUDIT": "settings",
    "ADR_WAV_METADATA": "settings",
    "ADR_AGREE_TERMS": "settings",
    # --- 数据 / 资产 ---
    "ADR_DATA_DIR": "config",
    "ADR_CONFIG": "config",
    "ADR_PRESET": "config",
    "ADR_MODEL_SOURCE": "bootstrap",
    "ADR_DOWNLOAD_RATE_MBPS": "bootstrap",
    "ADR_IMPORT_MAX_INMEM_MB": "import",
    "ADR_IMPORT_MAX_TOTAL_MB": "import",
    # --- 仅桌面壳 ---
    "ADR_DESKTOP_PYTHON": "shell",
    "ADR_LOG_DIR": "shell",
    "ADR_BUILD_VARIANT": "shell",
}


# ===== 默认值 (原散布点的字面常量, 就地收编) =====
DEFAULT_TTS_CACHE_MAX_ENTRIES = 32
DEFAULT_TTS_CACHE_MAX_BYTES = 256 * 1024 * 1024
DEFAULT_SEG_CACHE_MAX_ITEMS = 128
DEFAULT_SEG_CACHE_MAX_MB = 256
DEFAULT_FRAGMENT_INTERVAL = 0.3


# ===== 服务面 (server/app.py + server/__main__.py) =====
def api_keys() -> list[str]:
    """ADR_TTS_API_KEY — 逗号分隔; strip 后过滤空串 (auth 中间件本就
    只认非空 key, 行为等价)。未设置返回空列表 = 鉴权关闭。"""
    raw = os.environ.get("ADR_TTS_API_KEY", "")
    return [k.strip() for k in raw.split(",") if k.strip()]


def has_api_key() -> bool:
    """是否有可用 key — __main__ 启动警告判据。

    批次66: 与 api_keys() 同口径 (原只看整串 strip, " , " 判为有 key 但鉴权实际关闭)。"""
    return bool(api_keys())


def allow_query_api_key() -> bool:
    """ADR_ALLOW_QUERY_API_KEY — HTTP 是否接受 ``?api_key=<key>`` 查询参数鉴权。

    默认关闭, 仅 ``1`` / ``true`` (大小写不敏感) 开启。查询串会长期残留在
    浏览器历史、Referer、反代/容器 access log 与 shell 历史中, 属凭据泄漏面;
    控制台页面已改为首屏从 URL 读一次 key 后转存 sessionStorage 并抹掉地址栏,
    后续请求一律走 ``X-API-Key`` 头。开启本开关只为兼容仍用查询参数的外部
    调用方 (尤其是无法设置自定义头的场景)。

    WS 不受本开关约束: 浏览器无法为 WebSocket 握手设置自定义头, 故
    ``?token=`` / ``?api_key=`` / 子协议通道在 auth._extract_ws_key 保持原样。
    """
    return os.environ.get("ADR_ALLOW_QUERY_API_KEY", "").strip().lower() in (
        "1", "true")


def audio_roots() -> list:
    """ADR_TTS_AUDIO_ROOTS — 可选: 限制 ref_audio_path 只能落在这些目录内。

    逗号分隔的绝对目录列表; 未设置或 ``*`` = 不限制 (默认, 保持 N.E.K.O
    传本机绝对路径的零改造兼容)。容器/局域网部署可显式设成数据目录, 把
    "任意本地文件可读" 收窄到白名单。路径含逗号时不建议使用本开关。
    """
    raw = (os.environ.get("ADR_TTS_AUDIO_ROOTS") or "").strip()
    if not raw or raw == "*":
        return []
    out = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            try:
                out.append(Path(part).resolve())
            except OSError:      # 非法路径直接忽略 (宁松不误杀)
                continue
    return out


# Tauri 壳 webview 来源 (macOS/Linux: tauri://localhost; Windows WebView2:
# http(s)://tauri.localhost) — launcher.html 跨源 fetch 档案列表要用
TAURI_ORIGINS = (
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
)


def _csv_env(name: str) -> list[str]:
    raw = os.environ.get(name, "")
    return [v.strip() for v in raw.split(",") if v.strip()]


def cors_origins() -> list[str]:
    """ADR_CORS_ORIGINS — 逗号分隔的额外允许来源 (S2)。

    默认只允许 Tauri 壳 + 本机 localhost 页面 + 控制台同源;
    设为 ``*`` 恢复旧的 CORS 全开 (并关闭来源守卫)。"""
    return _csv_env("ADR_CORS_ORIGINS")


def allowed_hosts() -> list[str]:
    """ADR_ALLOWED_HOSTS — 逗号分隔的额外允许 Host 主机名 (S2, 防 DNS 重绑定)。

    IP 字面量与 localhost 恒允许; 用局域网主机名 (如 mypc.local) 访问时
    需加到这里; ``*`` 关闭 Host 检查。"""
    return _csv_env("ADR_ALLOWED_HOSTS")


def default_profile() -> str | None:
    """ADR_TTS_DEFAULT_PROFILE — 空串/未设置归一为 None。"""
    return os.environ.get("ADR_TTS_DEFAULT_PROFILE") or None


def max_body_bytes() -> int:
    """ADR_MAX_BODY_MB — 非 multipart 请求体上限 (批次88 / SEC-06, 默认 16MB)。

    JSON / 表单 / 纯文本在 ASGI receive 层累计计数, 超限即 413;
    multipart 上传 (档案包) 走自己的 ``ADR_PROFILE_IMPORT_MAX_MB`` 上限,
    不受本值约束。非数字 / 小于 1 回落默认。
    """
    return _pos_int("ADR_MAX_BODY_MB", 16) * 1024 * 1024


# ===== TTS 结果缓存 (server/tts_cache.py) =====
def tts_cache_enabled() -> bool:
    """ADR_TTS_CACHE=0 关闭, 其余 (含未设置) 开。"""
    return os.environ.get("ADR_TTS_CACHE", "1") != "0"


def tts_cache_dir() -> Path:
    """ADR_TTS_CACHE_DIR 覆盖落盘目录, 默认 <repo>/data/tts_cache。"""
    env = os.environ.get("ADR_TTS_CACHE_DIR")
    return Path(env) if env else REPO_ROOT / "data" / "tts_cache"


def tts_cache_max_entries() -> int:
    try:
        return max(1, int(os.environ.get(
            "ADR_TTS_CACHE_MAX", DEFAULT_TTS_CACHE_MAX_ENTRIES)))
    except ValueError:
        return DEFAULT_TTS_CACHE_MAX_ENTRIES


def tts_cache_max_bytes() -> int:
    """注意口径: MB=0 (含非法值) 回退默认上限, 与条数上限语义不同。"""
    try:
        return max(0, int(os.environ.get("ADR_TTS_CACHE_MB", 0)) * 1024 * 1024) \
            or DEFAULT_TTS_CACHE_MAX_BYTES
    except ValueError:
        return DEFAULT_TTS_CACHE_MAX_BYTES


def tts_cache_entry_max_bytes() -> int:
    """ADR_TTS_CACHE_ENTRY_MB — 单条缓存体积上限 (默认 64MB; 0 = 不限制)。

    总上限 (ADR_TTS_CACHE_MB) 只约束 LRU 总量: 单条可达 256MB, 首次磁盘
    命中时 get() 会整块读入内存, 与响应体叠加形成内存峰值。这里给单条独立
    上限, 超限结果不缓存 (音频仍正常返回)。
    """
    try:
        mb = int(os.environ.get("ADR_TTS_CACHE_ENTRY_MB", 64))
    except ValueError:
        mb = 64
    return max(0, mb) * 1024 * 1024


def tts_cache_ttl_days() -> int:
    """S11: 盘上合成缓存保留天数 (0 = 不过期), 默认 7 天。

    缓存音频含用户文本的语音, 长期留盘属可识别内容; 启动扫描时按 mtime 清旧。
    """
    try:
        return max(0, int(os.environ.get("ADR_TTS_CACHE_TTL_DAYS", 7)))
    except ValueError:
        return 7


# ===== 流式句级缓存 (models/gsv_runtime.py) =====
def seg_cache_enabled() -> bool:
    """ADR_SEG_CACHE=0 关闭, 其余 (含未设置) 开。"""
    return os.environ.get("ADR_SEG_CACHE", "1") != "0"


def seg_cache_max_items() -> int:
    """0 = 禁用条数上限 (仅字节上限逐出)。"""
    try:
        return max(0, int(os.environ.get(
            "ADR_SEG_CACHE_MAX", DEFAULT_SEG_CACHE_MAX_ITEMS)))
    except ValueError:
        return DEFAULT_SEG_CACHE_MAX_ITEMS


def seg_cache_max_bytes() -> int:
    """MB=0 = 禁用字节上限 (与 tts_cache 的 0→默认 语义不同, 勿"统一")。"""
    try:
        return max(0, int(os.environ.get(
            "ADR_SEG_CACHE_MB", DEFAULT_SEG_CACHE_MAX_MB))) * 1024 * 1024
    except ValueError:
        return DEFAULT_SEG_CACHE_MAX_MB * 1024 * 1024


# ===== 引擎运行时开关 (models/gsv_engine.py) =====
def fragment_interval_default() -> float:
    """ADR_TTS_FRAGMENT_INTERVAL — None 显式传参时的句末静音默认秒数。

    批次41b: 非法值 (非数值/负数/NaN/Inf) 不再让 float() 直接崩或直接采用,
    改为打 warning 并回退默认值 (服务不因一个环境变量写错而起不来)。
    """
    raw = os.environ.get("ADR_TTS_FRAGMENT_INTERVAL", "").strip()
    if not raw:
        return DEFAULT_FRAGMENT_INTERVAL
    try:
        val = float(raw)
    except ValueError:
        _log.warning(
            f"ADR_TTS_FRAGMENT_INTERVAL={raw!r} 不是合法数值, "
            f"回退默认 {DEFAULT_FRAGMENT_INTERVAL}"
        )
        return DEFAULT_FRAGMENT_INTERVAL
    if not math.isfinite(val) or val < 0:
        _log.warning(
            f"ADR_TTS_FRAGMENT_INTERVAL={raw!r} 非法 (需为非负有限数), "
            f"回退默认 {DEFAULT_FRAGMENT_INTERVAL}"
        )
        return DEFAULT_FRAGMENT_INTERVAL
    return val


def keep_tqdm() -> bool:
    """ADR_TTS_KEEP_TQDM=1 保留 AR 解码 tqdm 渲染 (默认静音, 批次33)。"""
    return os.environ.get("ADR_TTS_KEEP_TQDM", "") == "1"


def keep_empty_cache() -> bool:
    """ADR_TTS_KEEP_EMPTY_CACHE=1 回退每句 empty_cache (默认节流, 批次33)。"""
    return os.environ.get("ADR_TTS_KEEP_EMPTY_CACHE", "") == "1"


# ===== 低配加速 (批次49, m10 C 节) =====
def tts_device() -> str:
    """ADR_TTS_DEVICE — 引擎设备走向: auto (默认) / cuda / cpu。

    仅在 EngineConfig.device=="auto" 时生效 (config 显式传参优先);
    非法值回退 auto。低配/核显机器强制 CPU 排障用, 壳设置中心注入。
    """
    raw = (os.environ.get("ADR_TTS_DEVICE") or "").strip().lower()
    return raw if raw in ("auto", "cuda", "cpu") else "auto"


def _pos_int(name: str, default: int) -> int:
    try:
        v = int(os.environ.get(name, default))
        return v if v > 0 else default
    except ValueError:
        return default


def stream_head_chars() -> int:
    """ADR_TTS_STREAM_HEAD — 流式首段最大字数 (默认 14, 批次9)。

    Policy conservative-v1 慢机可自动收短; 只改切分位置, 不改模型分布。"""
    return _pos_int("ADR_TTS_STREAM_HEAD", 14)


def split_max_chars() -> int:
    """ADR_TTS_SPLIT_MAX — 无句读长段细分字数 (默认 40, 批次20)。"""
    return _pos_int("ADR_TTS_SPLIT_MAX", 40)


def runtime_autotune() -> bool:
    """ADR_RUNTIME_AUTOTUNE — Runtime 闭环是否自动微调 (默认开; 0/false/no/off 只监控)。
    微调范围仅限流式分块 (不影响音质), 显式 env 永远优先。"""
    return os.environ.get("ADR_RUNTIME_AUTOTUNE", "1").strip().lower() not in (
        "0", "false", "no", "off")


def gpu_mem_fraction() -> float | None:
    """ADR_GPU_MEM_FRACTION — 单进程显存上限占比 (批次102 首启向导 ⑤⑥)。

    取值 0.1~1.0 (占总显存比例)。未设置 / 非法 / 越界一律 None = 不限制。
    仅在 CUDA 设备下生效, 由 gsv_engine 在 torch.cuda 初始化后应用
    (torch.cuda.set_per_process_memory_fraction) —— 达到上限即抛 OOM, 而不是
    把整机拖进交换/显存挤爆。与系统级显卡占用率上限 (Windows 任务管理器) 不是
    同一件事, 这里只约束本进程。
    """
    raw = (os.environ.get("ADR_GPU_MEM_FRACTION") or "").strip()
    if not raw:
        return None
    try:
        v = float(raw)
    except ValueError:
        return None
    return v if 0.1 <= v <= 1.0 else None


def torch_threads() -> int:
    """ADR_TORCH_THREADS — torch.set_num_threads 线程数; 0/未设置/非法 = 默认
    (PyTorch 自按物理核)。低配核少机器 (如 4 核) 跑满会抢系统资源, 手动
    压线程可减争抢; >0 时引擎 _lazy_init 早期设置一次。"""
    try:
        return max(0, int(os.environ.get("ADR_TORCH_THREADS", 0)))
    except ValueError:
        return 0


# ===== 声音安全 (批次62, m10 方案 C) =====
def agree_terms() -> bool:
    """ADR_AGREE_TERMS — 无 UI 形态条款 env 同意入口 (1/true/yes/on)。"""
    return os.environ.get("ADR_AGREE_TERMS", "").strip().lower() in ("1", "true", "yes", "on")


def safety_audit_enabled() -> bool:
    """ADR_SAFETY_AUDIT=0 关闭审计日志, 其余 (含未设置) 开。"""
    return os.environ.get("ADR_SAFETY_AUDIT", "1") != "0"


def wav_metadata_enabled() -> bool:
    """ADR_WAV_METADATA=0 关闭分发侧 WAV AI 生成标识注入, 其余 (含未设置) 开。"""
    return os.environ.get("ADR_WAV_METADATA", "1") != "0"


def scheduler_max_concurrency() -> int:
    """调度层并发预算 (ADR_SCHED_MAX_CONCURRENCY, 批次63 第三子批 m10 ④)。

    v1.3.0 交付 N=1 硬预算 (默认); >=2 为 N=2 固定份额 (v1.3.x 批次64 第一子批)。
    真并行需 t2s 连续批处理内核 (bs>1 动态批, per-seq RNG + 音质门, 第二子批);
    当前引擎 _lock 仍串行化, N=2 只放宽调度准入验证并发报告, 不减 RTF。
    非数字 / 小于 1 一律回落 1。
    """
    try:
        return max(1, int(os.environ.get("ADR_SCHED_MAX_CONCURRENCY", "1")))
    except ValueError:
        return 1


def t2s_batch_rng() -> bool:
    """t2s per-seq RNG 批采样桥开关 (ADR_T2S_BATCH_RNG=1, 批次65 第二子批)。

    开启后多段合批解码走逐行采样 (每行独立 torch.Generator, 行间 RNG 零
    串扰) — 行种子可复现, 为跨请求合批 (第三子批) 备内核; 关闭 = stock
    全局 RNG 行为字节级一致。TTS.py 挂钩直接读 env, 此入口供设置中心/
    观测层同源。
    """
    return os.environ.get("ADR_T2S_BATCH_RNG", "").strip() == "1"


def tts_batch_size() -> int:
    """t2s/vits 段合批大小 (ADR_TTS_BATCH_SIZE, 批次65 第二子批; 默认 1 =
    上游行为)。>1 时 run() 的 to_batch 把多段合成 bs>1 批 (t2s infer_panel
    batch_infer + vits batched decode); 配合 t2s_batch_rng 桥保证行种子可
    复现。非数字 / 小于 1 一律回落 1。
    """
    try:
        return max(1, int(os.environ.get("ADR_TTS_BATCH_SIZE", "1")))
    except ValueError:
        return 1


# ===== 跨请求合批 (批次67, m10 N=2 第三子批) =====
def t2s_coalesce_enabled() -> bool:
    """跨请求合批总开关 (ADR_T2S_COALESCE, 批次67; 默认 "1" 开)。

    仅是总闸: 实际生效还需 t2s_batch_rng() (行种子可复现内核) 与
    scheduler_max_concurrency() >= 2 (调度层允许多请求), 默认配置下
    两者皆不满足 → 默认行为不变。
    """
    return os.environ.get("ADR_T2S_COALESCE", "1") != "0"


def t2s_coalesce_batch() -> int:
    """跨请求合批单轮最多一次处理的请求数 (ADR_T2S_COALESCE_BATCH, 批次67;
    默认 4)。非数字 / 小于 1 回落 4; 不设上限钳制 — 默认 4 不只服务 8G 卡,
    显存充裕的机器可自行调大, 合批行数随请求数自然增长。

    注意与 tts_batch_size() (段级 to_batch 批大小) 语义不同: 本值限制
    worker 每轮抽干的请求数, 后者限制合并池 to_batch 的批行数。
    """
    try:
        v = int(os.environ.get("ADR_T2S_COALESCE_BATCH", 4))
        return v if v > 0 else 4
    except ValueError:
        return 4
