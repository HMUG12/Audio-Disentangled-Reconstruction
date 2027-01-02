"""GSV api_v2 兼容层 (批次11): N.E.K.O / GPT-SoVITS 生态零改造接入 ADR。

协议面对齐 api_neko (GPT-SoVITS API v3) 的 /api/v2 实现:
- /tts GET+POST、/set_gpt_weights、/set_sovits_weights
- streaming_mode 分支语义逐字复制 (含 Python 中 bool True == 1 落分支 1 的行为)
- 流式 WAV 字节格式: 首块 44B WAV 头 + 后续裸 s16le PCM
- 错误格式: {"message": ..., "code": ...} (外壳由 json_error 统一构造)
  (批次35: code 为稳定错误码, 增量字段; 既有 message 逐字保留)

ADR 扩展 (GSV 协议外, 向后兼容):
- profile / voice: 引用 ADR 音色档案 (data/voices/<name>), 自动解析
  参考音频 / prompt_text / 微调权重
- t2s_weights / vits_weights: 请求级热换, 优先于档案
- 引擎不支持的采样参数 (batch_size/sample_steps/...) 接受但忽略,
  差异清单见 docs/tts-api-spec.md
"""
from __future__ import annotations

import asyncio
import logging
import ntpath
import posixpath
import re
from io import BytesIO
from pathlib import Path

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from adr.core import settings
from adr.core.exceptions import (
    EngineLoadingError,
    ProfileInvalidError,
    ProfileNotFoundError,
    SynthesisParamsError,
    error_code,
)
from adr.models.gsv_engine import (
    NLTK_MISSING_MESSAGE,
    handle_cuda_oom,
    is_cuda_oom,
    is_nltk_missing,
    resolve_weights_path,
)
from adr.server import tts_cache
from adr.server.audio_codec import pack_audio, to_int16
from adr.server.exceptions import (
    BUSY,
    CUDA_OOM,
    ENGINE_LOADING,
    INVALID_PARAMS,
    NLTK_MISSING,
    PAYLOAD_TOO_LARGE,
    error_status_code,
    json_error,
)
from adr.server.origin_guard import require_browser_safe
from adr.server.param_norm import env_num, normalize_params
from adr.services import SynthesisService

logger = logging.getLogger(__name__)


def _wire_exc(exc: BaseException) -> str:
    """S3/S10: 回给客户端的异常原文抹掉本机绝对路径 (保留文件名与原因)。"""
    txt = str(exc)
    # 按路径风格选对应 basename: 在 POSIX 上 Path("C:\\...").name 不切分反斜杠,
    # 在 Windows 上同样的事会落在另一种风格上 (CI 跨平台回归暴露)。
    txt = re.sub(r"[A-Za-z]:\\[^\s\"']+", lambda m: ntpath.basename(m.group(0)), txt)
    txt = re.sub(r"(?<![\w.])/(?:[\w.\-]+/)+[\w.\-]+",
                 lambda m: posixpath.basename(m.group(0)), txt)
    return txt[:600]

router = APIRouter(prefix="/api/v2", tags=["tts"])


class TTS_Request(BaseModel):
    """与 GSV api_v2 同名同义; 末 4 个字段为 ADR 扩展。"""
    text: str = None
    text_lang: str = None
    ref_audio_path: str = None
    aux_ref_audio_paths: list = None
    prompt_lang: str = None
    prompt_text: str = ""
    top_k: int = 15
    top_p: float = 1
    temperature: float = 1
    text_split_method: str = "cut5"
    batch_size: int = 1
    batch_threshold: float = 0.75
    split_bucket: bool = True
    speed_factor: float = 1.0
    fragment_interval: float | None = None  # 批次33: None → 引擎侧 env (默认 0.3 = GSV 原行为)
    seed: int = -1
    media_type: str = "wav"
    streaming_mode: bool | int = False
    parallel_infer: bool = True
    repetition_penalty: float = 1.35
    sample_steps: int = 32
    super_sampling: bool = False
    overlap_length: int = 2
    min_chunk_length: int = 16
    # ── ADR 扩展 ── (显式 null 视同未传, 部分客户端会序列化全字段)
    profile: str | None = None        # 音色档案名 (data/voices/<name>)
    voice: str | None = None          # profile 别名
    t2s_weights: str | None = None    # 请求级热换 (GPT/语义, 优先于档案)
    vits_weights: str | None = None   # 请求级热换 (SoVITS/声学, 优先于档案)
    emotion: str | None = None        # 规范步骤 b: 情绪意图 (tag 或描述, 档案 emotion_refs 路由)


def _get_engine(request: Request):
    """惰性取引擎: 测试注入 FakeEngine; 生产首次请求时建 GSV 单例。"""
    if getattr(request.app.state, "engine", None) is None:
        from adr.models.gsv_engine import get_gsv_engine
        request.app.state.engine = get_gsv_engine()
    return request.app.state.engine


def _resolve_profile(request: Request, req: dict):
    """profile 扩展参数 → 档案解析 (mutates req)。返回错误 Response 或 None。"""
    profile = req.get("profile") or req.get("voice")
    if not profile:
        profile = getattr(request.app.state, "default_profile", None)
    if profile:
        # 批次34: 名称安全 (../ 穿越一律 400) 与档案回填语义收口至 SynthesisService
        try:
            meta = SynthesisService.load_profile(profile)
        except (ProfileInvalidError, ProfileNotFoundError) as e:
            # 批次35: code 增量字段 (既有 message 逐字保留, wire 兼容)
            return json_error(400, str(e), error_code(e))
        # 请求级热换优先: 只有"本次没显式传、用了档案绑定"的权重才做缺失拦截,
        # 否则用户已指定别的权重, 档案缺文件不应阻断。
        _explicit = {k: req.get(k) for k in ("t2s_weights", "vits_weights")}
        req.update(SynthesisService.profile_fill(
            meta,
            ref_audio_path=req.get("ref_audio_path"),
            prompt_text=req.get("prompt_text"),
            t2s_weights=req.get("t2s_weights"),
            vits_weights=req.get("vits_weights"),
            emotion=req.get("emotion"),
        ))
        # 批次: 档案引用的权重文件在换机/清理后缺失时, 在入口给出可读 400 —
        # 此前要到引擎深处才抛 "weights file not found", 响应是英文原文 + 全堆栈。
        for _wk in ("t2s_weights", "vits_weights"):
            if _explicit.get(_wk) or not req.get(_wk):
                continue
            if meta.get(f"{_wk}_missing"):
                _wname = Path(str(req[_wk])).name
                return json_error(
                    400,
                    f"音色档案「{profile}」的模型文件不存在: {_wname} — "
                    f"请重新训练该音色, 或恢复/重新导入对应的权重文件",
                    error_code(ProfileInvalidError("missing weights")))
        # 批次53: 语言未显式传入 (None) 时按档案语种兜底 — 参考音频是档案语种,
        # 合成文本默认同语种最稳; 显式传入 (含 easy 面板 auto/en/...) 不覆盖。
        if req.get("text_lang") is None:
            req["text_lang"] = meta.get("language") or "zh"
        if req.get("prompt_lang") is None:
            req["prompt_lang"] = meta.get("language") or "zh"
    return None


def max_text_chars() -> int:
    """ADR_TTS_MAX_TEXT_CHARS — 单次合成文本字数上限 (批次66, 默认 20000; v3 WS 共用)。"""
    return env_num("ADR_TTS_MAX_TEXT_CHARS", 20000)


def max_queue() -> int:
    """ADR_TTS_MAX_QUEUE — 引擎排队数上限, 超出回 503 busy (批次66, 默认 32; v3 WS 共用)。"""
    return env_num("ADR_TTS_MAX_QUEUE", 32)


def engine_busy(engine) -> bool:
    """批次66: 软准入 — 引擎排队数达上限即拒绝 (测试假引擎无 queue_depth 视为不忙)。"""
    qd = getattr(engine, "queue_depth", None)
    return callable(qd) and qd() >= max_queue()


def _check_ref_audio(path: str):
    """批次66: ref_audio_path 若存在须为普通文件且不超大小上限 (挡设备文件/巨型文件)。

    批次78 (#11): 这里**故意**不收白名单 —— v2 兼容面按 docs/tts-api-spec.md §7.3
    明确接受调用方本机绝对路径 (N.E.K.O 配置项), 收紧会破坏零改造红线; 控制台
    训练/建档两个入口已在 console.py 侧统一收口到 UPLOAD_DIR。
    路径不存在时放行, 维持既有行为 (由引擎报错); 返回错误文案或 None。
    """
    try:
        p = Path(path)
        if not p.exists():
            return None
        if not p.is_file():
            return f"ref_audio_path is not a regular file: {path}"
        # 批次127: 可选目录白名单 (ADR_TTS_AUDIO_ROOTS)。默认不设 = 保持
        # 批次78 的零改造兼容 (N.E.K.O 传本机绝对路径); 容器/局域网部署
        # 显式设置后, 越界路径直接 400, 不再能借 ref_audio_path 读任意文件。
        roots = settings.audio_roots()
        if roots:
            try:
                real = p.resolve()
            except OSError as e:
                return f"invalid ref_audio_path: {e}"
            if not any(real == r or r in real.parents for r in roots):
                return (f"ref_audio_path outside allowed roots "
                        f"(ADR_TTS_AUDIO_ROOTS): {path}")
        cap_mb = env_num("ADR_TTS_REF_MAX_MB", 100)
        if p.stat().st_size > cap_mb * 1024 * 1024:
            return f"ref_audio_path exceeds {cap_mb}MB limit: {path}"
    except (OSError, ValueError) as e:
        return f"invalid ref_audio_path: {e}"
    return None


def _check_params(req: dict):
    """必填项 + media_type 白名单 (批次34 收口至 SynthesisService)。

    批次66: 追加文本长度上限 (413) 与数值参数区间校验 (400)。
    批次70 (D5): 数值/语言归一收敛到 param_norm.normalize_params — 与 v3
    overrides 同一条路径, 不再各写一套。
    返回错误 Response 或 None。
    """
    try:
        req["media_type"] = SynthesisService.validate_params(
            req.get("text"), req.get("ref_audio_path"), req.get("media_type"))
    except SynthesisParamsError as e:
        return json_error(400, str(e), error_code(e))
    cap = max_text_chars()
    if len(req["text"]) > cap:
        return json_error(
            413,
            f"text too long: {len(req['text'])} chars, "
            f"limit {cap} (ADR_TTS_MAX_TEXT_CHARS)",
            PAYLOAD_TOO_LARGE)
    norm, msg = normalize_params({
        k: req.get(k) for k in (
            "top_k", "top_p", "temperature", "speed_factor",
            "fragment_interval", "text_lang", "prompt_lang")})
    if msg:
        return json_error(400, msg, INVALID_PARAMS)
    req.update(norm)   # 归一结果回写 (语言小写 / 数值类型), 后续分支直接用
    return None


def _busy_response() -> JSONResponse:
    return json_error(503, "busy: synthesis queue full", BUSY)


def _encode_and_cache(cache_key: str, audio, sr: int, media_type: str) -> bytes:
    """批次69 (Q7): 编码 (ffmpeg 子进程) + 缓存落盘均在线程池执行,
    不再阻塞事件循环 (含 /health 与流式首包)。"""
    buf = pack_audio(BytesIO(), to_int16(audio), sr, media_type)
    data = buf.getvalue()
    tts_cache.put(cache_key, data, ext=media_type)
    return data


# 同键在途合成合并表 (事件循环内使用, 无需加锁)。
# 键 = tts_cache.make_key(req): 文本/参考/权重/采样/seed 全同 → 同一产物。
_INFLIGHT: dict[str, asyncio.Future] = {}


async def _single_flight(cache_key: str, compute):
    """单飞: 相同请求同时到达时只让第一个真正合成, 其余等待复用同一结果。

    缓存只解决"先后到达"; 并发同时到达时, 5 个同参请求会各自排进引擎,
    第 1 个占槽合成, 其余在 55s 准入超时后全部 EngineStalledError。
    这里等待者直接复用 owner 的结果/异常, 不额外占引擎槽。
    """
    fut = _INFLIGHT.get(cache_key)
    if fut is not None:
        # shield: 等待者自身被取消时不连带取消 owner 的 future (否则其余等待者全挂)
        kind, payload = await asyncio.shield(fut)
        if kind == "ok":
            return payload
        raise payload
    fut = asyncio.get_running_loop().create_future()
    _INFLIGHT[cache_key] = fut
    try:
        result = await compute()
    except BaseException as e:   # 含 CancelledError: 先唤醒等待者再继续抛
        if not fut.done():
            # 用 result 而非 set_exception: 无人等待时不会触发
            # "Future exception was never retrieved" 告警
            fut.set_result(("err", e))
        raise
    else:
        if not fut.done():
            fut.set_result(("ok", result))
        return result
    finally:
        _INFLIGHT.pop(cache_key, None)


def _stream_generator(engine, req: dict, media_type: str):
    """同步生成器: StreamingResponse 在线程池内迭代 (不堵事件循环)。

    字节契约 (GSV api_v2, 批次34 收口至 SynthesisService.stream_bytes):
    media_type=wav 时首块发 44B WAV 头, 之后全部为裸 s16le PCM 块;
    ogg/aac 逐块独立编码。
    """
    try:
        yield from SynthesisService.stream_bytes(
            engine, req["text"], req["ref_audio_path"], media_type=media_type,
            prompt_text=req.get("prompt_text") or "",
            text_lang=req.get("text_lang") or "zh",
            prompt_lang=req.get("prompt_lang") or "zh",
            t2s_weights=req.get("t2s_weights"),
            vits_weights=req.get("vits_weights"),
            split_method=req.get("text_split_method"),
            head_seed=req.get("seed", -1),
            top_k=req.get("top_k", 15),
            top_p=req.get("top_p", 1.0),
            temperature=req.get("temperature", 1.0),
            speed_factor=req.get("speed_factor", 1.0),
            fragment_interval=req.get("fragment_interval"),
        )
    except Exception as e:
        # 流已开始, 无法改写状态码 — 记录后终止 (与 GSV api_v2 行为一致)
        if is_cuda_oom(e):
            handle_cuda_oom(e)  # 释放碎片显存 + 友好警告日志 (批次57)
            # 批次66: OOM 截断同样记一条可定位的服务端日志 (wire 行为不变)
            logger.warning("streaming tts truncated by CUDA OOM")
        elif is_nltk_missing(e):
            # 批次74: 英文依赖缺失 — 流已开始只能断流, 记可定位日志
            logger.warning("streaming tts truncated: nltk data missing (%s)", e)
        else:
            logger.exception("streaming tts failed: %s", e)


def _loading_response() -> Response | None:
    """F7: 预热未完成 → 503 engine_loading + Retry-After, 不回 500/误判卡死。"""
    from adr.models import gsv_engine as _gsv
    if not (_gsv.is_loading() and not _gsv.is_ready()):
        return None
    return json_error(
        503,
        "合成引擎正在预热, 请稍后重试",
        ENGINE_LOADING,
        extra={"stage": _gsv.stage(), "stage_text": _gsv.stage_text()},
        headers={"Retry-After": "5"},
    )


async def tts_handle(req: dict, request: Request) -> Response:
    """TTS 核心处理 (GET/POST 共用; native 层也复用)。

    分支语义逐字对齐 api_neko tts.py:
      0 → 非流式 | 1 → 分段流 (return_fragment) | 2 → 真流式 | 3 → 真流式+定长块
      其余 → 400。注: bool True == 1, 自然落分支 1。
    """
    _loading = _loading_response()
    if _loading is not None:
        return _loading
    # 批次86 (SEC-01): 先记下"请求级"权重值 — _resolve_profile 会把档案里的
    # 权重回填进 req, 那不是本次请求的输入; 对档案权重做无鉴权预检既无意义
    # (由引擎 _ensure_weights 换权分支收口), 又会把库里的相对路径当用户输入拒。
    _req_weights = {k: req.get(k) for k in ("t2s_weights", "vits_weights")}
    err = _resolve_profile(request, req)
    if err is not None:
        return err
    err = _check_params(req)
    if err is not None:
        return err
    # 批次86 (SEC-01): 权重预检移到参数校验之后 — 旧顺序让未鉴权的 GET /tts 在
    # text 等参数非法时也会按 query 里的任意路径做整文件校验/读盘 (单请求 OOM,
    # UNC 还会主动发起 SMB 连接)。预检本身也加了 UNC 拒绝 + stat 大小上限,
    # 见 validate_weights_file。
    for _wk, _wp in _req_weights.items():
        if _wp:
            try:
                await asyncio.to_thread(_validate_weights_file, _wp)
            except Exception as e:
                return json_error(400, f"invalid {_wk}: {_wire_exc(e)}", INVALID_PARAMS)
            # 批次99 (R4-API-01): 回填解析后的绝对路径 — 引擎侧热换/合成复用
            # 同一基准 (GSV_DIR), 否则相对写法在预检通过后加载失败。
            req[_wk] = resolve_weights_path(_wp)
    msg = await asyncio.to_thread(_check_ref_audio, req["ref_audio_path"])
    if msg:
        return json_error(400, msg, INVALID_PARAMS)

    streaming_mode = req.get("streaming_mode", False)
    media_type = req["media_type"]

    if streaming_mode == 0:
        streaming, return_fragment = False, False
    elif streaming_mode == 1:
        streaming, return_fragment = False, True
    elif streaming_mode == 2:
        streaming, return_fragment = True, False
    elif streaming_mode == 3:
        # 批次88 (API-01): 官方语义是"真流式 + 定长块", ADR 不做定长切块 —
        # 明确定义为 mode 2 的别名 (同按句切块), 文档同步声明。
        streaming, return_fragment = True, False
    else:
        return json_error(
            400,
            "the value of streaming_mode must be 0, 1, 2, 3(int) "
            "or true/false(bool)",
            INVALID_PARAMS)
    streaming = streaming or return_fragment
    engine = _get_engine(request)

    try:
        if streaming:
            # 批次66: 排队达上限即 503, 不再无界占用线程池
            if engine_busy(engine):
                return _busy_response()
            return StreamingResponse(
                _stream_generator(engine, req, media_type),
                media_type=SynthesisService.content_type(media_type))
        cache_key = tts_cache.make_key(req)
        # 批次79 (#5): 首次命中的磁盘条目要读盘 (最大 256MB), 走线程池避免堵事件循环
        cached = await asyncio.to_thread(tts_cache.get, cache_key)
        if cached is not None:
            return Response(cached,
                            media_type=SynthesisService.content_type(media_type))
        if engine_busy(engine):   # 批次66: 缓存命中不占引擎, 故放在命中之后
            return _busy_response()

        async def _compute() -> bytes:
            audio, sr = await asyncio.to_thread(
                SynthesisService.synthesize_once,
                engine, req["text"], req["ref_audio_path"],
                prompt_text=req.get("prompt_text") or "",
                text_lang=req.get("text_lang") or "zh",
                prompt_lang=req.get("prompt_lang") or "zh",
                speed_factor=req.get("speed_factor", 1.0),
                seed=req.get("seed", -1),
                t2s_weights=req.get("t2s_weights"),
                vits_weights=req.get("vits_weights"),
                split_method=req.get("text_split_method"),
                top_k=req.get("top_k", 15),
                top_p=req.get("top_p", 1.0),
                temperature=req.get("temperature", 1.0),
                fragment_interval=req.get("fragment_interval"),
            )
            return await asyncio.to_thread(
                _encode_and_cache, cache_key, audio, sr, media_type)

        # 并发同参请求合并: 只合成一次, 其余等待复用 (避免引擎槽排队 55s 准入超时)
        data = await _single_flight(cache_key, _compute)
        return Response(data,
                        media_type=SynthesisService.content_type(media_type))
    except Exception as e:
        if is_cuda_oom(e):
            # 批次57: OOM 独立分流 — 释放碎片显存 + 503 友好提示 (此前是裸 400 堆栈原文)
            return json_error(503, handle_cuda_oom(e), CUDA_OOM)
        if is_nltk_missing(e):
            # 批次74: 英文依赖缺失 (无外网机器 nltk 补下载失败) — 503 可定位
            logger.warning("tts rejected: nltk data missing (%s)", e)
            return json_error(503, NLTK_MISSING_MESSAGE, NLTK_MISSING)
        if isinstance(e, EngineLoadingError):
            # 2026-12-06: 引擎预热 / 训练占用显存时, 不再笼统回 "tts failed"。
            # 引擎已给出可读原因 (如"声音克隆训练进行中…"), 原样透传给界面,
            # 客户端按 503 + Retry-After 重试即可。
            logger.warning("tts rejected: %s", e)
            return json_error(503, str(e), ENGINE_LOADING,
                              extra={"Exception": _wire_exc(e)})
        # 批次84 (#12): 不再一律 400 — 依赖缺失/设备/模型类 → 503, 其余内部故障
        # → 500; 引擎深处抛的 ValueError/TypeError (请求数据问题) 仍是 400。
        # 服务端留堆栈, wire 字段 (message / Exception / code) 逐字不变。
        logger.exception("tts failed")
        return json_error(error_status_code(e), "tts failed", error_code(e),
                          extra={"Exception": _wire_exc(e)})


# ─── TTS 端点 ───

@router.get("/tts", summary="TTS 推理 (GET)")
async def tts_get_endpoint(
    request: Request,
    text: str = None,
    text_lang: str = None,
    ref_audio_path: str = None,
    aux_ref_audio_paths: list = None,
    prompt_lang: str = None,
    prompt_text: str = "",
    top_k: int = 15,
    top_p: float = 1,
    temperature: float = 1,
    text_split_method: str = "cut5",
    batch_size: int = 1,
    batch_threshold: float = 0.75,
    split_bucket: bool = True,
    speed_factor: float = 1.0,
    fragment_interval: float | None = None,
    seed: int = -1,
    media_type: str = "wav",
    parallel_infer: bool = True,
    repetition_penalty: float = 1.35,
    sample_steps: int = 32,
    super_sampling: bool = False,
    streaming_mode: bool | int = False,
    overlap_length: int = 2,
    min_chunk_length: int = 16,
    profile: str = None,
    voice: str = None,
    t2s_weights: str = None,
    vits_weights: str = None,
    _guard: None = Depends(require_browser_safe),
):
    req = {
        "text": text,
        "text_lang": text_lang.lower() if text_lang else text_lang,
        "ref_audio_path": ref_audio_path,
        "aux_ref_audio_paths": aux_ref_audio_paths,
        "prompt_text": prompt_text,
        "prompt_lang": prompt_lang.lower() if prompt_lang else prompt_lang,
        "top_k": top_k,
        "top_p": top_p,
        "temperature": temperature,
        "text_split_method": text_split_method,
        "batch_size": int(batch_size),
        "batch_threshold": float(batch_threshold),
        "speed_factor": float(speed_factor),
        "split_bucket": split_bucket,
        "fragment_interval": fragment_interval,
        "seed": seed,
        "media_type": media_type,
        "streaming_mode": streaming_mode,
        "parallel_infer": parallel_infer,
        "repetition_penalty": float(repetition_penalty),
        "sample_steps": int(sample_steps),
        "super_sampling": super_sampling,
        "overlap_length": int(overlap_length),
        "min_chunk_length": int(min_chunk_length),
        "profile": profile,
        "voice": voice,
        "t2s_weights": t2s_weights,
        "vits_weights": vits_weights,
    }
    return await tts_handle(req, request)


@router.post("/tts", summary="TTS 推理 (POST)")
async def tts_post_endpoint(request: Request, body: TTS_Request):
    req = body.model_dump()
    if req.get("text_lang"):
        req["text_lang"] = req["text_lang"].lower()
    if req.get("prompt_lang"):
        req["prompt_lang"] = req["prompt_lang"].lower()
    return await tts_handle(req, request)


# ─── 模型切换端点 (全局语义: 热换引擎默认权重) ───

def _validate_weights_file(weights_path: str) -> None:
    """权重文件安全预检 (Track B 收口): 防恶意 pickle 反序列化 RCE。

    批次38: 实现收编为引擎单点 gsv_engine.validate_weights_file —
    _ensure_weights 换权分支同样预检, 覆盖 v3 档案等不经本层的入口;
    此处委托保持既有访问面 (tests/早期引用) 不变。
    """
    from adr.models.gsv_engine import validate_weights_file
    validate_weights_file(weights_path)


async def _switch_weights(request: Request, weights_path: str | None,
                          kind: str) -> JSONResponse:
    """换权单点 (批次77: GET/POST 两个别名共用) — kind = "gpt" | "sovits"。"""
    if weights_path in ["", None]:
        return json_error(400, f"{kind} weight path is required", INVALID_PARAMS)
    loading = False
    try:
        # Track B: 安全预检, 恶意 pickle 在进入引擎加载前即被拒 (400)
        await asyncio.to_thread(_validate_weights_file, weights_path)
        # 批次99 (R4-API-01): 换权也用同一基准解析后的绝对路径
        weights_path = resolve_weights_path(weights_path)
        loading = True
        engine = _get_engine(request)
        if kind == "gpt":
            await asyncio.to_thread(engine.warmup, None, weights_path)
        else:
            await asyncio.to_thread(engine.warmup, weights_path, None)
    except Exception as e:
        if is_cuda_oom(e):
            # 批次66: 热换权重 OOM 与 tts_handle 同口径 — 释放碎片显存 + 503
            return json_error(503, handle_cuda_oom(e), CUDA_OOM)
        logger.exception("change %s weight failed", kind)  # 批次66
        # 批次84 (#12): 预检失败属请求参数问题 (400); 加载阶段的依赖/设备/权重
        # 损坏等内部故障按 error_status_code 分流 (500/503), 不再一律 400。
        status = error_status_code(e) if loading else 400
        # 批次100 (P3-03): 异常原文走 _wire_exc 抹掉本机绝对路径 (与 tts_handle 同口径)
        return json_error(status, f"change {kind} weight failed",
                          error_code(e), extra={"Exception": _wire_exc(e)})
    if kind == "gpt":
        request.app.state.t2s_weights = weights_path
    else:
        request.app.state.vits_weights = weights_path
    # 批次77 (#6): 换权成功后清空 TTS 缓存 — 缓存 key 只含权重路径,
    # 同路径文件被覆盖 (音色包导入 / 训练产物替换) 时会继续返回旧人声
    await asyncio.to_thread(tts_cache.clear)
    return JSONResponse(status_code=200, content={"message": "success"})


@router.get("/set_gpt_weights", summary="切换 GPT (t2s) 权重 (GET, N.E.K.O 兼容)")
async def set_gpt_weights(request: Request, weights_path: str = None,
                          _guard: None = Depends(require_browser_safe)):
    return await _switch_weights(request, weights_path, "gpt")


@router.post("/set_gpt_weights", summary="切换 GPT (t2s) 权重 (POST)")
async def set_gpt_weights_post(request: Request, weights_path: str = None,
                               _guard: None = Depends(require_browser_safe)):
    return await _switch_weights(request, weights_path, "gpt")


@router.get("/set_sovits_weights", summary="切换 SoVITS (vits) 权重 (GET, N.E.K.O 兼容)")
async def set_sovits_weights(request: Request, weights_path: str = None,
                             _guard: None = Depends(require_browser_safe)):
    return await _switch_weights(request, weights_path, "sovits")


@router.post("/set_sovits_weights", summary="切换 SoVITS (vits) 权重 (POST)")
async def set_sovits_weights_post(request: Request, weights_path: str = None,
                                  _guard: None = Depends(require_browser_safe)):
    return await _switch_weights(request, weights_path, "sovits")
