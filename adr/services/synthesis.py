"""单一合成服务层 (批次34): 档案解析 / 参数校验 / 引擎调用 / 线格式 收口。

v2_compat / v3_compat / webui 三面此前各自内联同构逻辑, 本模块收为单实现:

- 档案解析+回填: v2 _resolve_profile / v3 _resolve_voice / webui 两处内联 load_voice
- 参数校验: v2 _check_params
- split_method 兜底: 流式 cut3 (v2/v3/webui) + 非流式 cut1 (v2/webui) 共 5 处
- 流式线格式: v2 _stream_generator (wav 首块 44B 头) / v3 _produce (逐帧完整 WAV)

错误消息逐字保留 (wire 兼容): "invalid profile name: X" / "unknown profile: X" /
"text is required" / "ref_audio_path is required (...)" / "unsupported media_type: ..."。

延迟导入说明: adr.server.__init__ → app → v2_compat 构成重链, 本模块若在模块级
import adr.server.pathsafe / adr.server.audio_codec, 则测试侧
`from adr.services.synthesis import ...` 会沿 adr.server.__init__ 触发
v2_compat 循环导入; 故这两个 adr.server 子模块在函数体内延迟导入
(它们自身无反向依赖, 延迟仅为绕开包 __init__ 链)。
"""
from collections.abc import Iterator
from io import BytesIO

from adr.core.exceptions import (
    ProfileInvalidError,
    ProfileNotFoundError,
    SynthesisParamsError,
)
from adr.models import voice_library

# wire 白名单 (批次34 从 v2_compat 收口; 顺序即错误消息中的枚举顺序)
MEDIA_TYPES = ("wav", "mp3", "raw", "ogg", "aac")
# 响应头映射 (M3-a): 协议层不再自行拼 "audio/" 前缀, 由服务层给 Content-Type
MEDIA_CONTENT_TYPES = {mt: f"audio/{mt}" for mt in MEDIA_TYPES}


def _audit_synthesis(text, ref_audio_path) -> None:
    """合成侧文本审计 (批次62, m10 方案 C 三层之二)。

    不记明文 — 文本只记 sha256 前 16 位指纹 + 长度, 参考音频只记文件名
    不记全路径 (个人敏感信息最小化, 审计日志需可长期留存)。
    审计写失败已由 audit.log_event 内部降级, 不影响合成。
    """
    from pathlib import Path as _Path

    from adr.core.audit import log_event, text_fp
    log_event("synthesis",
              text_fp=text_fp(text), text_len=len(text),
              ref=_Path(str(ref_audio_path)).name)


class SynthesisService:
    """无状态合成编排 (全 staticmethod; engine 显式传参, 便于测试注入)。"""

    # ── 档案解析 ──

    @staticmethod
    def load_profile(name: str) -> dict:
        """档案名 → meta dict; 非法名/不存在 → ProfileInvalidError/ProfileNotFoundError。"""
        from adr.server import pathsafe  # 延迟导入, 见模块 docstring

        if not pathsafe.is_safe_name(name):
            raise ProfileInvalidError(f"invalid profile name: {name}")
        try:
            return voice_library.load_voice(name)
        except FileNotFoundError:
            # 批次88 (BUG-04): 只把"档案不存在"映射 404; meta.json 损坏/
            # 权限拒绝/JSON 语法错误等一律上抛, 由错误契约映射 500,
            # 避免运维把磁盘或数据问题误判成名字写错。
            raise ProfileNotFoundError(f"unknown profile: {name}")

    @staticmethod
    def profile_fill(
        meta: dict, *, ref_audio_path=None, prompt_text="",
        t2s_weights=None, vits_weights=None, emotion=None,
    ) -> dict:
        """请求显式值优先, 档案值兜底。

        语义镜像 v2 _resolve_profile: ref/prompt 用 falsy 判定 (显式空串也兜底),
        weights 用 is None 判定 (显式空串不兜底)。

        emotion (规范步骤 b): 情绪意图 (显式 tag 或自然语言描述)。档案绑定了
        emotion_refs 且请求未显式传 ref 时按意图路由; 命中条目的 prompt_text
        (该参考自己的转写) 优先于档案默认 prompt_text — 错配 prompt 是情感
        毒药 (规范 §六 教训 2)。未绑定/未命中静默回退默认参考, 不报错。
        """
        fill_ref, fill_prompt = ref_audio_path, prompt_text
        if emotion and not fill_ref:
            from adr.models.emotion_router import route_emotion_ref

            ent = route_emotion_ref(meta, intent=str(emotion))
            if ent and ent.get("ref"):
                fill_ref = ent["ref"]
                if not fill_prompt and ent.get("prompt_text"):
                    fill_prompt = ent["prompt_text"]
        return {
            "ref_audio_path": fill_ref or meta["ref_audio"],
            "prompt_text": fill_prompt or meta.get("prompt_text") or "",
            "t2s_weights": (t2s_weights if t2s_weights is not None
                            else meta.get("t2s_weights")),
            "vits_weights": (vits_weights if vits_weights is not None
                             else meta.get("vits_weights")),
        }

    # ── 参数校验 ──

    @staticmethod
    def validate_params(text, ref_audio_path, media_type="wav") -> str:
        """必填项 + media_type 白名单; 返回 lower 后的 media_type。"""
        if not text:
            raise SynthesisParamsError("text is required")
        if not ref_audio_path:
            raise SynthesisParamsError(
                "ref_audio_path is required "
                "(or pass profile / set ADR_TTS_DEFAULT_PROFILE)")
        mt = (media_type or "wav").lower()
        if mt not in MEDIA_TYPES:
            raise SynthesisParamsError(
                f"unsupported media_type: {mt}, "
                f"must be one of wav/mp3/raw/ogg/aac")
        return mt

    @staticmethod
    def content_type(media_type: str) -> str:
        """media_type → 响应 Content-Type (M3-a: 白名单/头的判断只在服务层)。"""
        return MEDIA_CONTENT_TYPES.get(media_type, "application/octet-stream")

    # ── 引擎调用 (split_method 兜底单点: 流式 cut3 / 非流式 cut1) ──
    # 注意: ADR 引擎 yield (chunk, sr) — 与 GSV pipeline 的 (sr, chunk) 相反

    @staticmethod
    def stream_chunks(engine, text, ref_audio_path, *, prompt_text="",
                      text_lang="zh", prompt_lang="zh", t2s_weights=None,
                      vits_weights=None, split_method=None, head_seed=-1,
                      top_k=15, top_p=1.0, temperature=1.0, speed_factor=1.0,
                      fragment_interval=None) -> Iterator:
        """流式合成: 透传引擎 synthesize_stream, yield (chunk, sr)。

        批次88 (CON-02): 引擎只吐裸 PCM 块; 容器的"头 + 裸块"契约仅对 wav
        成立。非 wav 由调用侧逐块独立编码成完整容器, 顺序拼接不是合法
        单流 — API 文档 docs/tts-api-spec.md §2.3 已声明该限制。
        """
        _audit_synthesis(text, ref_audio_path)
        return engine.synthesize_stream(
            text, ref_audio_path,
            prompt_text=prompt_text or "",
            text_lang=text_lang or "zh",
            prompt_lang=prompt_lang or "zh",
            t2s_weights=t2s_weights,
            vits_weights=vits_weights,
            split_method=split_method or "cut3",
            head_seed=head_seed,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            speed_factor=speed_factor,
            fragment_interval=fragment_interval,
        )

    @staticmethod
    def synthesize_once(engine, text, ref_audio_path, *, prompt_text="",
                        text_lang="zh", prompt_lang="zh", t2s_weights=None,
                        vits_weights=None, split_method=None, seed=-1,
                        top_k=15, top_p=1.0, temperature=1.0, speed_factor=1.0,
                        fragment_interval=None):
        """非流式合成: 透传引擎 synthesize, 返回 (wav, sr)。"""
        _audit_synthesis(text, ref_audio_path)
        return engine.synthesize(
            text, ref_audio_path,
            prompt_text=prompt_text or "",
            text_lang=text_lang or "zh",
            prompt_lang=prompt_lang or "zh",
            speed_factor=speed_factor,
            seed=seed,
            t2s_weights=t2s_weights,
            vits_weights=vits_weights,
            split_method=split_method or "cut1",
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            fragment_interval=fragment_interval,
        )

    # ── 线格式 ──

    @staticmethod
    def stream_bytes(engine, text, ref_audio_path, *, media_type="wav",
                     **stream_kwargs) -> Iterator[bytes]:
        """GSV api_v2 流式字节契约: wav 首块 44B 头, 之后裸 s16le PCM 块。

        ogg/aac/mp3 逐块独立编码 (块边界即容器边界)。
        其余参数同 stream_chunks。
        """
        from adr.server.audio_codec import (  # 延迟导入, 见模块 docstring
            pack_audio,
            to_int16,
            wave_header_chunk,
        )

        mt = media_type
        first = True
        for chunk, sr in SynthesisService.stream_chunks(
                engine, text, ref_audio_path, **stream_kwargs):
            if first and mt == "wav":
                yield wave_header_chunk(sample_rate=sr)
                mt = "raw"
                first = False
            yield pack_audio(BytesIO(), to_int16(chunk), sr, mt).getvalue()

    @staticmethod
    def frame_bytes(chunk, sr) -> bytes:
        """v3 websocket 帧契约: 每句逐帧完整 WAV (44B 头 + s16le PCM)。"""
        from adr.server.audio_codec import to_int16, wave_header_chunk  # 延迟导入, 见模块 docstring

        return wave_header_chunk(sample_rate=sr) + to_int16(chunk).tobytes()
