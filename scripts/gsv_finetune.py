"""C2: 用户声音 → GPT-SoVITS 微调一条龙 (切片→ASR→特征→s2→s1)。

用法: python scripts/gsv_finetune.py <音频> [--exp user_voice] [--skip-to STEP]
步骤: slice / asr / text / hubert / semantic / s2 / s1
产物: third_party/gpt_sovits/SoVITS_weights_v2/<exp>_e*.pth
       third_party/gpt_sovits/GPT_weights_v2/<exp>-e*.ckpt
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GSV = REPO / "third_party" / "gpt_sovits"
PY = sys.executable

PRE_GSV = GSV / "GPT_SoVITS" / "pretrained_models" / "gsv-v2final-pretrained"
PRE = GSV / "GPT_SoVITS" / "pretrained_models"


def run(argv: list, env: dict = None, desc: str = "", timeout: int | None = None):
    """argv 一律传参数列表 (shell=False): 路径含空格/中文/特殊字符不会被二次
    解析, 也不存在命令注入面 (审计 R5-SCR-01)。

    F2: 每步显式超时 — 上游 ASR/训练卡死时不能无限挂住; 超时抛 RuntimeError
    由 console._train_reader 收成 failed (而不是永远 running)。
    F5: 打印 [[STAGE]] 供服务端解析出当前步骤; PYTHONUNBUFFERED=1 保证
    上游 print 立即进管道, 否则前端 stage/日志长时间空转。
    """
    print(f"\n[[STAGE]] {desc}\n{'=' * 60}\n>>> {desc}\n"
          f"{subprocess.list2cmdline(argv)}\n{'=' * 60}", flush=True)
    e = os.environ.copy()
    # 官方脚本依赖从仓库根 import (tools./GPT_SoVITS.), 需显式 PYTHONPATH
    e["PYTHONPATH"] = f"{GSV};{GSV / 'GPT_SoVITS'}" + \
        (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
    e["PYTHONUNBUFFERED"] = "1"
    if env:
        e.update({k: str(v) for k, v in env.items()})
    try:
        r = subprocess.run(argv, cwd=str(GSV), env=e, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"步骤超时 ({desc}, 上限 {timeout}s) — 已终止, 请检查显存/依赖或换更长超时")
    if r.returncode != 0:
        raise RuntimeError(f"步骤失败 ({desc}): exit={r.returncode}")


# 素材不合格 (而非训练失败) 的退出码: 壳/控制台据此显示
# "素材未通过检查", 而不是笼统的"训练失败"。
REJECT_EXIT = 42
MIN_VALID_SLICES = 2          # 有效片段下限 (与有效时长同时满足才算通过)
MIN_VALID_SECONDS = 10.0      # 有效片段总时长下限 (秒)


def _asr_text_usable(text: str) -> bool:
    """文本非空且不是 ASR 长段幻觉 (如 Fun-ASR 重复 '庆宴庆宴…')."""
    s = "".join(ch for ch in (text or "")
                if ch.isalnum() or "\u4e00" <= ch <= "\u9fff")
    if len(s) < 2:
        return False
    if len(s) >= 20:
        from collections import Counter
        top = Counter(s).most_common(1)[0][1]
        if top / len(s) >= 0.35:
            return False
        bigrams = Counter(s[i:i + 2] for i in range(len(s) - 1))
        repeated = sum(c for c in bigrams.values() if c >= 3)
        if len(s) >= 24 and repeated / max(1, len(s) - 1) >= 0.5:
            return False
    return True


def _wav_seconds(path: str) -> float:
    import wave
    try:
        with wave.open(path, "rb") as w:
            return w.getnframes() / float(w.getframerate() or 1)
    except Exception:
        return 0.0


def _asr_classify(fp: Path) -> tuple[list[str], list[tuple[str, str]], int]:
    """把 ASR 标注按可用性分成 (有效行, [(无效行, 原因)], 总标注行数)。"""
    rows: list[str] = []
    invalid: list[tuple[str, str]] = []
    lines = (fp.read_text(encoding="utf-8", errors="replace").splitlines()
             if fp.exists() else [])
    for ln in lines:
        if ln.count("|") < 3:
            continue
        text = ln.rsplit("|", 1)[-1]
        if not text.strip():
            invalid.append((ln, "无可用语音"))
        elif not _asr_text_usable(text):
            invalid.append((ln, "识别文本疑似重复/乱码"))
        else:
            rows.append(ln)
    return rows, invalid, len(lines)


def _asr_review(fp: Path, sliced: Path | None = None) -> bool:
    """F2: ASR 产物检查。返回 True=通过。

    通过条件: 有效片段 ≥ MIN_VALID_SLICES 且有效总时长 ≥ MIN_VALID_SECONDS
    (sliced 未提供时只按条数)。空文本/重复幻觉文本不计入有效片段。
    不合格时不抛"训练失败", 而是逐条列出片段问题并返回 False — 调用方用
    REJECT_EXIT 退出 (除非用户显式选择仍继续训练)。
    """
    if not fp.exists():
        print("[reject] ASR 未产出标注文件 (可能所有片段都无法识别)", flush=True)
        return False
    rows, invalid, total_lines = _asr_classify(fp)
    for ln, why in invalid:
        name = Path(ln.split("|")[0]).name
        print(f"[reject] 片段不符合要求 ({why}): {name}", flush=True)
    total = len(list(sliced.glob("*.wav"))) if sliced and sliced.is_dir() else total_lines
    valid_sec = sum(_wav_seconds(ln.split("|")[0]) for ln in rows)
    if sliced is not None and valid_sec < MIN_VALID_SECONDS:
        print(f"[reject] 有效片段总时长 {valid_sec:.1f}s < {MIN_VALID_SECONDS:.0f}s "
              f"({len(rows)} 条 / 切片 {total} 条), 素材不符合训练要求 — "
              "请上传更长的清晰人声 (建议 ≥1 分钟, 减少背景音乐/静音)", flush=True)
        return False
    if len(rows) < MIN_VALID_SLICES:
        print(f"[reject] 有效片段 {len(rows)} 条 < {MIN_VALID_SLICES} 条 (切片 {total} 条), "
              "素材不符合训练要求 — 请上传更长的清晰人声 (建议 ≥1 分钟, 减少背景音乐/静音)",
              flush=True)
        return False
    print(f"[asr] 片段检查通过: {len(rows)}/{total} 条可用, 有效时长 {valid_sec:.1f}s "
          f"(要求 ≥{MIN_VALID_SLICES} 条且 ≥{MIN_VALID_SECONDS:.0f}s)", flush=True)
    return True


def _split_long_slices(d: Path, max_sec: float = 10.0) -> int:
    """把 >max_sec 的切片强制等分到 ≤max_sec。

    slicer2 在连续语音/有底噪录音中检测不到静音时会把整段 60s 原样输出成一条;
    直接喂 ASR 会幻觉, 且训练 clip 过长。这里按等分补齐 (不依赖静音检测)。
    """
    import math
    import wave

    split_count = 0
    for p in sorted(d.glob("*.wav")):
        try:
            with wave.open(str(p), "rb") as w:
                sr = w.getframerate() or 1
                ch = w.getnchannels()
                sampwidth = w.getsampwidth()
                nframes = w.getnframes()
                raw = w.readframes(nframes)
            dur = nframes / float(sr)
            if nframes <= 0 or dur <= max_sec + 0.05:
                continue
            parts = int(math.ceil(dur / max_sec))
            frame_bytes = max(1, ch * sampwidth)
            bounds = [round(i * nframes / parts) for i in range(parts + 1)]
            for i in range(parts):
                seg = raw[bounds[i] * frame_bytes: bounds[i + 1] * frame_bytes]
                if not seg:
                    continue
                out = p.with_name(f"{p.stem}_part{i + 1:02d}.wav")
                with wave.open(str(out), "wb") as wo:
                    wo.setnchannels(ch)
                    wo.setsampwidth(sampwidth)
                    wo.setframerate(sr)
                    wo.writeframes(seg)
            p.unlink()
            split_count += 1
            print(f"[slice] 超长片段 {p.name} ({dur:.1f}s) 已强制切分为 "
                  f"{parts} 段 (每段 ≤{max_sec:.0f}s)", flush=True)
        except Exception as e:
            print(f"[warn] 超长片段切分失败 {p.name}: {e}", flush=True)
    return split_count


def _prune_short_slices(d: Path, min_sec: float = 1.2) -> int:
    """剔除超短切片 (<1.2s), 并逐条说明为什么不合格。

    这类碎片 ASR 只能返回空 (FunASR generate 返回空列表, whisper 空文本),
    留着会让整条素材丢掉标注, 进而触发 "有效标注 <3" 的整体中止。
    """
    import wave
    removed = 0
    for p in sorted(d.glob("*.wav")):
        try:
            with wave.open(str(p), "rb") as w:
                dur = w.getnframes() / float(w.getframerate() or 1)
        except Exception:
            continue  # 读不了就交给 ASR 自己判断
        if dur < min_sec:
            print(f"[reject] 片段不符合要求 (时长 {dur:.2f}s < {min_sec}s): {p.name}", flush=True)
            try:
                p.unlink()
                removed += 1
            except OSError:
                pass
    return removed


def _audio_level_warning(d: Path, min_dbfs: float = -35.0) -> str:
    """录音整体音量过低提醒 (不阻断训练, 由前端弹桌面横幅)。

    碎片/静音切片已在上一步剔除; 对剩余切片取平均 RMS。低于阈值时返回文案,
    让用户知道"合成出来声音小"的根因在素材, 而不是引擎坏了。
    """
    import math
    import wave

    import numpy as np

    vals = []
    for p in sorted(d.glob("*.wav")):
        try:
            with wave.open(str(p), "rb") as w:
                n, width = w.getnframes(), w.getsampwidth()
                raw = w.readframes(n)
        except Exception:
            continue
        if width == 2:
            a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 4:
            a = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        elif width == 1:
            a = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
        else:
            continue
        if a.size:
            vals.append(float(np.sqrt((a ** 2).mean())))
    if not vals:
        return ""
    rms = sum(vals) / len(vals)
    dbfs = 20 * math.log10(max(rms, 1e-8))
    if dbfs < min_dbfs:
        return (f"录音音量偏低 (平均 {dbfs:.0f} dBFS), 合成声音可能偏小; "
                "建议靠近麦克风、调大录音音量后重录")
    return ""


def _weights(exp: str, kind: str) -> list:
    d = GSV / ("SoVITS_weights_v2" if kind == "s2" else "GPT_weights_v2")
    pat = f"{exp}_e*.pth" if kind == "s2" else f"{exp}-e*.ckpt"
    return sorted(d.glob(pat), key=lambda p: p.stat().st_mtime)


def _pick_ref(candidates, fallback: str, exp: str) -> str:
    """从切片中挑一段 3~10s 的当建档 ref; 无合格切片则取第一个裁到 8s。

    实测事故: 文件名排序的第一个切片可能超 10s (yui 首切片 10.5s), 直接建档后
    Clone 合成抛 "参考音频在3~10秒范围外" → tts failed。GSV 硬限制 3~10s,
    与 train_gate._clip_ref 同源踩坑, 上限取 9.5s 留重采样帧数安全边。
    """
    import soundfile as sf
    ok = []
    for p in candidates:
        try:
            i = sf.info(str(p))
            dur = i.frames / i.samplerate
        except Exception:
            continue
        if 3.0 <= dur <= 9.5:
            ok.append((abs(dur - 7.0), p))  # 优先最接近 7s 的切片
    if ok:
        ok.sort()
        return str(ok[0][1].resolve())
    # 切片全超长/过短 (或无切片, fallback=原始长录音): 去静音裁 8s 落盘
    import librosa
    src = candidates[0] if candidates else fallback
    y, sr = librosa.load(str(src), sr=None, mono=True)
    y, _ = librosa.effects.trim(y, top_db=30)
    y = y[: int(8.0 * sr)]
    out = GSV / "output" / f"bind_ref_{exp}.wav"
    sf.write(str(out), y, sr)
    print(f"[bind] 无 3~10s 合格切片, 已裁剪: {Path(src).name} -> {out.name} (8s)", flush=True)
    return str(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", nargs="+", help="原始音频 (mp3/wav, 可传多段合并到同一数据集)")
    ap.add_argument("--exp", default="user_voice")
    ap.add_argument("--s2-epochs", type=int, default=8)
    ap.add_argument("--s1-epochs", type=int, default=8)
    ap.add_argument("--batch-size", default="auto",
                    help="O1: auto=按显存分档 (≥11GB→6 / ≥7.5GB→4 / ≥4.5GB→2 / "
                         "更低→1+10s截断), 或显式数字; 实测锚点 8GB@bs4 峰值 7.8GB")
    ap.add_argument("--max-clip-sec", type=float, default=None,
                    help="W3: 长 clip 截断秒数 (4GB 显存训练用 10, 配 --batch-size 1~2; 不传=不截)"
                         " 需 s2 训练补丁 (apply_compat_patches.py #16/#17) 配合生效")
    ap.add_argument("--skip-to", default="slice",
                    choices=["slice", "asr", "text", "hubert", "semantic", "s2", "s1"])
    ap.add_argument("--skip-s1", action="store_true",
                    help="C2 快配方: 只微调 s2 (音色), ~7 分钟到 sim 0.80+;"
                         " s1 全量微调 ~50min 且对相似度无益")
    ap.add_argument("--resume-from", default=None, metavar="voice:名字",
                    help="C3 增量续练: 从音色档案的微调权重出发训练 (新数据叠练不重来)")
    ap.add_argument("--bind-voice", default=None,
                    help="C3 训完自动把最新权重绑定到该音色档案")
    ap.add_argument("--allow-material-reject", action="store_true",
                    help="素材未通过检查时仍允许继续训练 (前端勾选; 结果可能变差)")
    ap.add_argument("--allow-cpu-train", action="store_true",
                    help="无可用 NVIDIA GPU 时允许用 CPU 训练 (速度很慢; "
                         "默认关闭, 由用户在训练页显式开启后传入)")
    args = ap.parse_args()

    exp = args.exp
    # exp 会拼进目录名/权重 glob 与临时配置 — 入口统一清洗, 去路径成分与
    # 元字符 (合法中文/下划线名不受影响)
    from adr.core.naming import sanitize_exp_name
    exp = sanitize_exp_name(exp, fallback="user_voice")
    if args.max_clip_sec:
        os.environ["ADR_MAX_CLIP_SEC"] = str(args.max_clip_sec)

    # C3: 从音色档案续练 — 读档案的 s2 微调权重作为初始化
    resume_s2g = None
    if args.resume_from:
        assert args.resume_from.startswith("voice:"), "--resume-from 仅支持 voice:名字"
        from adr.models.voice_library import load_voice
        v = load_voice(args.resume_from[6:])
        resume_s2g = v.get("vits_weights")
        assert resume_s2g and Path(resume_s2g).exists(), \
            f"档案「{v['name']}」无微调权重, 无法续练 (先跑一次普通微调)"
        # 微调权重缺 enc_q (后验编码器, 推理不需要被 savee 丢弃, 但训练必需)
        # → 以官方预训练补全缺失键, 合并为完整初始化 ckpt
        import torch
        sys.path.insert(0, str(GSV / "GPT_SoVITS"))  # utils pickle 依赖
        try:
            official = torch.load(PRE_GSV / "s2G2333k.pth", map_location="cpu",
                                  weights_only=False)["weight"]
            finetuned = torch.load(resume_s2g, map_location="cpu",
                                   weights_only=False)["weight"]
            merged = {**official, **finetuned}
            merged_p = GSV / "TEMP" / f"resume_init_{exp}.pth"
            merged_p.parent.mkdir(exist_ok=True)
            torch.save({"weight": merged}, merged_p)
            print(f"[resume] 合并初始化 ckpt (补 enc_q 等 {len(official)-len(set(finetuned)&set(official))} 键): {merged_p}")
            resume_s2g = str(merged_p)
        finally:
            sys.path.remove(str(GSV / "GPT_SoVITS"))
        print(f"[resume] 从档案「{v['name']}」权重续练: {v.get('vits_weights')}")
    sliced = GSV / "output" / "slicer_opt" / exp
    asr_out = GSV / "output" / "asr_opt"
    list_file = asr_out / f"{exp}.list"  # fasterwhisper_asr 以输入目录名 (即 exp) 命名
    logs = GSV / "logs" / exp
    audios = [str(Path(a).resolve()) for a in args.audio]
    for _a in audios:
        if not Path(_a).is_file():
            raise RuntimeError(f"音频文件不存在: {_a}")
    audio = audios[0]
    # 权重输出根目录 (官方 webui 启动时创建, 这里补建)
    for d in ["SoVITS_weights_v2", "GPT_weights_v2"]:
        (GSV / d).mkdir(exist_ok=True)
    steps = ["slice", "asr", "text", "hubert", "semantic", "s2", "s1"]
    start = steps.index(args.skip_to)

    # F3: 同名实验重新完整训练时, 上次的切片/标注/特征/ckpt 若不清, 官方脚本
    # 会"复用"它们 (merge 还有 `not dst.exists()` 直接跳过), 训出来的模型混着
    # 旧数据且极难察觉。完整重跑 (start=0) 视为全新实验; 断点续跑不动。
    if start <= 0:
        import shutil
        for d in (sliced, logs):
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
                print(f"[clean] 清除同名实验的中间产物: {d}", flush=True)
        list_file.unlink(missing_ok=True)

    # 设备能力分级: 数据准备 (slice/asr/特征) CPU 可跑; s2/s1 训练必须 NVIDIA CUDA
    import torch
    # 以「轮子能否真正执行 kernel」为准: P106 等 Pascal 配 cu130 轮子时
    # is_available() 仍为 True, 但训练第一个 kernel 就会 "no kernel image"。
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    try:
        from adr.core.device import cuda_callable
        has_cuda = cuda_callable()
    except Exception:
        has_cuda = torch.cuda.is_available()
    fp16_ok = False
    if has_cuda:
        try:
            from adr.core.device import describe_arch
            _cap = torch.cuda.get_device_capability(0)
            fp16_ok = bool(describe_arch((int(_cap[0]), int(_cap[1]))).get("fp16", True))
        except Exception:
            fp16_ok = True
        print(f"[device] NVIDIA CUDA: {torch.cuda.get_device_name(0)} — 全功能 (训练+推理)"
              + ("" if fp16_ok else " [该卡不支持 fp16, 数据准备/推理用 fp32]"))
    else:
        if args.allow_cpu_train:
            print("[device] 未检测到可用 NVIDIA GPU — 已按「允许 CPU 训练」以 CPU 模式继续 "
                  "(关闭半精度; 速度很慢)", flush=True)
        else:
            print("[device] 未检测到可用 NVIDIA GPU — 本轮仅允许数据准备; "
                  "训练 (s2/s1) 需要 NVIDIA GPU (AMD/Intel 显卡暂不支持训练, 可用 CPU 推理+门禁)")
    # ct2 无静默回退: CPU+float16 直接 LOAD FAIL; Maxwell 5.x 亦无 fp16
    asr_prec = "float16" if (has_cuda and fp16_ok) else "int8"
    is_half = "True" if (has_cuda and fp16_ok) else "False"  # BERT/HuBERT half CPU/旧卡不支持

    # O1: batch_size 自适应 — 按显存分档 (实测锚点: 8GB@bs4 峰值 7.8GB,
    # 4GB@bs1 训练自身 ~3.1-3.5GB; 更高显存提 bs 换吞吐, 更低显存降 bs + 截 clip)
    bs_arg = str(args.batch_size).strip().lower()
    if bs_arg != "auto":
        args.batch_size = int(bs_arg)
    elif has_cuda:
        gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        if gb >= 11:
            args.batch_size, cap = 6, None
        elif gb >= 7.5:
            args.batch_size, cap = 4, None
        elif gb >= 4.5:
            args.batch_size, cap = 2, None
        else:
            args.batch_size, cap = 1, 10.0
        if cap and not args.max_clip_sec:
            args.max_clip_sec = cap  # 低显存配 10s 截断 (W3 补丁), 否则 OOM 风险
        print(f"[O1] 显存 {gb:.1f}GB -> batch_size={args.batch_size}"
              + (f" + clip≤{cap:.0f}s" if cap else ""))
    else:
        args.batch_size = 1
        print("[O1] 无 CUDA: batch_size=1 (本轮仅数据准备)")

    if start <= 0:
        for _i, _a in enumerate(audios, 1):
            desc = ("1/7 静音切片" if len(audios) == 1
                    else f"1/7 静音切片 ({_i}/{len(audios)})")
            run([PY, "-s", "tools/slice_audio.py", _a, str(sliced),
                 "-34", "4000", "300", "10", "500", "0.9", "0.25", "0", "1"],
                desc=desc, timeout=3600)
        if len(audios) > 1:
            print(f"[slice] 已合并 {len(audios)} 段录音的切片到同一数据集", flush=True)
        n_split = _split_long_slices(sliced) if sliced.is_dir() else 0
        if n_split:
            print(f"[slice] 已强制切分 {n_split} 条超长切片 (每段 ≤10s)", flush=True)
        removed = _prune_short_slices(sliced)
        if removed:
            print(f"[slice] 剔除 {removed} 条 <1.2s 碎片 (ASR 无法转写)", flush=True)
    # 素材音量检查: 过低只提示 (不拒绝训练), 前端据此弹"声音不够大"桌面横幅
    level_warn = _audio_level_warning(sliced) if sliced.is_dir() else ""
    if level_warn:
        print(f"[warn] {level_warn}", flush=True)
    if start <= 1:
        # ASR: 中文自动转 FunASR (modelscope 下载 paraformer, 一次性的)
        # 重跑前先删旧 list — 上游若是追加写, 旧标注会混进本次训练
        list_file.unlink(missing_ok=True)
        n_slices = len(list(sliced.glob("*.wav"))) if sliced.is_dir() else 0
        run([PY, "-s", "tools/asr/fasterwhisper_asr.py",
             "-i", str(sliced), "-o", str(asr_out),
             "-s", "medium", "-l", "zh", "-p", asr_prec],
            desc=f"2/7 ASR 转录 — 正在检查和处理片段 (共 {n_slices} 条)",
            timeout=7200)
        list_file = asr_out / f"{sliced.name}.list"

    # F2: 只要还会跑特征步骤, 先校验 ASR 标注 (空产物在这里中止, 而不是
    # 等训练时报 shape 错)。不合格 = 素材问题 (REJECT_EXIT), 不是训练失败,
    # 前端据此提示"素材未通过检查"。
    if start <= 2:
        if not _asr_review(list_file, sliced):
            if args.allow_material_reject:
                # 勾选继续只针对"质量不达标但有可用片段"; 若连一条有效标注
                # 都没有, 下游 1-get-text.py 必然崩溃, 仍按素材未通过退出
                usable, _invalid, _n = _asr_classify(list_file)
                if not usable:
                    print("[[STAGE]] 素材检查未通过", flush=True)
                    print("[reject] 没有任何可用的标注片段 — 无法继续训练 "
                          "(即使勾选「仍允许继续训练」也需要至少一条有效片段); "
                          "请更换更长、更清晰的单人语音 (建议 ≥1 分钟, "
                          "减少背景音乐/静音) 后重试", flush=True)
                    raise SystemExit(REJECT_EXIT)
                print("[warn] 素材检查未通过, 但已勾选「仍允许继续训练」— 继续执行; "
                      "训练结果可能变差, 建议后续更换更清晰的素材", flush=True)
            else:
                print("[[STAGE]] 素材检查未通过", flush=True)
                print("[reject] 素材未通过检查 — 请更换更长、更清晰的单人语音 "
                      "(建议 ≥1 分钟, 减少背景音乐/静音) 后重试; "
                      "如确认仍要训练, 可勾选「素材未通过仍继续训练」", flush=True)
                raise SystemExit(REJECT_EXIT)

    common_env = {
        "inp_text": list_file, "inp_wav_dir": sliced, "exp_name": exp,
        "i_part": 0, "all_parts": 1, "opt_dir": logs,
        "is_half": is_half, "version": "v2",
    }
    if start <= 2:
        run([PY, "-s", "GPT_SoVITS/prepare_datasets/1-get-text.py"],
            env={**common_env,
                 "bert_pretrained_dir": PRE / "chinese-roberta-wwm-ext-large"},
            desc="3/7 文本+BERT 特征", timeout=1800)
    if start <= 3:
        run([PY, "-s", "GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py"],
            env={**common_env, "cnhubert_base_dir": PRE / "chinese-hubert-base"},
            desc="4/7 HuBERT 特征", timeout=1800)
    if start <= 4:
        run([PY, "-s", "GPT_SoVITS/prepare_datasets/3-get-semantic.py"],
            env={**common_env, "pretrained_s2G": PRE_GSV / "s2G2333k.pth",
                 "s2config_path": GSV / "GPT_SoVITS" / "configs" / "s2.json"},
            desc="5/7 语义 token", timeout=1800)

    # 合并单分片产物 (all_parts=1 时官方 webui 也会做这步)
    # F3: 必须覆盖写 — 旧实现 `and not dst.exists()` 会保留上次同名实验的
    # 合并文件, 本次新特征虽然生成了却永远进不了训练。
    import shutil
    for src, dst in [
        (logs / "2-name2text-0.txt", logs / "2-name2text.txt"),
        (logs / "6-name2semantic-0.tsv", logs / "6-name2semantic.tsv"),
    ]:
        if src.exists():
            shutil.copy2(src, dst)
            print(f"[merge] {src.name} -> {dst.name} (overwrite)", flush=True)

    if start <= 5:
        # s2/s1 默认必须 CUDA; 用户显式允许 (--allow-cpu-train) 时走 CPU:
        # 关闭半精度/混合精度, 上游 s2/s1 脚本自带 CPU 分支 (很慢)。
        if not has_cuda and not args.allow_cpu_train:
            raise SystemExit(
                "[abort] 训练步骤需要 NVIDIA GPU (CUDA)。当前无 NVIDIA 环境。\n"
                "  已完成的切片/ASR/特征产物已缓存, 换 NVIDIA 环境后 "
                f"--skip-to s2 可直接续跑训练。\n"
                "  如确需用 CPU 训练, 请在控制台训练页勾选「允许 CPU 训练」后重试。")
        # s2 (SoVITS/VITS 声学) 微调
        os.makedirs(logs / "logs_s2_v2", exist_ok=True)  # ckpt 保存需要
        # 清残留 STOP: 上次门禁早停的信号文件若不删, 本次第 1 轮就会假早停
        stale_stop = logs / "STOP"
        if stale_stop.exists():
            stale_stop.unlink()
            print(f"[finetune] 已清除残留早停信号: {stale_stop}")
        cfg = json.loads(open(GSV / "GPT_SoVITS" / "configs" / "s2.json").read())
        cfg["train"]["batch_size"] = args.batch_size
        cfg["train"]["epochs"] = args.s2_epochs
        cfg["train"]["fp16_run"] = bool(has_cuda and fp16_ok)   # CPU 训练关闭半精度
        cfg["train"]["pretrained_s2G"] = resume_s2g or str(PRE_GSV / "s2G2333k.pth")
        cfg["train"]["pretrained_s2D"] = str(PRE_GSV / "s2D2333k.pth")
        cfg["train"]["if_save_latest"] = True
        cfg["train"]["if_save_every_weights"] = True
        cfg["train"]["save_every_epoch"] = 1
        cfg["train"]["grad_ckpt"] = True     # 梯度检查点省显存
        cfg["train"]["gpu_numbers"] = "0"    # s2_train 需要 (webui 默认填)
        cfg["train"]["text_low_lr_rate"] = 0.4
        cfg["train"]["lora_rank"] = 32
        cfg["model"]["version"] = "v2"
        cfg["data"]["exp_dir"] = str(logs)
        cfg["s2_ckpt_dir"] = str(logs)
        cfg["save_weight_dir"] = "SoVITS_weights_v2"
        cfg["name"] = exp
        cfg["version"] = "v2"
        tmp_cfg = GSV / "TEMP" / "tmp_s2.json"
        tmp_cfg.parent.mkdir(exist_ok=True)
        tmp_cfg.write_text(json.dumps(cfg), encoding="utf-8")
        # O3: Ampere+ 显卡 (A2000/30/40 系) 走 bf16 混合精度 — 显存降 30~40%,
        # 免 loss scale 更稳; 老卡 (Turing-) 自动回落 fp16 现状。
        # 注意: 部分 CUDA/cuFFT 组合不支持 bf16 FFT (s2 训练内 STFT 会直接抛
        # "cuFFT doesn't support tensor of type: BFloat16"), 故先实测一次再决定。
        s2_env = None
        if has_cuda and fp16_ok and torch.cuda.is_bf16_supported():
            try:
                torch.fft.rfft(torch.zeros(64, dtype=torch.bfloat16, device="cuda"))
                s2_env = {"ADR_S2_BF16": "1"}
            except Exception as e:
                print(f"[O3] cuFFT 不支持 bf16 FFT ({e.__class__.__name__}), 回落 fp16 混合精度")
        # F4: 训练进程 exit=0 不等于有产物 (上游可能因数据为空/早停直接返回)。
        # 记录训练前权重集合, 训完必须看到"新增或更新"的 s2 权重才继续。
        before_s2 = {p.resolve() for p in _weights(exp, "s2")}
        t_s2 = time.time()
        run([PY, "-s", "GPT_SoVITS/s2_train.py", "--config", str(tmp_cfg)],
            env=s2_env, desc=f"6/7 SoVITS 微调 ({args.s2_epochs} epochs)",
            timeout=args.s2_epochs * 1800 + 1800)
        ws = [p for p in _weights(exp, "s2")
              if p.resolve() not in before_s2 or p.stat().st_mtime >= t_s2 - 2]
        if not ws:
            raise SystemExit(f"[abort] s2 训练已结束但未产出新权重 ({exp}_e*.pth) — "
                             "检查训练日志/早停信号/数据量; 旧权重不当作本次结果")

        # C3: 训完自动把最新 s2 权重绑定到音色档案 (不存在则自动建档, 闭环断点修复)
        if args.bind_voice:
            if ws:
                from adr.models.voice_library import VOICES_DIR, save_voice
                meta_p = VOICES_DIR / args.bind_voice / "meta.json"
                if meta_p.exists():
                    # 批次50: 版本化绑定 — 旧权重自动入 weights_history, 翻车可回滚
                    from adr.models.voice_library import bind_weights
                    bind_weights(args.bind_voice, str(ws[-1].resolve()),
                                 note="续训/重训新版本 (gsv_finetune)")
                    print(f"[bind] 档案「{args.bind_voice}」已绑定最新权重 (旧版入史): {ws[-1].name}")
                else:
                    # 首次训练用户无档案: 用本次切片当 ref 自动建档
                    # (切片已静音修剪, 免 GPU 探测; t2s 留空 = 预训练 s1, 与 skip-s1 训练一致)
                    slices = sorted((GSV / "output" / "slicer_opt" / exp).glob("*.wav"))
                    ref = _pick_ref(slices, audio, exp)
                    save_voice(args.bind_voice, ref, "",
                               vits_weights=str(ws[-1].resolve()))
                    print(f"[bind] 已新建档案「{args.bind_voice}」(ref={Path(ref).name}, "
                          f"权重 {ws[-1].name}); Clone 页点「刷新音色列表」即可用")

    if start <= 6 and not args.skip_s1:
        # s1 (GPT 语义) 微调
        import yaml
        os.makedirs(logs / "logs_s1_v2", exist_ok=True)  # ckpt 保存需要
        cfg = yaml.safe_load(open(GSV / "GPT_SoVITS" / "configs" / "s1longer-v2.yaml",
                                  encoding="utf-8"))
        cfg["train"]["batch_size"] = args.batch_size
        cfg["train"]["epochs"] = args.s1_epochs
        cfg["train"]["precision"] = "16-mixed" if has_cuda else "32"   # CPU 训练 fp32
        cfg["pretrained_s1"] = str(PRE_GSV / "s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt")
        cfg["train"]["save_every_n_epoch"] = 1
        cfg["train"]["if_save_every_weights"] = True
        cfg["train"]["if_save_latest"] = True
        cfg["train"]["if_dpo"] = False
        cfg["train"]["half_weights_save_dir"] = "GPT_weights_v2"
        cfg["train"]["exp_name"] = exp
        cfg["train_semantic_path"] = str(logs / "6-name2semantic.tsv")
        cfg["train_phoneme_path"] = str(logs / "2-name2text.txt")
        cfg["output_dir"] = str(logs / "logs_s1_v2")
        tmp_cfg = GSV / "TEMP" / "tmp_s1.yaml"
        tmp_cfg.parent.mkdir(exist_ok=True)
        tmp_cfg.write_text(yaml.dump(cfg, allow_unicode=True), encoding="utf-8")
        env = {"_CUDA_VISIBLE_DEVICES": "0", "hz": "25hz"}
        before_s1 = {p.resolve() for p in _weights(exp, "s1")}
        t_s1 = time.time()
        run([PY, "-s", "GPT_SoVITS/s1_train.py", "--config_file", str(tmp_cfg)],
            env=env, desc=f"7/7 GPT 微调 ({args.s1_epochs} epochs)",
            timeout=args.s1_epochs * 1800 + 1800)
        new_s1 = [p for p in _weights(exp, "s1")
                  if p.resolve() not in before_s1 or p.stat().st_mtime >= t_s1 - 2]
        if not new_s1:
            raise SystemExit(f"[abort] s1 训练已结束但未产出新权重 ({exp}-e*.ckpt) — "
                             "检查训练日志/早停信号/数据量; 旧权重不当作本次结果")

    print(f"\n[DONE] 权重: {GSV}/SoVITS_weights_v2 与 GPT_weights_v2 下找 {exp}")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        # 子步骤失败给一行中文错误即可, 不再整屏 traceback (子进程已打印细节)
        print(f"[error] {e}", flush=True)
        raise SystemExit(1)
