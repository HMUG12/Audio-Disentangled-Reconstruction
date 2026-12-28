"""打包前 runtime 体检 (批次49b, 分发瘦身拍板落地)。

背景 (2026-10-10 实测): v1.0.0 安装包 runtime 3.89GB 中 2.06GB 是
third_party/gpt_sovits 根级的实验临时权重副本 (时间戳命名 .pth, 3×585MB
为同一文件复制三份, 无任何代码/meta 引用) 被全量拷贝带入。清理后
runtime 1.78GB。本脚本固化排除规则, 防止垃圾再混入。

检查项:
1. third_party/gpt_sovits 根级裸 .pth → FAIL (权重只允许在固定子目录)
2. 个人数据面 (data/output/logs/GPT_weights_v2/SoVITS_weights_v2/) → FAIL
   (便携包通用分发, 不带个人档案/训练产物/日志)
3. 底模 pretrained_models/ → FAIL (按设计首启 bootstrap 下载, 打包含底模
   会让安装包 +5GB)
4. CPU 包不得含 nvidia_* CUDA 库 (torch CUDA 版 ~2.5GB 经 pip 包拆分进入;
   GPU 包构建时传 --allow-cuda 放行) — 双包拍板见内部批次计划 G 节
5. 体积分布 + 总量告警 (>2.2GB WARN: 高于清理后基线 1.78GB+余量)
6. configs/*.yaml 必须随包 (v1.0.0 缺口: build_runtime.ps1 未拷 configs/,
   安装机 preset 全部静默回落内置默认值, 日志报 default.yaml 缺失)
7. 多语言 G2P 包必须随包 (批次53: pyopenjtalk/jamo/ToJyutping/ko_pron —
   日/韩/粤合成的 import 链, 缺失则 text_lang=ja/ko/yue 请求 400)
8. 训练脚本必须随包 (批次71, 复盘§一: v1.0.1/v1.3.1 双包漏拷 scripts/,
   console.py 以子进程调 REPO/scripts/*.py → 训练 500)
9. bin/ffmpeg.exe + ffprobe.exe 必须随包 (批次71 依赖自包含, 闭审计附录
   A-1: GSV 训练切片与 uvr5 裸调 "ffmpeg" 只认 PATH, server 启动时
   settings.ensure_runtime_bins_on_path 注入 runtime\bin)
10. redist/vc_redist.x64.exe 必须随包 (批次71: PBS Python 的 CRT 依赖,
    精简系统缺它装完 python.exe 起不来; installer.iss [Run] 静默安装)
11. python/nltk_data 必须随包 (批次74: g2p-en 的 cmudict + nltk
    PerceptronTagger; 缺失时英文合成 LookupError — 无外网机器无法补下载)
12. ASR 入口链必须可用 (批次75/76: tools/asr/fasterwhisper_asr.py 顶层
    "from tools.asr.funasr_asr import only_asr" → "from funasr import AutoModel"
    与 "from modelscope import snapshot_download" — 缺 funasr/modelscope 时
    训练管线 2/7 ASR 步骤直接 ModuleNotFoundError, 训练必挂)
13. 不得残留字节码缓存 (批次75: 安装包不应带 .pyc / __pycache__ 临时文件;
    自有代码树出现即 FAIL, site-packages 只统计告警)
14. runtime 源码树必须与仓库一致 (build_installer.ps1 只打包现有 runtime,
    不同步仓库源码; 1.3.2 三包因 runtime 陈旧整体漏掉最新修复 — 仅对
    仓库 build/ 下的真实构建产物生效, 测试用临时 runtime 跳过)
15. runtime.manifest.json (M4-a): 缺失只告警 (旧产物/临时 runtime 降级);
    存在则校验 schema / 必需模块集合 (对照 adr/modules.toml) / 无绝对路径

用法:
  python scripts/check_runtime.py                 # 自动探测 build/runtime-cpu|gpu
  python scripts/check_runtime.py --allow-cuda    # GPU 包构建体检
退出码: 0 通过 / 1 有 FAIL
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_RUNTIME = REPO / "build" / "runtime"
# 批次69 (Q3): 实际构建产物是 runtime-cpu / runtime-gpu / runtime-gpu-cu126,
# 旧默认 build/runtime 不存在
RUNTIME_CANDIDATES = (REPO / "build" / "runtime-cpu",
                      REPO / "build" / "runtime-gpu",
                      REPO / "build" / "runtime-gpu-cu126",
                      DEFAULT_RUNTIME)

# 个人数据面: 通用分发不得携带 (档案/训练产物/日志/实验输出)
PRIVATE_DIRS = ("data", "output", "logs", "GPT_weights_v2", "SoVITS_weights_v2")
# GSV 运行时必需的代码/文本资源之外, 根级不允许出现的权重形态
GSV_ROOT = Path("third_party") / "gpt_sovits"
WARN_TOTAL_GB_CPU = 2.2   # 清理后基线 1.78GB + 余量
WARN_TOTAL_GB_GPU = 4.6   # cu130 torch + nvidia_* 库实测 3.98GB + 余量


def dir_size_gb(p: Path) -> float:
    if not p.exists():
        return 0.0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1024**3


def _load_core_decl(name: str):
    """按文件路径加载 adr/core/<name>.py (纯标准库, 不触发 adr 包 __init__)。"""
    import importlib.util
    p = REPO / "adr" / "core" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_adr_core_{name}", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _default_runtime() -> Path:
    """批次69 (Q3): 未显式指定时按实际产物名探测, 全不存在则回落旧默认 (报不存在)。"""
    for p in RUNTIME_CANDIDATES:
        if p.is_dir():
            return p
    return DEFAULT_RUNTIME


# 文档中心白名单 (与 build_runtime.ps1 Step5 / docs_api.py DOC_CATALOG 同口径)
DOC_WHITELIST = (
    "README.md",
    "docs/quickstart.md", "docs/guide.md", "docs/troubleshooting.md",
    "docs/tts-api-spec.md", "docs/neko.md", "docs/device-requirements.md",
    "docs/settings-tutorial.md",
    "docs/en/quickstart.md", "docs/en/guide.md", "docs/en/troubleshooting.md",
    "docs/en/tts-api-spec.md", "docs/en/neko.md", "docs/en/device-requirements.md",
    "docs/en/settings-tutorial.md",
)
# third_party/gpt_sovits 排除口径 (与 build_runtime.ps1 Step5 robocopy 一致)
GSV_EXCLUDED_DIRS = frozenset((
    "__pycache__", ".git", ".github", "Docker", "docs", "logs", "output",
    "TEMP", "pretrained_models", "G2PWModel", "GPT_weights", "GPT_weights_v2",
    "GPT_weights_v3", "GPT_weightsSoVITS", "SoVITS_weights",
    "SoVITS_weights_v2", "SoVITS_weights_v3",
))
GSV_EXCLUDED_NAMES = frozenset(("G2PWModel_1.1.zip",))


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect(root: Path, skip_dirs: frozenset[str],
             skip_prefix: str = "",
             skip_names: frozenset[str] = frozenset()) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if not root.is_dir():
        return out
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if skip_prefix and rel.startswith(skip_prefix):
            continue
        if (any(part in skip_dirs for part in rel.split("/")[:-1])
                or p.name in skip_names or p.suffix == ".pyc"):
            continue
        out[rel] = p
    return out


def _diff_trees(rt_files: dict[str, Path], repo_files: dict[str, Path]
                ) -> tuple[list[str], list[str], list[str]]:
    missing = sorted(k for k in repo_files if k not in rt_files)
    extra = sorted(k for k in rt_files if k not in repo_files)
    stale = sorted(k for k in repo_files
                   if k in rt_files and _sha(repo_files[k]) != _sha(rt_files[k]))
    return missing, stale, extra


def _fmt_drift(tree: str, missing: list[str], stale: list[str],
               extra: list[str]) -> str:
    def brief(xs: list[str]) -> str:
        return ", ".join(xs[:4]) + (" ..." if len(xs) > 4 else "")

    parts = []
    if missing:
        parts.append(f"缺 {len(missing)} ({brief(missing)})")
    if stale:
        parts.append(f"旧 {len(stale)} ({brief(stale)})")
    if extra:
        parts.append(f"多 {len(extra)} ({brief(extra)})")
    return f"{tree}: " + " / ".join(parts)


def _source_drift(rt: Path) -> list[str]:
    """runtime 自有源码树 / 文档白名单 / GSV 源码 与仓库逐文件比对。"""
    problems: list[str] = []
    skip = frozenset(("__pycache__",))
    for name in ("adr", "configs", "scripts"):
        missing, stale, extra = _diff_trees(
            _collect(rt / name, skip), _collect(REPO / name, skip))
        if missing or stale or extra:
            problems.append(_fmt_drift(name, missing, stale, extra))
    docs_repo = {rel: REPO / rel for rel in DOC_WHITELIST if (REPO / rel).is_file()}
    docs_rt = {rel: rt / rel for rel in docs_repo if (rt / rel).is_file()}
    missing, stale, _extra = _diff_trees(docs_rt, docs_repo)
    if missing or stale:
        problems.append(_fmt_drift("docs", missing, stale, []))
    gsv_repo = _collect(REPO / "third_party" / "gpt_sovits", GSV_EXCLUDED_DIRS,
                        "tools/asr/models/", GSV_EXCLUDED_NAMES)
    gsv_rt = _collect(rt / "third_party" / "gpt_sovits", GSV_EXCLUDED_DIRS,
                      "tools/asr/models/", GSV_EXCLUDED_NAMES)
    missing, stale, _extra = _diff_trees(gsv_rt, gsv_repo)
    if missing or stale:
        problems.append(_fmt_drift("third_party/gpt_sovits", missing, stale, []))
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime", type=Path, default=None)
    ap.add_argument("--allow-cuda", action="store_true",
                    help="GPU 包构建: 放行 nvidia_* CUDA 库")
    args = ap.parse_args()
    rt = (args.runtime or _default_runtime()).resolve()

    fails: list[str] = []
    warns: list[str] = []

    if not rt.is_dir():
        print(f"[FAIL] runtime 目录不存在: {rt}")
        return 1

    # 1) GSV 根级裸 .pth (垃圾权重混入的第一现场)
    gsv_root = rt / GSV_ROOT
    if gsv_root.is_dir():
        stray = sorted(f.name for f in gsv_root.glob("*.pth") if f.is_file())
        if stray:
            fails.append(
                f"third_party/gpt_sovits 根级裸 .pth ×{len(stray)} (实验临时权重混入, "
                f"v1.0.0 曾因此安装包多 2.06GB): {stray[:4]}"
                + (" ..." if len(stray) > 4 else ""))

    # 2) 个人数据面
    for d in PRIVATE_DIRS:
        if (rt / d).exists():
            fails.append(f"个人数据面混入: {d}/ (通用分发不带档案/训练产物/日志)")
    if gsv_root.is_dir():
        for d in PRIVATE_DIRS:
            if (gsv_root / d).exists():
                fails.append(f"个人数据面混入: third_party/gpt_sovits/{d}/")

    # 3) 底模应走首启 bootstrap 下载
    pre = gsv_root / "GPT_SoVITS" / "pretrained_models"
    if pre.exists():
        fails.append(
            f"pretrained_models/ 不应打包 ({dir_size_gb(pre):.2f}GB) — "
            "按设计首启 bootstrap 下载 (gsv_engine 批次44)")

    # 4) CPU 包不得含 CUDA 库 (双包拍板: GPU 包显式 --allow-cuda)
    sp = rt / "python" / "Lib" / "site-packages"
    if sp.is_dir() and not args.allow_cuda:
        nvidia = sorted(p.name for p in sp.glob("nvidia*") if p.is_dir())
        if nvidia:
            fails.append(f"CPU 包含 nvidia_* CUDA 库 ({', '.join(nvidia[:4])}) — "
                         "GPU 包请传 --allow-cuda")
        # Windows cu13x 轮子把 CUDA DLL 打进 torch/lib (无独立 nvidia_* 包,
        # 仅查 nvidia* 目录会漏检 — 批次 52 实测补丁)
        torch_lib = sp / "torch" / "lib"
        if torch_lib.is_dir():
            cuda_dlls = sorted(f.name for f in torch_lib.glob("cudart64_*.dll"))
            if cuda_dlls:
                fails.append(f"CPU 包含 CUDA torch (torch/lib/{cuda_dlls[0]} 等) — "
                             "GPU 包请传 --allow-cuda")

    # 5) 体积分布 + 总量
    total = dir_size_gb(rt)
    warn_gb = WARN_TOTAL_GB_GPU if args.allow_cuda else WARN_TOTAL_GB_CPU
    rows = sorted(
        ((d.name, dir_size_gb(d)) for d in rt.iterdir() if d.is_dir()),
        key=lambda x: -x[1])
    print(f"[体检] {rt}  总体积 {total:.2f}GB  "
          f"[{'GPU' if args.allow_cuda else 'CPU'} 包]")
    for name, gb in rows:
        print(f"  {name:14s} {gb:6.2f}GB")
    if total > warn_gb:
        warns.append(f"总体积 {total:.2f}GB 超告警线 {warn_gb}GB "
                     f"(基线: CPU 1.78GB / GPU 3.98GB)")

    # 6) configs preset 必须随包 (adr.core.config 按 REPO/configs/*.yaml 加载,
    #    缺失静默回落内置默认值 — v1.0.0 安装机日志实锤的打包缺口)
    conf = rt / "configs"
    if not conf.is_dir() or not any(conf.glob("*.yaml")):
        fails.append("configs/*.yaml 缺失 (训练 preset 全部回落内置默认值)")
    elif not (conf / "default.yaml").is_file():
        fails.append("configs/default.yaml 缺失 (基础 preset)")

    # 7) 多语言 G2P 包随包检查 (批次53: 日/韩/粤合成的 import 链)
    py = rt / "python" / "python.exe"
    if py.is_file():
        import subprocess
        probe = subprocess.run(
            [str(py), "-B", "-c",
             "import pyopenjtalk, jamo, ToJyutping, ko_pron"],
            capture_output=True, text=True, timeout=120)
        if probe.returncode != 0:
            fails.append(f"多语言 G2P 包缺失 (ja/ko/yue 合成将 400): "
                         f"{probe.stderr.strip().splitlines()[-1] if probe.stderr.strip() else probe.returncode}")

    # 8) 训练脚本随包 (批次71, 复盘§一: 双包漏拷 scripts/, 用户点训练即
    #    500「缺少训练脚本」— console.py 以子进程调 REPO/scripts/)
    for s in ("gsv_finetune.py", "train_gate.py",
              "smoke_train_opencpop.py", "rvc_train.py"):
        if not (rt / "scripts" / s).is_file():
            fails.append(f"训练脚本缺失: scripts/{s} (训练子进程按 REPO/scripts/ 调用)")

    # 9) ffmpeg/ffprobe 随包 (批次71 依赖自包含, 闭审计附录 A-1:
    #    GSV 训练切片与 uvr5 裸调 "ffmpeg" 只认 PATH — build_runtime Step6)
    for exe in ("ffmpeg.exe", "ffprobe.exe"):
        if not (rt / "bin" / exe).is_file():
            fails.append(f"bin/{exe} 缺失 (训练切片/音频编码/音频探测将失败)")

    # 10) VC++ redist 随包 (批次71: PBS Python 的 CRT 依赖)
    if not (rt / "redist" / "vc_redist.x64.exe").is_file():
        fails.append("redist/vc_redist.x64.exe 缺失 "
                     "(精简系统无 VC++ CRT 时装完 runtime 起不来)")

    # 11) nltk_data 随包 (批次74: g2p-en 的 cmudict + nltk PerceptronTagger,
    #    缺失时英文文本触发在线下载, 无外网/被墙机器 → LookupError → 英文合成挂;
    #    build_runtime Step4c 下载到 python/nltk_data, nltk.data.path 自动命中)
    nltk_dir = rt / "python" / "nltk_data"
    for res in ("corpora/cmudict", "taggers/averaged_perceptron_tagger_eng"):
        if not (nltk_dir / res).exists():
            fails.append(f"nltk_data 缺失: python/nltk_data/{res} (英文合成将失败)")
    if py.is_file() and not fails:
        import subprocess
        # 目录在还不够: 实跑 runtime python 确认 nltk 能解析到 (路径/损坏双保险)
        probe = subprocess.run(
            [str(py), "-B", "-c",
             "import nltk; nltk.data.find('corpora/cmudict'); "
             "nltk.data.find('taggers/averaged_perceptron_tagger_eng')"],
            capture_output=True, text=True, timeout=120)
        if probe.returncode != 0:
            fails.append(f"nltk_data 无法被 runtime python 解析 (英文合成将失败): "
                         f"{probe.stderr.strip().splitlines()[-1] if probe.stderr.strip() else probe.returncode}")

    # 12) ASR 入口链随包 (批次75/76: 只探 modelscope 会漏掉 funasr —
    #     tools/asr/fasterwhisper_asr.py 顶层 import funasr_asr → funasr，
    #     缺任一包训练 2/7 (ASR) 直接 ModuleNotFoundError。按真实入口整链验证)
    if py.is_file():
        import subprocess
        gsv = rt / GSV_ROOT
        # 首次 import modelscope/funasr/torch 在低配或磁盘繁忙时可能 >5 分钟
        # (1.3.2 cu126 打包实测偶发 300s 超时误杀), 放宽到 600s。
        probe = subprocess.run(
            [str(py), "-B", "-c",
             "import sys; sys.path[:0]=['.']; import modelscope, funasr; "
             "import tools.asr.fasterwhisper_asr"],
            cwd=str(gsv) if gsv.is_dir() else None,
            capture_output=True, text=True, timeout=600)
        if probe.returncode != 0:
            fails.append("ASR 入口链不可用 (训练 2/7 将直接失败; modelscope 缺失 / "
                         "funasr 缺失都会 ModuleNotFoundError): "
                         f"{probe.stderr.strip().splitlines()[-1] if probe.stderr.strip() else probe.returncode}")

    # 13) 字节码缓存卫生 (批次75: 用户装完看到一堆 __pycache__/*.pyc 临时文件)
    #     自有代码树出现即 FAIL (build_runtime Step8 负责清); site-packages 里
    #     pip 生成的只统计告警 — 纯缓存, 首次 import 会自行重建
    for tree in ("adr", "scripts", "third_party"):
        t = rt / tree
        if not t.is_dir():
            continue
        pc_dirs = [p for p in t.rglob("__pycache__") if p.is_dir()]
        if pc_dirs:
            fails.append(f"{tree}/ 残留 __pycache__ ×{len(pc_dirs)} "
                         "(构建未清理字节码缓存 — 安装包不该带临时文件)")
    try:
        pyc_total = sum(1 for _ in rt.rglob("*.pyc"))
    except OSError:
        pyc_total = 0
    if pyc_total:
        warns.append(f"runtime 残留 .pyc ×{pyc_total} (纯缓存, 首次 import 会重建; "
                     "build_runtime Step8 应已清理)")

    # 14) 源码树一致性 (build_installer.ps1 不把仓库源码同步进 runtime, runtime
    #     陈旧时旧代码会原样进安装包 — 1.3.2 三包曾整体漏掉最新修复。只对仓库
    #     build/ 下的真实构建产物校验, 测试用临时 runtime 跳过)
    if (rt.parent == (REPO / "build").resolve()
            and (REPO / "pyproject.toml").is_file()
            and (REPO / "desktop").is_dir()):
        drift = _source_drift(rt)
        if drift:
            fails.append("runtime 源码与仓库不一致 (打包前先同步/重建 runtime): "
                         + "; ".join(drift))

    # 15) runtime.manifest.json (M4-a): 存在则严格校验, 缺失降级告警 (兼容旧产物)
    mf = rt / "runtime.manifest.json"
    if not mf.is_file():
        warns.append("runtime.manifest.json 缺失 (M4-a 起构建应随包生成; 旧产物降级告警)")
    else:
        try:
            import json as _json
            mf_data = _json.loads(mf.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            fails.append(f"runtime.manifest.json 无法解析: {e}")
        else:
            try:
                mf_mod = _load_core_decl("manifest")
                mod_mod = _load_core_decl("modules")
                _m = re.search(r'^version\s*=\s*"([^"]+)"',
                               (REPO / "pyproject.toml").read_text(encoding="utf-8"),
                               re.MULTILINE)
                problems = mf_mod.validate_runtime_manifest(
                    mf_data,
                    expected_modules=mod_mod.required_module_ids(),
                    adr_version=_m.group(1) if _m else None,
                )
            except Exception as e:  # noqa: BLE001 - 清单校验自身异常也要暴露
                fails.append(f"runtime.manifest.json 校验失败: {e}")
            else:
                if problems:
                    fails.append("runtime.manifest.json 与模块清单不一致: "
                                 + "; ".join(problems[:6]))

    for w in warns:
        print(f"[WARN] {w}")
    for f in fails:
        print(f"[FAIL] {f}")
    if fails:
        print(f"\n体检不通过: {len(fails)} 项 FAIL")
        return 1
    print("\n体检通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
