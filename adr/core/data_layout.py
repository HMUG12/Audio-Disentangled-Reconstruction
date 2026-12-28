"""数据目录布局与旧数据识别 (M4-a / v1.3.2-plan.md §2.4)。

新布局 (默认在用户数据目录 ``adr_data_dir()`` 下):
    <data>/models/<model-id>/          模型 (由 catalog 声明)
    <data>/components/<id>/<version>/  积木 (GPU 加速 / 功能 / 插件)

M4-a 只做**只读识别** (不移动/不删除用户数据): 旧位置 (third_party/gpt_sovits
下的底模与 ASR 模型、旧 GPU runtime 树) 若已就绪, 登记为 legacy, 供后续
M4-b/M4-c 复用登记与迁移, 避免重复下载。纯路径判断, 不读取大文件。
"""
from __future__ import annotations

from pathlib import Path

MODELS_DIRNAME = "models"
COMPONENTS_DIRNAME = "components"

# (模型 id, 旧位置 (相对仓库/runtime 根), 就绪 marker; marker 为空 = 目录存在即就绪)
LEGACY_MODELS: tuple[tuple[str, str, str], ...] = (
    ("gsv-pretrained",
     "third_party/gpt_sovits/GPT_SoVITS/pretrained_models", "sv"),
    ("g2pw",
     "third_party/gpt_sovits/GPT_SoVITS/text/G2PWModel", ""),
    ("asr-whisper-medium",
     "third_party/gpt_sovits/tools/asr/models/faster-whisper-medium", "model.bin"),
    ("asr-fun-asr-nano",
     "third_party/gpt_sovits/tools/asr/models/Fun-ASR-Nano-2512", "model.pt"),
    ("asr-fsmn-vad",
     "third_party/gpt_sovits/tools/asr/models/fsmn-vad", "model.pt"),
)
# 旧 GPU runtime 构建产物目录 (相对仓库根); 安装目录自身 (BUILD_VARIANT.txt) 也算
LEGACY_GPU_DIRS: tuple[str, ...] = (
    "build/runtime-gpu",
    "build/runtime-gpu-cu126",
    "build/runtime-gpu-cu128",
)


def layout_paths(base: str | Path | None = None) -> dict[str, Path]:
    """数据目录下的 models/ 与 components/ 路径 (不创建目录)。"""
    if base is None:
        from adr.core.config import adr_data_dir
        base = adr_data_dir()
    root = Path(base)
    return {
        "root": root,
        "models": root / MODELS_DIRNAME,
        "components": root / COMPONENTS_DIRNAME,
    }


def ensure_layout(base: str | Path | None = None) -> dict[str, Path]:
    """创建 models/ 与 components/ (幂等)。"""
    paths = layout_paths(base)
    paths["models"].mkdir(parents=True, exist_ok=True)
    paths["components"].mkdir(parents=True, exist_ok=True)
    return paths


def model_dir(model_id: str, base: str | Path | None = None) -> Path:
    return layout_paths(base)["models"] / model_id


def component_dir(item_id: str, version: str, base: str | Path | None = None) -> Path:
    return layout_paths(base)["components"] / item_id / version


def _ready(path: Path, marker: str) -> bool:
    if not path.is_dir():
        return False
    return (path / marker).exists() if marker else True


def _gpu_id_from_variant_tree(path: Path) -> str | None:
    """旧 GPU 树 → 积木 id (gpu-cu130 / gpu-cu126); 非 GPU 或不存在返回 None。"""
    vf = path / "BUILD_VARIANT.txt"
    if not vf.is_file():
        return None
    try:
        tag = vf.read_text(encoding="utf-8", errors="replace").strip().lower()
    except OSError:
        return None
    if not tag.startswith("gpu"):
        return None
    channel = ""
    cf = path / "CUDA_CHANNEL.txt"
    if cf.is_file():
        try:
            channel = cf.read_text(encoding="utf-8", errors="replace").strip().lower()
        except OSError:
            channel = ""
    if not channel:
        channel = "cu126" if "cu126" in tag else "cu130"
    return f"gpu-{channel}"


def scan_legacy(
    repo_root: str | Path | None = None,
    data_dir: str | Path | None = None,
) -> list[dict]:
    """扫描新布局与旧位置的模型/加速积木就绪情况 (只读)。

    返回记录列表, 每项: kind (model|accelerator), id, state
    (ready|legacy|missing), source (data-dir|legacy|legacy-gpu-tree|none), path。
    """
    repo = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    try:
        paths = layout_paths(data_dir)
    except Exception:  # noqa: BLE001 - 数据目录无法推导时按缺失处理
        paths = layout_paths(Path("."))
    out: list[dict] = []

    for mid, rel, marker in LEGACY_MODELS:
        new = paths["models"] / mid
        legacy = repo / rel
        if _ready(new, marker):
            out.append({"kind": "model", "id": mid, "state": "ready",
                        "source": "data-dir", "path": str(new)})
        elif _ready(legacy, marker):
            out.append({"kind": "model", "id": mid, "state": "legacy",
                        "source": "legacy", "path": str(legacy)})
        else:
            out.append({"kind": "model", "id": mid, "state": "missing",
                        "source": "none", "path": ""})

    comp = paths["components"]
    seen_gpu: set[str] = set()
    if comp.is_dir():
        for d in sorted(comp.iterdir()):
            if d.is_dir() and d.name.startswith("gpu-"):
                seen_gpu.add(d.name)
                out.append({"kind": "accelerator", "id": d.name, "state": "ready",
                            "source": "data-dir", "path": str(d)})
    candidates = [repo] + [repo / rel for rel in LEGACY_GPU_DIRS]
    for cand in candidates:
        gid = _gpu_id_from_variant_tree(cand)
        if gid and gid not in seen_gpu:
            seen_gpu.add(gid)
            out.append({"kind": "accelerator", "id": gid, "state": "legacy",
                        "source": "legacy-gpu-tree", "path": str(cand)})
    return out
