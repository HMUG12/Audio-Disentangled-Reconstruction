"""预训练模型 Hub (下载/缓存/版本管理)。

设计借鉴:
- Hugging Face transformers: snapshot_download
- GPT-SoVITS: tools/download_pretrained.py
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from adr.core import get_logger
from adr.core.config import adr_data_dir


@dataclass
class PretrainedInfo:
    """预训练模型元信息。"""
    name: str
    category: str          # backbone / vocoder / content_encoder / ...
    url: str               # 下载 URL
    filename: str          # 保存文件名
    sha256: Optional[str] = None
    size_mb: float = 0.0
    description: str = ""
    version: str = "1.0.0"


def download_urls(info: PretrainedInfo) -> list[str]:
    """下载源顺序: 国内镜像 hf-mirror 优先, 官方源兜底 (失败自动切换)。"""
    urls: list[str] = []
    if "//huggingface.co/" in info.url:
        urls.append(info.url.replace("//huggingface.co/", "//hf-mirror.com/", 1))
    if info.url not in urls:
        urls.append(info.url)
    return urls


# ADR 框架支持的预训练模型清单
PRETRAINED_REGISTRY: dict[str, PretrainedInfo] = {
    # BigVGAN 声码器
    "bigvgan_22khz_80band": PretrainedInfo(
        name="bigvgan_22khz_80band",
        category="vocoder",
        url="https://huggingface.co/nvidia/bigvgan_22khz_80band/resolve/main/bigvgan_generator.pt",
        filename="bigvgan_22khz_80band.pt",
        sha256="88a217b20d46f1607f1f7c298673d73ce0f20443ccc1e90b3cc9b776c6144f05",  # 批次66: 探针P13 补全校验
        size_mb=420.0,
        description="NVIDIA BigVGAN 22kHz 80-band (default vocoder)",
        version="1.0.0",
    ),
    "bigvgan_24khz_100band": PretrainedInfo(
        name="bigvgan_24khz_100band",
        category="vocoder",
        url="https://huggingface.co/nvidia/bigvgan_24khz_100band/resolve/main/bigvgan_generator.pt",
        filename="bigvgan_24khz_100band.pt",
        sha256="89ea59f0e3d83f87bf80ffa4dde3a5c32a5279ee465d90dbd31c0da80878ce99",  # 批次66
        size_mb=450.0,
        description="NVIDIA BigVGAN 24kHz 100-band (high quality)",
        version="1.0.0",
    ),
    # WavLM
    "wavlm_base": PretrainedInfo(
        name="wavlm_base",
        category="content_encoder",
        url="https://huggingface.co/microsoft/wavlm-base/resolve/main/pytorch_model.bin",
        filename="wavlm_base.pt",
        sha256="b41ab60fdcdc113ff164212c72b371dcd420a5773ca1f6c8f54d6809225ce072",  # 批次66
        size_mb=380.0,
        description="Microsoft WavLM-Base (content features)",
        version="1.0.0",
    ),
}


class PretrainedHub:
    """预训练模型管理。"""

    def __init__(self, cache_dir: Optional[Path] = None):
        self.cache_dir = Path(cache_dir or os.path.expanduser("~/.cache/adr/pretrained"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.log = get_logger("adr.models.hub")

    def list(self) -> list[PretrainedInfo]:
        """列出所有可用预训练模型。"""
        return list(PRETRAINED_REGISTRY.values())

    def is_downloaded(self, name: str) -> bool:
        """检查模型是否已下载。"""
        if name not in PRETRAINED_REGISTRY:
            return False
        info = PRETRAINED_REGISTRY[name]
        path = self.cache_dir / info.filename
        return path.exists() and path.stat().st_size > 1024  # 至少 1KB

    def get_path(self, name: str) -> Path:
        """获取本地路径 (不存在则报错)。"""
        if name not in PRETRAINED_REGISTRY:
            raise ValueError(f"Unknown pretrained model: {name}")
        info = PRETRAINED_REGISTRY[name]
        path = self.cache_dir / info.filename
        if not path.exists():
            raise FileNotFoundError(
                f"Pretrained not found: {name}\n"
                f"Expected at: {path}\n"
                f"Run: adr model download {name}"
            )
        return path

    def download(
        self,
        name: str,
        force: bool = False,
        progress: bool = True,
    ) -> Path:
        """下载预训练模型。"""
        if name not in PRETRAINED_REGISTRY:
            raise ValueError(
                f"Unknown pretrained: {name}. "
                f"Available: {list(PRETRAINED_REGISTRY.keys())}"
            )

        info = PRETRAINED_REGISTRY[name]
        target = self.cache_dir / info.filename

        if target.exists() and not force:
            self.log.info(f"  ✓ {name} already downloaded at {target}")
            return target

        self.log.info(f"Downloading {name} from {info.url}")
        self.log.info(f"  Size: ~{info.size_mb:.0f} MB")
        self.log.info(f"  To:   {target}")

        # 内置多线程分段 + 断点续传下载器 (adr/core/downloader.py):
        # 线程数取全局设置 download.threads (1~16, 默认 4); 进度行含
        # 百分比 / 速度 / 预计剩余时间, 控制台按正则解析展示。
        from adr.core import settings_store
        from adr.core.downloader import DownloadCancelled
        from adr.core.downloader import download as _dl_download, progress_line

        try:
            threads = int(settings_store.get_settings()["download"]["threads"])
        except Exception:  # noqa: BLE001 - 设置读不到按默认 4 路
            threads = 4
        state = {"last": 0.0}

        def _on_progress(p: dict) -> None:
            if not progress:
                return
            now = time.monotonic()
            if now - state["last"] < 0.5 and (p.get("percent") or 0) < 100:
                return
            state["last"] = now
            total = p.get("total") or int(info.size_mb * (1 << 20))
            print(progress_line(p.get("percent"), p.get("downloaded", 0),
                                total, p.get("speed_bps"), p.get("eta_sec")),
                  flush=True)

        last_err: Optional[Exception] = None
        for i, url in enumerate(download_urls(info)):
            if i:
                self.log.info(f"  ↻ 改用备用源重试: {url}")
            try:
                _dl_download(url, target, sha256=info.sha256 or "",
                             threads=threads, progress=_on_progress)
                last_err = None
                break
            except DownloadCancelled:
                raise
            except Exception as e:  # noqa: BLE001 - 记录后切换下一个源
                last_err = e
                self.log.info(f"  ! 源下载失败: {e}")
        if last_err is not None:
            raise RuntimeError(f"Download failed: {last_err}") from last_err

        self.log.info(f"  ✓ Downloaded {name} ({target.stat().st_size // 1024 // 1024} MB)")
        return target

    def search_paths(self) -> list[Path]:
        """本地权重搜索路径 (批次26: 数据目录统一从 adr_data_dir 推导)。"""
        return [
            self.cache_dir,
            adr_data_dir() / "bigvgan",
            adr_data_dir() / "wavlm",
        ]

    def search_local(self) -> list[tuple[str, Path]]:
        """扫描本地已有的预训练权重 (不限于 ADR 注册的)。

        用于发现用户已下载但 ADR 未注册的权重。
        """
        results = []
        for base in self.search_paths():
            if not base.exists():
                continue
            for pt_file in base.rglob("*.pt"):
                if pt_file.stat().st_size > 1024 * 1024:  # > 1MB
                    results.append((pt_file.stem, pt_file))
        return results

    def __repr__(self) -> str:
        return f"PretrainedHub(cache={self.cache_dir})"


def get_hub() -> PretrainedHub:
    """获取全局 Hub (单例)。"""
    if not hasattr(get_hub, "_cache"):
        get_hub._cache = PretrainedHub()
    return get_hub._cache
