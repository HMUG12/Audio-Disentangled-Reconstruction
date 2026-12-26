"""GSV 预训练资源引导下载 (批次44 便携 runtime)。

便携安装包不含大权重 (pretrained_models ~1.4GB / G2PWModel ~560MB),
首次预热时按需下载解压。三源取自 GSV 官方 install.ps1/install.sh:
XXXXRT/GPT-SoVITS-Pretrained (hf-mirror / HF / ModelScope)。

进度状态经 status() 暴露, 由 gsv_engine.stage_text() 组装成人读文案,
server stats 透传桌面壳 prewarm 页显示 (用户要求的下载提示)。
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

try:      # 批次83 (#15): 跨进程文件锁 (Windows 便携包主战场)
    import msvcrt
except ImportError:      # pragma: no cover - 非 Windows 平台
    msvcrt = None
try:
    import fcntl
except ImportError:      # pragma: no cover - Windows 无 fcntl
    fcntl = None

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
GSV_DIR = REPO_ROOT / "third_party" / "gpt_sovits"

_REPO = "XXXXRT/GPT-SoVITS-Pretrained"

# 源优先级: 环境变量 ADR_MODEL_SOURCE 显式指定优先, 默认国内镜像先行
# (hf-mirror 为 GSV 官方推荐的国内代理, 海外亦可达; ModelScope 兜底)
_SOURCE_ORDER = ["hfmirror", "hf", "modelscope"]


def _urls(fname: str) -> dict[str, str]:
    return {
        "hfmirror": f"https://hf-mirror.com/{_REPO}/resolve/main/{fname}",
        "hf": f"https://huggingface.co/{_REPO}/resolve/main/{fname}",
        "modelscope": f"https://www.modelscope.cn/models/{_REPO}/resolve/master/{fname}",
    }


# 与 GSV 官方 install.ps1 同款判据/同款解压目标:
# - pretrained_models.zip 解到 GPT_SoVITS/ (zip 根含 pretrained_models/)
#   就绪判据 pretrained_models/sv 目录存在
# - G2PWModel.zip 解到 GPT_SoVITS/text/ (zip 根含 G2PWModel/; 老包解出
#   G2PWModel_1.1 → 重命名)
# 批次83 (#15): sha256 取 HF 仓库 tree API 的 lfs.oid (三源同一份字节)。
# 只校验 Content-Length 挡不住 CDN 错误页/代理替换, 也挡不住大小一致的损坏。
_MANIFEST: list[dict] = [
    {
        "key": "pretrained",
        "label": "预训练底模",
        "zip_name": "pretrained_models.zip",
        "urls": _urls("pretrained_models.zip"),
        "extract_to": GSV_DIR / "GPT_SoVITS",
        "marker": GSV_DIR / "GPT_SoVITS" / "pretrained_models" / "sv",
        "sha256": "66274394318cbf134b78d0d5aeeccb73e96f5d43cf6876ac43560a972cb1f3fc",
    },
    {
        "key": "g2pw",
        "label": "中文拼音前端 (G2PW)",
        "zip_name": "G2PWModel.zip",
        "urls": _urls("G2PWModel.zip"),
        "extract_to": GSV_DIR / "GPT_SoVITS" / "text",
        "marker": GSV_DIR / "GPT_SoVITS" / "text" / "G2PWModel",
        "sha256": "46292be0374a49308069233cd5c147ae4c41806558e4781a2467a31a4d8099da",
    },
]

# ---------------------------------------------------------------------------
# 文件型模型 (ASR 链路): 首次预热一次下齐 + 逐文件 sha256 校验
# ---------------------------------------------------------------------------
# 训练链 2/7 ASR 需要 faster-whisper medium (非中文兜底) 与 FunASR
# Fun-ASR-Nano + fsmn-vad (中文主路径)。原实现是"第一次训练时现场下载",
# 一旦网络/代理抖动, 整条训练在 2/7 就失败, 用户还以为是模型坏了。
# 这里统一在首启预热阶段下齐并校验:
#   - 缺失 → 下载到 <file>.part, sha256 通过后原子改名
#   - 已存在 → 校验 sha256 (不信大小); 不合格删掉重下
#   - 校验结果按 (size, mtime_ns) 记到 <数据目录>/models_verified.json,
#     后续启动只比指纹, 不重复哈希 GB 级大文件
# 模型来源: hf-mirror / HF / ModelScope 三源 (与 zip 资源同策略)。
# sha256 取自本机已验证可用的模型文件 (训练跑通的同一份字节)。
_ASR_MANIFEST: list[dict] = [
    {
        "key": "whisper-medium",
        "label": "语音识别底模 (faster-whisper medium)",
        "dir": GSV_DIR / "tools" / "asr" / "models" / "faster-whisper-medium",
        "hf_cache": "models--Systran--faster-whisper-medium",
        "urls": {
            "hfmirror": "https://hf-mirror.com/Systran/faster-whisper-medium/resolve/main/{rel}",
            "hf": "https://huggingface.co/Systran/faster-whisper-medium/resolve/main/{rel}",
            "modelscope": "https://www.modelscope.cn/models/XXXXRT/faster-whisper/resolve/master/faster-whisper-medium/{rel}",
        },
        "files": {
            "config.json": "3622a2ddc41ec0e0fd4e68c13c6830f03b90c38d89aaad184de02c8c642cf807",
            "model.bin": "9b45e1009dcc4ab601eff815b61d80e60ce3fd8c74c1a14f4a282258286b51ae",
            "tokenizer.json": "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab",
            "vocabulary.txt": "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913",
        },
    },
    {
        "key": "fun-asr-nano",
        "label": "中文语音识别 (Fun-ASR-Nano)",
        "dir": GSV_DIR / "tools" / "asr" / "models" / "Fun-ASR-Nano-2512",
        "hf_cache": "models--FunAudioLLM--Fun-ASR-Nano-2512",
        "urls": {
            "hfmirror": "https://hf-mirror.com/FunAudioLLM/Fun-ASR-Nano-2512/resolve/main/{rel}",
            "hf": "https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/resolve/main/{rel}",
            "modelscope": "https://www.modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512/resolve/master/{rel}",
        },
        "files": {
            "config.yaml": "daed38ea6484f5650fb32cbd9069b9aa13880acaf2bcb1f0bf4be2712837917c",
            "configuration.json": "b64a3a55d35bcbe2cf4d31f2d3ef25a423d3ba2ebff203298c27fa055f3c7612",
            "model.pt": "55ae0d2fee369f0f11cce0795f6927934ad17cf11b278a7e56a51272074160bb",
            "multilingual.tiktoken": "747979631e813193436aabcff7c1c235d37de8097b71c563ec8b63b7a515c718",
            "Qwen3-0.6B/config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
            "Qwen3-0.6B/generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
            "Qwen3-0.6B/merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
            "Qwen3-0.6B/tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
            "Qwen3-0.6B/tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
            "Qwen3-0.6B/vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
        },
    },
    {
        "key": "fsmn-vad",
        "label": "语音端点检测 (fsmn-vad)",
        "dir": GSV_DIR / "tools" / "asr" / "models" / "fsmn-vad",
        "hf_cache": "models--funasr--fsmn-vad",
        "urls": {
            "hfmirror": "https://hf-mirror.com/funasr/fsmn-vad/resolve/main/{rel}",
            "hf": "https://huggingface.co/funasr/fsmn-vad/resolve/main/{rel}",
            "modelscope": "https://www.modelscope.cn/models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch/resolve/master/{rel}",
        },
        "files": {
            "am.mvn": "df189fd5f4352df84a0fd464eeab4e450a5e645665d6b38f13c832492261a739",
            "config.yaml": "486861ca26ddb79081663b6179cb204c6bfae71c52f04aafc48a9e9d8dde1e93",
            "configuration.json": "7bce8867e37d55c3dd8f672695ced18077a2be199ea529a5d432d5350fc0acba",
            "model.pt": "b3be75be477f0780277f3bae0fe489f48718f585f3a6e45d7dd1fbb1a4255fc5",
        },
    },
]

# 批次83 (#15): 双开壳 / 预热线程并发 ensure() 时的互斥等待上限。
# 另开进程正在下 1.4GB 权重时等它下完, 拿到锁后 marker 已存在则直接返回。
_LOCK_WAIT_SEC = 900.0

_STATE_LOCK = threading.Lock()
_STATE: dict = {
    "stage": "idle",       # idle / downloading / extracting / done / failed
    "key": "",
    "file": "",
    "downloaded": 0,
    "total": 0,
    "speed_bps": 0.0,      # 实时速度 (字节/秒), 供耗时预估展示
    "eta_sec": None,       # 预计剩余秒数 (None = 未知)
    "error": "",
}


def _set_state(**kw) -> None:
    with _STATE_LOCK:
        _STATE.update(kw)


def status() -> dict:
    """当前 bootstrap 进度快照 (线程安全)。"""
    with _STATE_LOCK:
        return dict(_STATE)


def pending() -> list[str]:
    """缺失资源的 key 列表 (不触发下载)。"""
    return [e["key"] for e in _MANIFEST if not e["marker"].exists()]


def _ordered_sources(urls: dict[str, str]) -> list[tuple[str, str]]:
    order = list(_SOURCE_ORDER)
    env = os.environ.get("ADR_MODEL_SOURCE", "").strip().lower()
    if env in urls:
        order = [env] + [s for s in order if s != env]
    return [(s, urls[s]) for s in order if s in urls]


# 无代理 opener: 代理环境变量指向未运行的本地代理 (死代理) 时, urllib 默认
# 走代理 → 连接被拒 → 三源全挂。每源下载失败后用无代理 opener 回退重试一次。
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _matches_entry(path: Path, entry: dict) -> bool:
    """残留 zip 是否可信: 清单登记了 sha256 就必须一致 (批次83 #15)。"""
    want = entry.get("sha256") or ""
    if not want:
        return True
    try:
        return _sha256_file(path) == want
    except OSError:
        return False


def _clear_parts(entry: dict) -> None:
    """清理该条目的下载残留 (批次83 #15: 临时名带 pid/uuid, 需按前缀扫)。"""
    d = entry["extract_to"]
    for p in d.glob(entry["zip_name"] + ".*.part"):
        p.unlink(missing_ok=True)
    (d / (entry["zip_name"] + ".part")).unlink(missing_ok=True)   # 固定续传名
    pdir = d / (entry["zip_name"] + ".parts")                      # 多线程分块目录
    if pdir.is_dir():
        shutil.rmtree(pdir, ignore_errors=True)


def _clear_legacy_parts(entry: dict) -> None:
    """只清旧版 pid/uuid 临时文件, 保留固定 `.part` 供断点续传 (批次95)。"""
    d = entry["extract_to"]
    for p in d.glob(entry["zip_name"] + ".*.part"):
        p.unlink(missing_ok=True)


def _rate_limit_mbps() -> float:
    """批次95: ADR_DOWNLOAD_RATE_MBPS — 下载限速 (MB/s); 0/非法 = 不限速。

    有效区间 0.1~1024, 与设置中心 / Rust 注入面一致 (低于 0.1 视为未配置,
    否则 1.4GB 权重会下到天荒地老)。
    """
    raw = os.environ.get("ADR_DOWNLOAD_RATE_MBPS", "").strip()
    try:
        v = float(raw)
    except ValueError:
        return 0.0
    return v if 0.1 <= v <= 1024 else 0.0


def _throttle_delay(done: int, elapsed: float, mbps: float) -> float:
    """限速补觉时长: 已写 ``done`` 字节 / 耗时 ``elapsed`` 秒, 还差几秒才合规。

    纯函数便于单测; ``mbps<=0`` 或参数异常 → 0 (不限速)。
    """
    if mbps <= 0 or done <= 0:
        return 0.0
    target = done / (mbps * 1024 * 1024)
    return max(0.0, target - elapsed)


def _resp_status(resp) -> int:
    """HTTP 状态码 (urllib 响应对象形态不一, 取不到按 200)。"""
    try:
        code = resp.getcode()
        if code:
            return int(code)
    except Exception:
        pass
    return int(getattr(resp, "status", 200) or 200)


def _resp_total(resp, resume_from: int) -> int:
    """完整文件大小: 206 用 Content-Range 的总量, 否则 offset + Content-Length。"""
    cr = resp.headers.get("Content-Range", "") if resp.headers else ""
    if "/" in cr:
        tail = cr.rsplit("/", 1)[-1].strip()
        if tail.isdigit():
            return int(tail)
    try:
        n = int(resp.headers.get("Content-Length", 0) or 0)
    except (TypeError, ValueError):
        n = 0
    return resume_from + n if n > 0 else 0


@contextlib.contextmanager
def _bootstrap_lock():
    """批次83 (#15): 进程级互斥 — 双开壳并发 ensure() 会互相覆盖同一 zip/解压目录。

    用锁文件而非进程内 threading.Lock: 两个便携包实例是不同进程。
    msvcrt.locking / fcntl.flock 都是非阻塞轮询, 超时后报可读错误。
    """
    GSV_DIR.mkdir(parents=True, exist_ok=True)
    fh = open(GSV_DIR / ".bootstrap.lock", "a+b")
    try:
        deadline = time.monotonic() + _LOCK_WAIT_SEC
        while True:
            try:
                fh.seek(0)
                if msvcrt is not None:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        "另一个 ADR 进程正在下载预训练资源, 等待超时; "
                        "请稍后重试或关闭其他 ADR 窗口") from None
                time.sleep(0.2)
        try:
            yield
        finally:
            try:
                fh.seek(0)
                if msvcrt is not None:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        fh.close()


def _download_threads() -> int:
    """多线程下载路数: settings.json 的 download.threads (1~16, 默认 4)。"""
    try:
        from adr.core import settings_store
        n = int(settings_store.get_settings()["download"]["threads"])
    except Exception:  # noqa: BLE001 - 设置读不到按默认 4 路
        n = 4
    return max(1, min(16, n))


def _download(url: str, dest: Path, sha256: str = "", no_proxy: bool = False) -> None:
    """单源下载 (多线程分段 + 断点续传 + 限速 + sha256 校验), 失败抛异常换源。

    委托 adr.core.downloader (纯标准库): 进度/速度/预计剩余写入 _STATE,
    供 gsv_engine.stage_text() 组装成人读文案; ``ADR_DOWNLOAD_RATE_MBPS``
    仍按聚合限速生效。sha256 不符会清理全部残留 (坏数据不可续传);
    网络中断/取消保留已完成的块, 下次 (换源/重启) 断点续传。
    """
    from adr.core.downloader import download as _dl

    def _on_progress(p: dict) -> None:
        _set_state(stage="downloading", file=dest.name,
                   downloaded=int(p.get("downloaded") or 0),
                   total=int(p.get("total") or 0),
                   speed_bps=p.get("speed_bps") or 0.0,
                   eta_sec=p.get("eta_sec"))

    _set_state(stage="downloading", file=dest.name, downloaded=0, total=0,
               speed_bps=0.0, eta_sec=None)
    _dl(url, dest, sha256=sha256, threads=_download_threads(),
        timeout=60, no_proxy=no_proxy, progress=_on_progress,
        throttle_mbps=_rate_limit_mbps())


def _remove_path(path: Path) -> None:
    """删除文件或目录 (目录递归, 不存在则忽略)。"""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


def _extract(entry: dict) -> None:
    """解压并原子落位 (批次126): 先解到同卷临时目录, 成功后逐项 rename 进目标。

    旧实现直接 ``extractall`` 进活目录: pretrained 的就绪 marker
    (``pretrained_models/sv``) 会在解压途中出现, 进程被打断后下次启动
    误判为完整模型树, 运行时报出难以定位的错误。现改为::

        <extract_to>/.extract-<zip_name>-<pid>/   ← 解压 + 老包改名都在这里
        成功后逐顶层项 os.replace 进 <extract_to>

    同一卷内 rename 是原子的, 所以 marker 只可能随整份载荷一起出现;
    解压中途失败/被杀时 finally 清掉临时目录, 目标的旧内容不被触碰。

    不引入 ``.complete`` 哨兵: 既有安装没有该文件, 加了会让老用户重下
    1.4GB; 原子 rename 本身就是完成信号。
    """
    extract_to = Path(entry["extract_to"])
    zip_path = extract_to / entry["zip_name"]
    _set_state(stage="extracting", file=zip_path.name)
    extract_to.mkdir(parents=True, exist_ok=True)
    tmp_dir = extract_to / f".extract-{entry['zip_name']}-{os.getpid()}"
    _remove_path(tmp_dir)          # 同 pid 残留 (pid 复用) 先清掉
    try:
        tmp_dir.mkdir(parents=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp_dir)
        # 老版 G2PW 包解出 G2PWModel_1.1 → 临时目录内先改名为标准目录名
        try:
            rel = Path(entry["marker"]).relative_to(extract_to)
        except ValueError:
            rel = None
        if rel is not None and not (tmp_dir / rel).exists():
            alt = tmp_dir / rel.parent / (rel.name + "_1.1")
            if alt.is_dir():
                alt.rename(tmp_dir / rel)
        # 逐顶层项落位: 同名旧目标先挪到 <name>.old-<pid> 备份, 移完再删备份
        for item in sorted(tmp_dir.iterdir()):
            dest = extract_to / item.name
            backup = extract_to / f"{item.name}.old-{os.getpid()}"
            if dest.exists() or dest.is_symlink():
                _remove_path(backup)
                os.replace(str(dest), str(backup))
            os.replace(str(item), str(dest))
            if backup.exists():
                _remove_path(backup)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if not entry["marker"].exists():
        raise RuntimeError(
            f"extract ok but marker missing: {entry['marker']}"
        )
    zip_path.unlink(missing_ok=True)


def _acquire(entry: dict) -> None:
    zip_path = entry["extract_to"] / entry["zip_name"]
    # 残留 zip (上次中断于解压前): sha256 与包结构都通过才复用
    # 批次83 (#15): 旧实现只看 zip 能否打开, 内容被替换/截断但结构合法的包
    # 会直接解压进运行时。
    if zip_path.exists():
        if _matches_entry(zip_path, entry):
            try:
                _extract(entry)
                return
            except (zipfile.BadZipFile, RuntimeError):
                zip_path.unlink(missing_ok=True)
        else:
            zip_path.unlink(missing_ok=True)

    last_err: Exception | None = None
    for source, url in _ordered_sources(entry["urls"]):
        _set_state(key=entry["key"])
        # 每源两段式: 默认 (继承系统/环境代理) → 失败且本机配了代理时绕代理重试
        attempts = [(False, url)]
        if urllib.request.getproxies():
            attempts.append((True, url))
        for no_proxy, u in attempts:
            try:
                _download(u, zip_path, sha256=entry.get("sha256") or "",
                          no_proxy=no_proxy)
                break
            except Exception as e:  # 换源/绕代理重试
                last_err = e
                # 批次95: 保留固定 .part 供断点续传; 只清旧版 pid/uuid 残片
                _clear_legacy_parts(entry)
                zip_path.unlink(missing_ok=True)
                if no_proxy:
                    continue
        else:
            continue
        try:
            _extract(entry)
            return
        except (zipfile.BadZipFile, RuntimeError) as e:
            last_err = e
            zip_path.unlink(missing_ok=True)
            continue
    raise RuntimeError(
        f"all sources failed for {entry['zip_name']}: {last_err} — "
        "请检查网络与代理 (需可达 hf-mirror.com / huggingface.co / modelscope.cn), "
        "修复后重启引擎重试")


def ensure() -> None:
    """确保全部预训练资源就位; 缺失则下载解压 (阻塞, 预热线程调用)。

    失败抛 RuntimeError, 状态置 failed — gsv_engine.prewarm 捕获后走
    既有 failed 阶段 (壳可重试, 重试会重新进入本函数续传)。

    批次83 (#15): 全程持进程级文件锁, 双开壳不会互相覆盖 .part/解压目录;
    拿到锁后重新判 marker (另一进程可能已下完)。
    """
    if not pending():
        _set_state(stage="done", error="", file="")
        return
    if not GSV_DIR.exists():
        raise RuntimeError(f"GSV source tree not found: {GSV_DIR}")
    try:
        with _bootstrap_lock():
            for entry in _MANIFEST:
                if entry["marker"].exists():
                    continue
                _acquire(entry)
        _set_state(stage="done", error="")
    except Exception as e:
        _set_state(stage="failed", error=str(e))
        raise


def cleanup_cache() -> None:
    """清理下载残留 .part (维护用)。"""
    for entry in _MANIFEST:
        # 批次66: .part 是文件, rmtree(ignore_errors) 会静默删不掉
        # 批次83 (#15): 临时名已带 pid/uuid, 兜底扫前缀 + 兼容旧固定名
        _clear_parts(entry)


# ---------------------------------------------------------------------------
# 文件型模型 (ASR) 预取与校验
# ---------------------------------------------------------------------------

def _hf_hub_cache() -> Path | None:
    """HF Hub 缓存根 (用于免重复下载地播种本地模型目录)。"""
    p = os.environ.get("HUGGINGFACE_HUB_CACHE", "").strip()
    if p:
        return Path(p)
    home = os.environ.get("HF_HOME", "").strip()
    if home:
        return Path(home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _verified_path() -> Path:
    """校验指纹文件 (数据目录内, 与运行时数据同生命周期)。"""
    try:
        from adr.core.config import adr_data_dir
        base = Path(adr_data_dir())
    except Exception:  # noqa: BLE001 - 数据目录不可推导时退回 GSV 目录
        base = GSV_DIR
    return base / "models_verified.json"


def _load_verified() -> dict:
    try:
        return json.loads(_verified_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_verified(data: dict) -> None:
    """原子写指纹文件 (失败不影响功能, 只意味着下次多算一遍哈希)。"""
    p = _verified_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".part")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        pass


def _file_matches(path: Path, sha256: str) -> bool:
    try:
        return _sha256_file(path) == sha256
    except OSError:
        return False


def _seed_from_hf_cache(entry: dict) -> dict:
    """本地目录缺文件时, 从 HF 缓存快照播种 (免重复下载), 哈希通过才落地。

    返回已落位文件的指纹 {rel: [size, mtime_ns]}; 快照不可用返回空 dict。
    """
    cache = _hf_hub_cache()
    if cache is None:
        return {}
    snaps = cache / entry["hf_cache"] / "snapshots"
    if not snaps.is_dir():
        return {}
    got: dict = {}
    try:
        candidates = [d for d in snaps.iterdir() if d.is_dir()]
    except OSError:
        return {}
    for snap in candidates:
        if not all((snap / rel).is_file() for rel in entry["files"]):
            continue
        # 先整套校验, 任何一项不符就换下一个快照 (避免把坏快照播种进来)
        if not all(_file_matches(snap / rel, sha) for rel, sha in entry["files"].items()):
            continue
        target = Path(entry["dir"])
        target.mkdir(parents=True, exist_ok=True)
        for rel in entry["files"]:
            src, dst = snap / rel, target / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src, dst)          # 同卷硬链接, 零拷贝
            except OSError:
                shutil.copyfile(src, dst)  # 跨卷/不支持链接 → 复制
            st = dst.stat()
            got[rel] = [st.st_size, st.st_mtime_ns]
        return got
    return {}


def _download_file(entry: dict, rel: str, sha256: str) -> Path:
    """单文件下载 (多源 + 绕死代理重试 + sha256 校验)。"""
    dest = Path(entry["dir"]) / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for _source, pattern in _ordered_sources(entry["urls"]):
        url = pattern.format(rel=rel.replace(os.sep, "/"))
        attempts = [(False, url)]
        if urllib.request.getproxies():
            attempts.append((True, url))
        for no_proxy, u in attempts:
            try:
                _download(u, dest, sha256=sha256, no_proxy=no_proxy)
                return dest
            except Exception as e:  # noqa: BLE001 - 换源/绕代理重试
                last_err = e
    raise RuntimeError(f"{rel}: {last_err}")


def _ensure_asr_entry(entry: dict, verified: dict) -> bool:
    """确保单个文件型模型就位且校验通过。返回 True=就绪。"""
    target = Path(entry["dir"])
    fp = dict(verified.get(entry["key"]) or {})
    missing: list[str] = []
    for rel, sha in entry["files"].items():
        p = target / rel
        if p.is_file():
            st = p.stat()
            rec = fp.get(rel)
            if rec and rec[0] == st.st_size and rec[1] == st.st_mtime_ns:
                continue  # 上次已校验且文件未变
            if _file_matches(p, sha):
                fp[rel] = [st.st_size, st.st_mtime_ns]
                continue
            # 内容不符: 删除后重下 (截断/替换/介质损坏)
            print(f"[model] 校验不通过, 重新下载: {entry['key']}/{rel}", flush=True)
            p.unlink(missing_ok=True)
        missing.append(rel)
    if missing:
        # 整目录缺失时优先从 HF 缓存播种; 只补播种后仍缺的文件
        seeded = _seed_from_hf_cache(entry) if len(missing) == len(entry["files"]) else {}
        if seeded:
            fp.update(seeded)
            missing = [r for r in missing if r not in seeded]
        for rel in missing:
            _set_state(key=entry["key"], stage="downloading", file=rel,
                       downloaded=0, total=0)
            _download_file(entry, rel, entry["files"][rel])
            st = (target / rel).stat()
            fp[rel] = [st.st_size, st.st_mtime_ns]
    verified[entry["key"]] = fp
    _save_verified(verified)
    return all((target / rel).is_file() for rel in entry["files"])


def asr_pending() -> list[str]:
    """缺失的 ASR 模型 key (只看文件是否存在, 不算哈希 — 供预热阶段提示)。"""
    return [
        e["key"] for e in _ASR_MANIFEST
        if not all((Path(e["dir"]) / rel).is_file() for rel in e["files"])
    ]


def ready_counts() -> tuple[int, int]:
    """(已就绪模型组, 总组数): 控制台概览用, 只查存在性不读大文件。"""
    groups = [e["marker"].exists() for e in _MANIFEST]
    groups += [
        all((Path(e["dir"]) / rel).is_file() for rel in e["files"])
        for e in _ASR_MANIFEST
    ]
    return sum(1 for g in groups if g), len(groups)


def asr_needs_work() -> bool:
    """是否需要跑一次预取/校验 (廉价判据: 文件缺失或指纹过期, 不读大文件)。"""
    try:
        verified = _load_verified()
    except Exception:  # noqa: BLE001
        verified = {}
    for e in _ASR_MANIFEST:
        fp = verified.get(e["key"]) or {}
        for rel in e["files"]:
            p = Path(e["dir"]) / rel
            if not p.is_file():
                return True
            try:
                st = p.stat()
            except OSError:
                return True
            rec = fp.get(rel)
            if not (rec and rec[0] == st.st_size and rec[1] == st.st_mtime_ns):
                return True
    return False


def ensure_asr_models() -> list[str]:
    """确保 ASR 模型全部就位并完成哈希校验。返回失败项 (空=全部就绪)。

    不抛异常: ASR 只服务训练链, 失败不应拖垮 TTS 预热 — 调用方记日志,
    用户在训练时仍会走一次现场下载 (fasterwhisper_asr / funasr_asr 原逻辑)。
    """
    failed: list[str] = []
    try:
        with _bootstrap_lock():
            verified = _load_verified()
            for entry in _ASR_MANIFEST:
                try:
                    _set_state(key=entry["key"], stage="verifying", file=entry["label"])
                    if not _ensure_asr_entry(entry, verified):
                        failed.append(entry["key"])
                except Exception as e:  # noqa: BLE001
                    print(f"[model] {entry['key']} 预取失败: {e}", flush=True)
                    failed.append(entry["key"])
            _set_state(stage="done" if not failed else "failed",
                       error="" if not failed else f"ASR 模型未就绪: {', '.join(failed)}")
    except Exception as e:  # noqa: BLE001 - 锁超时等
        print(f"[model] ASR 模型预取中止: {e}", flush=True)
        failed = [e2["key"] for e2 in _ASR_MANIFEST]
    return failed
