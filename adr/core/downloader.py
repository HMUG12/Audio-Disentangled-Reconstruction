"""内置多线程分段下载器 (断点续传 + 速度/剩余时间估算)。

两处共用:
- adr/models/hub.py         设置页「模型管理」的预训练模型下载
- adr/models/gsv_bootstrap.py 启动预热的预训练资源 / ASR 模型下载

策略:
- 源支持 Range 且能拿到总大小 → 按固定块 (8MB) 多线程并行下载, 每块写
  ``<dest>.parts/b<start>_<end>.bin`` (先写 .tmp 再原子改名); 完整块文件
  存在即跳过 → 天然断点续传 (取消/断网/重启后接着下)。若旧版遗留了
  ``<dest>.part``, 其前缀字节直接复用, 只补下剩余范围。
- 全部到齐后顺序拼装到临时文件, 边拼边算 sha256, 校验通过才 os.replace
  到目标路径; 哈希不符说明内容被换/损坏, 清掉全部残留 (坏块不可续传)。
- 源不支持 Range / 拿不到总大小 → 退回单流下载: 固定 ``<dest>.part``
  作续传位, 带 Range 续传; 源忽略 Range (返回 200) 则从头下。
- 纯标准库实现; ``throttle_mbps`` 为聚合限速 (MB/s, 0 = 不限)。
"""
from __future__ import annotations

# 以文件路径直接启动 (控制台下载 worker) 时 sys.path[0] 是 adr/core, 会遮蔽
# 标准库 (adr/core/logging.py 顶替 logging): 须在任何标准库导入前摘掉本目录。
if __name__ == "__main__":
    import sys as _sys
    from pathlib import Path as _Path
    _here = _Path(__file__).resolve().parent
    _sys.path[:] = [p for p in _sys.path
                    if _Path(p or ".").resolve() != _here]
    del _sys, _Path, _here

import hashlib
import os
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from typing import Callable, Optional

BLOCK_BYTES = 8 << 20          # 每个分块 8MB
_CHUNK = 1 << 20               # 读缓冲 1MB
_MAX_RETRIES = 3               # 单块网络重试次数
_UA = "adr-downloader/1.0"

ProgressFn = Optional[Callable[[dict], None]]

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
# 环境变量里的 HTTP(S)_PROXY 指向没开的代理端口时, 自动回退直连 (置位后全程直连)
_DIRECT_ONLY = False


def _proxy_refused(e: BaseException) -> bool:
    """异常是否为『环境代理连接被拒』(代理端口没监听)。"""
    if not isinstance(e, urllib.error.URLError):
        return False
    r = e.reason
    if isinstance(r, ConnectionRefusedError):
        return True
    return isinstance(r, OSError) and getattr(r, "winerror", None) == 10061


class DownloadCancelled(Exception):
    """调用方通过 cancel 事件主动取消。"""


def fmt_eta(sec) -> str:
    """秒 → mm:ss / h:mm:ss; 未知返回 --:--。"""
    if sec is None:
        return "--:--"
    try:
        sec = max(0, int(round(float(sec))))
    except (TypeError, ValueError):
        return "--:--"
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def progress_line(pct, downloaded: int, total: int, speed_bps, eta_sec) -> str:
    """人读 + 可解析的一行进度 (含 NN.N% / MB/s / ETA mm:ss)。"""
    mb_done = downloaded / (1 << 20)
    mb_total = total / (1 << 20) if total else 0.0
    spd = (speed_bps or 0) / (1 << 20)
    p = f"{pct:.1f}%" if pct is not None else "0.0%"
    return (f"[dl] {p} {mb_done:.1f}/{mb_total:.1f} MB "
            f"{spd:.2f} MB/s ETA {fmt_eta(eta_sec)}")


class _Reporter:
    """下载进度节流 + 滚动窗口速度 + 剩余时间估算 (线程安全)。"""

    def __init__(self, total: int, initial_done: int = 0,
                 progress: ProgressFn = None, throttle_mbps: float = 0.0):
        self.total = max(0, int(total or 0))
        self.progress = progress
        self.throttle_mbps = throttle_mbps
        self.t0 = time.monotonic()
        self.initial_done = initial_done
        self.done = initial_done
        self._lock = threading.Lock()
        self._samples: deque[tuple[float, int]] = deque()
        self._last_emit = 0.0
        self._last_speed = 0.0

    def add(self, n: int) -> None:
        with self._lock:
            self.done += n
            self._emit_locked(force=False)

    def set(self, done: int) -> None:
        with self._lock:
            self.done = done
            self._emit_locked(force=False)

    def throttle_delay(self) -> float:
        """聚合限速: 按本次新增字节计算应补的睡眠秒数。"""
        mbps = self.throttle_mbps
        if mbps <= 0:
            return 0.0
        with self._lock:
            new_bytes = self.done - self.initial_done
        if new_bytes <= 0:
            return 0.0
        elapsed = time.monotonic() - self.t0
        target = new_bytes / (mbps * (1 << 20))
        return max(0.0, target - elapsed)

    def speed_and_eta_locked(self) -> tuple[float, Optional[float]]:
        now = time.monotonic()
        self._samples.append((now, self.done))
        cutoff = now - 4.0
        while len(self._samples) > 2 and self._samples[0][0] < cutoff:
            self._samples.popleft()
        t_old, d_old = self._samples[0]
        dt = now - t_old
        if dt >= 0.2:
            self._last_speed = max(0.0, (self.done - d_old) / dt)
        spd = self._last_speed
        eta = None
        if self.total > 0 and spd > 0:
            eta = max(0.0, (self.total - self.done) / spd)
        return spd, eta

    def _emit_locked(self, force: bool) -> None:
        now = time.monotonic()
        if not force and now - self._last_emit < 0.25:
            return
        self._last_emit = now
        spd, eta = self.speed_and_eta_locked()
        if self.progress is None:
            return
        payload = {
            "downloaded": self.done,
            "total": self.total,
            "speed_bps": spd,
            "eta_sec": eta,
            "percent": (round(self.done * 100.0 / self.total, 1)
                        if self.total > 0 else None),
        }
        try:
            self.progress(payload)
        except Exception:  # noqa: BLE001 - 进度回调异常不影响下载
            pass

    def finish(self) -> None:
        with self._lock:
            if self.total > 0:
                self.done = self.total
            self._emit_locked(force=True)


def _open(url: str, headers: dict, timeout: float, no_proxy: bool):
    global _DIRECT_ONLY
    req = urllib.request.Request(url, headers=headers)
    if no_proxy or _DIRECT_ONLY:
        return _NO_PROXY_OPENER.open(req, timeout=timeout)
    try:
        # 走模块级 urlopen: 单测可 monkeypatch urllib.request.urlopen 注入假响应
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.URLError as e:
        if not _proxy_refused(e):
            raise
        # 环境代理端口没开 (如残留的失效代理设置): 自动改直连, 之后不再走代理
        # (复用原 req 会因 urllib 已把它改写成指向代理地址而再次连到代理)
        resp = _NO_PROXY_OPENER.open(
            urllib.request.Request(url, headers=headers), timeout=timeout)
        _DIRECT_ONLY = True
        return resp


def _status(resp) -> int:
    try:
        code = resp.getcode()
        if code:
            return int(code)
    except Exception:  # noqa: BLE001
        pass
    return int(getattr(resp, "status", 200) or 200)


def _resp_total(resp, resume_from: int) -> int:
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


def _probe(url: str, headers: dict, timeout: float,
           no_proxy: bool) -> tuple[int, bool]:
    """探测 (总大小, 是否支持 Range)。任何异常都按 不支持 Range 处理。"""
    h = {"User-Agent": _UA}
    h.update(headers or {})
    h["Range"] = "bytes=0-0"
    try:
        with _open(url, h, timeout, no_proxy) as resp:
            st = _status(resp)
            cr = resp.headers.get("Content-Range", "")
            total = 0
            if "/" in cr:
                tail = cr.rsplit("/", 1)[-1].strip()
                if tail.isdigit():
                    total = int(tail)
            if st == 206 and total > 0:
                return total, True
            cl = resp.headers.get("Content-Length", "")
            if cl.isdigit() and int(cl) > 0:
                return int(cl), False
            return 0, False
    except Exception:  # noqa: BLE001
        return 0, False


def _check_cancel(cancel: Optional[threading.Event]) -> None:
    if cancel is not None and cancel.is_set():
        raise DownloadCancelled("download cancelled")


def _download_single(url: str, dest: Path, sha256: str, headers: dict,
                     timeout: float, no_proxy: bool, progress: ProgressFn,
                     throttle_mbps: float, cancel: Optional[threading.Event],
                     fallback_total: int = 0) -> None:
    """单流下载 (源不支持 Range 或总大小未知时的退路), 支持文件级续传。"""
    part = dest.with_name(dest.name + ".part")
    resume_from = part.stat().st_size if part.exists() else 0
    while True:
        h = {"User-Agent": _UA}
        h.update(headers or {})
        if resume_from:
            h["Range"] = f"bytes={resume_from}-"
        try:
            resp = _open(url, h, timeout, no_proxy)
            break
        except urllib.error.HTTPError as e:
            if e.code == 416 and resume_from:
                part.unlink(missing_ok=True)
                resume_from = 0
                continue
            raise
    with resp:
        st = _status(resp)
        if resume_from and st != 206:
            resume_from = 0          # 源忽略 Range (200) → 从头下
        total = _resp_total(resp, resume_from) or fallback_total
        digest = hashlib.sha256()
        if resume_from:
            with open(part, "rb") as f:
                for chunk in iter(lambda: f.read(_CHUNK), b""):
                    digest.update(chunk)
        done = resume_from
        rep = _Reporter(total, initial_done=resume_from,
                        progress=progress, throttle_mbps=throttle_mbps)
        rep.done = done
        rep.set(done)
        try:
            with open(part, "ab" if resume_from else "wb") as f:
                while True:
                    _check_cancel(cancel)
                    chunk = resp.read(_CHUNK)
                    if not chunk:
                        break
                    f.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    rep.add(len(chunk))
                    if throttle_mbps > 0:
                        delay = rep.throttle_delay()
                        if delay > 0:
                            time.sleep(min(delay, 1.0))
        except DownloadCancelled:
            raise
        if total > 0 and done != total:
            raise RuntimeError(
                f"truncated download: expected {total}, got {done}")
        if not sha256 and total <= 0:
            part.unlink(missing_ok=True)
            raise RuntimeError(
                "Unverifiable download: no sha256 and no Content-Length")
        if sha256:
            got = digest.hexdigest()
            if got != sha256:
                part.unlink(missing_ok=True)
                raise RuntimeError(
                    f"sha256 mismatch: expected {sha256}, got {got} "
                    "(源返回内容被替换或损坏)")
        os.replace(str(part), str(dest))
        rep.finish()


def _block_file(pdir: Path, start: int, end: int) -> Path:
    return pdir / f"b{start}_{end}.bin"


def _fetch_block(url: str, start: int, end: int, target: Path, headers: dict,
                 timeout: float, no_proxy: bool,
                 cancel: Optional[threading.Event], rep: _Reporter) -> None:
    """下载一个分块 [start, end] 到 target (先 .tmp 后改名), 失败重试。"""
    want = end - start + 1
    tmp = target.with_name(target.name + ".tmp")
    last_err: Exception | None = None
    for attempt in range(1, _MAX_RETRIES + 1):
        _check_cancel(cancel)
        got = 0
        try:
            h = {"User-Agent": _UA, "Range": f"bytes={start}-{end}"}
            h.update(headers or {})
            with _open(url, h, timeout, no_proxy) as resp:
                st = _status(resp)
                if st != 206:
                    raise RuntimeError(
                        f"server ignored Range (HTTP {st})")
                with open(tmp, "wb") as f:
                    while got < want:
                        _check_cancel(cancel)
                        chunk = resp.read(min(_CHUNK, want - got))
                        if not chunk:
                            break
                        f.write(chunk)
                        got += len(chunk)
                        rep.add(len(chunk))
                        if rep.throttle_mbps > 0:
                            delay = rep.throttle_delay()
                            if delay > 0:
                                time.sleep(min(delay, 1.0))
            if got != want:
                raise RuntimeError(f"short block: expected {want}, got {got}")
            os.replace(str(tmp), str(target))
            return
        except DownloadCancelled:
            tmp.unlink(missing_ok=True)
            if got:
                rep.add(-got)
            raise
        except Exception as e:  # noqa: BLE001 - 网络/内容异常: 回滚进度后重试
            last_err = e
            tmp.unlink(missing_ok=True)
            if got:
                rep.add(-got)
            if attempt < _MAX_RETRIES:
                time.sleep(1.0 * attempt)
    raise RuntimeError(f"block {start}-{end} failed: {last_err}")


def _cleanup_blocks(dest: Path) -> None:
    pdir = dest.with_name(dest.name + ".parts")
    if pdir.is_dir():
        for p in pdir.iterdir():
            try:
                p.unlink()
            except OSError:
                pass
        try:
            pdir.rmdir()
        except OSError:
            pass


def _cleanup_all(dest: Path) -> None:
    _cleanup_blocks(dest)
    for name in (dest.name + ".part", dest.name + ".assemble.tmp"):
        try:
            dest.with_name(name).unlink(missing_ok=True)
        except OSError:
            pass


def _download_blocks(url: str, dest: Path, total: int, sha256: str,
                     threads: int, headers: dict, timeout: float,
                     no_proxy: bool, progress: ProgressFn,
                     throttle_mbps: float,
                     cancel: Optional[threading.Event]) -> None:
    """分块并行下载 + 断点续传 + 拼装校验。"""
    import concurrent.futures as _cf

    part = dest.with_name(dest.name + ".part")
    pdir = dest.with_name(dest.name + ".parts")
    pdir.mkdir(parents=True, exist_ok=True)

    prefix_len = 0
    if part.exists():
        try:
            prefix_len = part.stat().st_size
        except OSError:
            prefix_len = 0
        if prefix_len > total:
            part.unlink(missing_ok=True)
            prefix_len = 0

    blocks: list[tuple[int, int, Path]] = []
    pos = prefix_len
    while pos < total:
        end = min(total - 1, pos + BLOCK_BYTES - 1)
        bf = _block_file(pdir, pos, end)
        blocks.append((pos, end, bf))
        pos = end + 1

    rep = _Reporter(total, initial_done=prefix_len,
                    progress=progress, throttle_mbps=throttle_mbps)
    pending: list[tuple[int, int, Path]] = []
    for start, end, bf in blocks:
        want = end - start + 1
        try:
            ok = bf.exists() and bf.stat().st_size == want
        except OSError:
            ok = False
        if ok:
            rep.done += want
        else:
            bf.unlink(missing_ok=True)
            pending.append((start, end, bf))
    rep.set(rep.done)

    try:
        if pending:
            ex = _cf.ThreadPoolExecutor(max_workers=threads)
            futs = [ex.submit(_fetch_block, url, s, e, bf, headers, timeout,
                              no_proxy, cancel, rep)
                    for s, e, bf in pending]
            try:
                for fut in _cf.as_completed(futs):
                    fut.result()
            except BaseException:
                if cancel is not None:
                    cancel.set()
                for f in futs:
                    f.cancel()
                ex.shutdown(wait=False, cancel_futures=True)
                raise
            ex.shutdown(wait=True)
    except DownloadCancelled:
        raise
    except Exception as e:
        raise RuntimeError(str(e)) from e

    # 拼装 + 校验 (边拼边算 sha256)
    asm = dest.with_name(dest.name + ".assemble.tmp")
    digest = hashlib.sha256()
    try:
        with open(asm, "wb") as out:
            if prefix_len:
                with open(part, "rb") as f:
                    for chunk in iter(lambda: f.read(_CHUNK), b""):
                        out.write(chunk)
                        if sha256:
                            digest.update(chunk)
            for start, end, bf in blocks:
                with open(bf, "rb") as f:
                    for chunk in iter(lambda: f.read(_CHUNK), b""):
                        out.write(chunk)
                        if sha256:
                            digest.update(chunk)
            out.flush()
            try:
                os.fsync(out.fileno())
            except OSError:
                pass
        if asm.stat().st_size != total:
            raise RuntimeError(
                f"truncated download: expected {total}, got {asm.stat().st_size}")
        if sha256:
            got = digest.hexdigest()
            if got != sha256:
                asm.unlink(missing_ok=True)
                _cleanup_all(dest)
                raise RuntimeError(
                    f"sha256 mismatch: expected {sha256}, got {got} "
                    "(源返回内容被替换或损坏)")
        os.replace(str(asm), str(dest))
    except BaseException:
        asm.unlink(missing_ok=True)
        raise
    part.unlink(missing_ok=True)
    _cleanup_blocks(dest)
    rep.finish()


def download(url: str, dest, *, sha256: str = "", threads: int = 4,
             timeout: float = 60.0, headers: Optional[dict] = None,
             no_proxy: bool = False, progress: ProgressFn = None,
             throttle_mbps: float = 0.0,
             cancel: Optional[threading.Event] = None) -> Path:
    """下载 url 到 dest (多线程 + 断点续传 + 校验), 返回 dest。

    progress(payload) 载荷: {downloaded, total, speed_bps, eta_sec, percent}。
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        threads = int(threads)
    except (TypeError, ValueError):
        threads = 4
    threads = max(1, min(16, threads))
    total, ranged = _probe(url, headers or {}, timeout, no_proxy)
    _check_cancel(cancel)
    if ranged and total > 0:
        _download_blocks(url, dest, total, sha256 or "", threads,
                         headers or {}, timeout, no_proxy, progress,
                         throttle_mbps, cancel)
    else:
        _download_single(url, dest, sha256 or "", headers or {}, timeout,
                         no_proxy, progress, throttle_mbps, cancel,
                         fallback_total=total)
    return dest


def _main(argv: Optional[list[str]] = None) -> int:
    """独立下载进程入口 (纯标准库, 不 import adr 包 → 秒级启动)。

    控制台 /models/download 直接以文件路径方式启动本脚本, 避免
    ``python -m adr.cli`` 连带 import torch 造成的几十秒空等。
    多个 --url 按顺序尝试 (国内镜像优先, 失败自动切换下一个源)。
    """
    import argparse

    ap = argparse.ArgumentParser(description="ADR model download worker")
    ap.add_argument("--url", action="append", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--sha256", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--size-mb", type=float, default=0.0)
    args = ap.parse_args(argv)

    name = args.name or Path(args.dest).name
    fallback_bytes = int(args.size_mb * (1 << 20))
    cancel = threading.Event()
    state = {"last": 0.0}

    def _on_progress(p: dict) -> None:
        now = time.monotonic()
        if now - state["last"] < 0.5 and (p.get("percent") or 0) < 100:
            return
        state["last"] = now
        total = p.get("total") or fallback_bytes
        print(progress_line(p.get("percent"), p.get("downloaded", 0),
                            total, p.get("speed_bps"), p.get("eta_sec")),
              flush=True)

    last_err: Optional[Exception] = None
    for i, url in enumerate(args.url):
        if i:
            print(f"  ↻ 改用备用源重试: {url}", flush=True)
        try:
            download(url, args.dest, sha256=args.sha256, threads=args.threads,
                     progress=_on_progress, cancel=cancel)
            last_err = None
            break
        except DownloadCancelled:
            print("已取消下载", flush=True)
            return 130
        except Exception as e:  # noqa: BLE001 - 记录后切换下一个源
            last_err = e
            print(f"  ! 源下载失败: {e}", flush=True)
    if last_err is not None:
        print(f"[FAIL] Download failed: {last_err}", flush=True)
        return 1
    print(f"✓ Downloaded {name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
