"""统一预览版 / 正式版 / 历史测试构建的版本面。

命名规则:
    预览版 (默认): 1.3.2-Preview   # 当前预览通道, 带 -Preview 后缀
    正式版:        1.3.2           # 仅 --official 使用 (去掉后缀)
    历史测试构建:  1.3.2-beta.92   # 兼容旧包, --beta N 或自动按 tag 提交数计算

数值版 (Windows 文件属性) 不能带字母: Preview / 正式版 → X.Y.Z.0,
旧 -beta.N → X.Y.Z.N。

本脚本只改版本面, 不改任何行为; 幂等: 重复执行 (无新提交) 不产生 diff。
改完必须紧跟 scripts/check_versions.py 校验 18 个面一致。
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BETA_RE = re.compile(r"^(?P<base>\d+\.\d+\.\d+)(?:-beta\.\d+|-Preview)?$")


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _write(rel: str, text: str) -> bool:
    p = ROOT / rel
    old = p.read_text(encoding="utf-8")
    if old == text:
        return False
    # 保留原文件换行风格, 避免整文件 CRLF/LF 翻转产生噪音 diff
    raw = p.read_bytes()
    p.write_text(text, encoding="utf-8", newline="\r\n" if b"\r\n" in raw else "\n")
    return True


def _replace(text: str, old: str, new: str, where: str) -> str:
    if old == new:
        return text
    if old not in text:
        print(f"  [skip] {where}: 未找到 {old}", file=sys.stderr)
        return text
    return text.replace(old, new)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", action="store_true",
                    help="去掉预览后缀, 回到正式版号 (如 1.3.2)")
    ap.add_argument("--preview", action="store_true",
                    help="打预览版号 <base>-Preview (未指定 --official/--beta 时的默认)")
    ap.add_argument("--beta", type=int, default=0,
                    help="[兼容旧流程] 显式指定测试构建号 N, 输出 <base>-beta.N")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if sum(bool(x) for x in (args.official, args.preview, args.beta > 0)) > 1:
        print("stamp: --official / --preview / --beta 互斥, 只能选一个", file=sys.stderr)
        return 2

    cur = re.search(r'^version\s*=\s*"([^"]+)"', _read("pyproject.toml"), re.MULTILINE)
    if not cur:
        print("stamp: pyproject.toml 未找到 version", file=sys.stderr)
        return 2
    old_ver = cur.group(1)
    m = BETA_RE.match(old_ver)
    if not m:
        print(f"stamp: 当前版本 {old_ver} 不符合 X.Y.Z[-beta.N] 规则", file=sys.stderr)
        return 2
    base = m.group("base")

    if args.official:
        # 正式版号不可重复发布: v<base> 已存在说明该版本已出过包 (改 base 忘升号时会撞车)
        exists = subprocess.run(
            ["git", "rev-parse", "-q", "--verify", f"refs/tags/v{base}"],
            cwd=ROOT, capture_output=True, text=True,
        )
        if exists.returncode == 0:
            print(
                f"stamp: tag v{base} 已存在, 正式版不能重复发布; "
                f"先升 pyproject.toml 的版本号再出包",
                file=sys.stderr,
            )
            return 2
        n, src = 0, "正式版"
    elif args.beta > 0:
        n, src = args.beta, "显式指定 (旧 beta 流程)"
    else:
        # 默认即预览版: 不依赖 git tag, 直接统一为 <base>-Preview
        n, src = 0, "预览版"

    if args.official:
        new_ver, numeric = base, f"{base}.0"
    elif args.beta > 0:
        new_ver, numeric = f"{base}-beta.{n}", f"{base}.{n}"
    else:
        new_ver, numeric = f"{base}-Preview", f"{base}.0"
    print(f"stamp: {old_ver} -> {new_ver} ({src}, 数值版 {numeric})")

    changed: list[str] = []

    def apply(rel: str, fn) -> None:
        text = _read(rel)
        new_text = fn(text)
        if args.dry_run:
            if new_text != text:
                changed.append(rel)
            return
        if _write(rel, new_text):
            changed.append(rel)

    # 1. pyproject.toml (事实源)
    apply("pyproject.toml", lambda t: re.sub(
        r'^version\s*=\s*"[^"]+"', f'version = "{new_ver}"', t, count=1, flags=re.MULTILINE))

    # 2. adr/__init__.py
    apply("adr/__init__.py", lambda t: re.sub(
        r'^__version__ = "[^"]+"', f'__version__ = "{new_ver}"', t, count=1, flags=re.MULTILINE))

    # 3. tauri.conf.json
    apply("desktop/src-tauri/tauri.conf.json",
          lambda t: t.replace(f'"version": "{old_ver}"', f'"version": "{new_ver}"', 1))

    # 4. Cargo.toml [package] 段
    def cargo(t: str) -> str:
        head, sep, tail = t.partition("[package]")
        if not sep:
            return t
        body, sep2, rest = tail.partition("\n[")
        body = re.sub(r'version\s*=\s*"[^"]+"', f'version = "{new_ver}"', body, count=1)
        return head + sep + body + sep2 + rest

    apply("desktop/src-tauri/Cargo.toml", cargo)

    # 4b. Cargo.lock 的 adr-desktop 条目: cargo 实际取这份, 漏改会打出旧版本 exe
    def cargo_lock(t: str) -> str:
        return re.sub(
            r'(\[\[package\]\]\nname = "adr-desktop"\nversion = ")[^"]+(")',
            lambda m: m.group(1) + new_ver + m.group(2), t, count=1)

    apply("desktop/src-tauri/Cargo.lock", cargo_lock)

    # 5/6. package.json + package-lock.json
    def pkg(t: str) -> str:
        return t.replace(f'"version": "{old_ver}"', f'"version": "{new_ver}"')

    apply("desktop/package.json", pkg)
    apply("desktop/package-lock.json", pkg)

    # 7. installer.iss: 版本号 + Windows 数值版 (beta 串不能进文件属性)
    def iss(t: str) -> str:
        t = re.sub(r'#define MyAppVersion "[^"]+"', f'#define MyAppVersion "{new_ver}"', t, count=1)
        if "#define MyAppVersionNumeric" in t:
            t = re.sub(r'#define MyAppVersionNumeric "[^"]+"',
                       f'#define MyAppVersionNumeric "{numeric}"', t, count=1)
        else:
            t = t.replace(f'#define MyAppVersion "{new_ver}"',
                          f'#define MyAppVersion "{new_ver}"\n'
                          f'#define MyAppVersionNumeric "{numeric}"', 1)
        if "VersionInfoVersion=" not in t:
            t = t.replace("AppVersion={#MyAppVersion}",
                          "AppVersion={#MyAppVersion}\nVersionInfoVersion={#MyAppVersionNumeric}", 1)
        return t

    apply("scripts/installer/installer.iss", iss)

    # 8. launcher.html about 兜底文案 + 版本介绍兜底 + 静态初始版本串
    def launcher_ver(t: str) -> str:
        t = t.replace(f'"version {old_ver}"', f'"version {new_ver}"')
        t = re.sub(r'const FALLBACK = "[^"]+";',
                   f'const FALLBACK = "{new_ver}";', t, count=1)
        t = re.sub(r'(id="ver-badge-ver">)v[^<]+(<)', rf'\g<1>v{new_ver}\g<2>', t, count=1)
        t = re.sub(r'(id="ver-title-ver">)v[^<]+(<)', rf'\g<1>v{new_ver}\g<2>', t, count=1)
        return t

    apply("desktop/src/launcher.html", launcher_ver)

    # 9. README.md: 安装包名 + release 链接 + 镜像 tag
    def readme(t: str) -> str:
        for needle in (f"ADR-Studio-{old_ver}", f"v{old_ver}", f"adr-server:{old_ver}"):
            t = t.replace(needle, needle.replace(old_ver, new_ver))
        return t

    apply("README.md", readme)

    # 10-12. Docker 面
    apply("docker/Dockerfile", lambda t: t.replace(
        f"ARG ADR_VERSION={old_ver}", f"ARG ADR_VERSION={new_ver}"))
    apply("docker/docker-compose.yml", lambda t: t.replace(
        f"adr-server:{old_ver}", f"adr-server:{new_ver}"))
    apply("docker/docker-compose.gpu.yml", lambda t: t.replace(
        f"adr-server:{old_ver}", f"adr-server:{new_ver}"))
    apply("docker/README.md", lambda t: t.replace(
        f"adr-server:{old_ver}", f"adr-server:{new_ver}"))

    if args.dry_run:
        print("stamp(dry-run): 需修改 " + (", ".join(changed) if changed else "无"))
    else:
        print("stamp: 已更新 " + (", ".join(changed) if changed else "无 (已是最新)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
