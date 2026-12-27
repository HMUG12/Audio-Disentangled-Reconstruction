#!/usr/bin/env python3
"""版本面一致性断言：所有版本字段必须与 pyproject.toml 一致。

覆盖面（批次 60 引入，源于批次 55 漏 bump 教训）：
  1. pyproject.toml                     （单一事实源）
  2. adr/__init__.py                    __version__
  3. desktop/src-tauri/tauri.conf.json  version
  4. desktop/src-tauri/Cargo.toml       [package] version（含 Cargo.lock 的 adr-desktop 条目）
  5. desktop/package.json               version
  6. desktop/package-lock.json          顶层 version + packages[""].version
  7. scripts/installer/installer.iss    #define MyAppVersion + MyAppVersionNumeric
                                        (Preview/正式 → X.Y.Z.0, 旧 -beta.N → X.Y.Z.N)
  8. desktop/src/launcher.html          about 弹窗 fallback 文案
  9. README.md                          安装包文件名 ADR-Studio-<ver>-x64
 10. docker/Dockerfile                  ARG ADR_VERSION
 11. docker/docker-compose*.yml         镜像 tag adr-server:<ver>-cpu|cuda
 12. docker/README.md / README.md       镜像 tag 示例（含 ghcr 拉取命令）

用法：python scripts/check_versions.py [--tag v1.3.2]
全部一致返回 0，存在差异列出明细返回 1（CI smoke 与双包构建前置均可复用）。
`--tag`：发布流水线用（批次76 #22）——校验 git tag 去掉 v 前缀后与
pyproject 事实源一致，防止 v1.4.0 的 tag 打出 1.3.1 的镜像/安装包。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    tag = ""
    if "--tag" in argv:
        try:
            tag = argv[argv.index("--tag") + 1]
        except IndexError:
            print("check_versions: --tag 需要一个参数（如 --tag v1.3.2）", file=sys.stderr)
            return 2

    m = re.search(r'^version\s*=\s*"([^"]+)"', _read("pyproject.toml"), re.MULTILINE)
    if not m:
        print("check_versions: pyproject.toml 未找到 [project] version", file=sys.stderr)
        return 2
    ver = m.group(1)

    problems: list[str] = []

    # 批次76 (#22): 发布 tag 必须与事实源一致, 否则 v1.4.0 会打出 1.3.1 的镜像
    if tag:
        tag_ver = tag.strip().lstrip("vV")
        if tag_ver != ver:
            problems.append(f"git tag {tag}: 剥 v 后 {tag_ver} != pyproject {ver}")

    if f'__version__ = "{ver}"' not in _read("adr/__init__.py"):
        problems.append(f"adr/__init__.py: __version__ != {ver}")

    tauri = json.loads(_read("desktop/src-tauri/tauri.conf.json"))
    if tauri.get("version") != ver:
        problems.append(f"tauri.conf.json: {tauri.get('version')} != {ver}")

    pkg = _read("desktop/src-tauri/Cargo.toml").split("[package]", 1)[1].split("[", 1)[0]
    m2 = re.search(r'version\s*=\s*"([^"]+)"', pkg)
    if not m2 or m2.group(1) != ver:
        problems.append(f"Cargo.toml [package] version != {ver}")

    # Cargo.lock 的 adr-desktop 条目: cargo 构建实际取这份, 漏改会打出旧版本 exe
    m_lock = re.search(
        r'\[\[package\]\]\nname = "adr-desktop"\nversion = "([^"]+)"',
        _read("desktop/src-tauri/Cargo.lock"),
    )
    if not m_lock or m_lock.group(1) != ver:
        problems.append(f"Cargo.lock [package] adr-desktop version != {ver}")

    pkgjson = json.loads(_read("desktop/package.json"))
    if pkgjson.get("version") != ver:
        problems.append(f"package.json: {pkgjson.get('version')} != {ver}")

    lock = json.loads(_read("desktop/package-lock.json"))
    lock_faces = (
        ("顶层", lock.get("version")),
        ('packages[""]', lock.get("packages", {}).get("", {}).get("version")),
    )
    for where, v in lock_faces:
        if v != ver:
            problems.append(f"package-lock.json {where}: {v} != {ver}")

    if f'#define MyAppVersion "{ver}"' not in _read("scripts/installer/installer.iss"):
        problems.append(f"installer.iss: MyAppVersion != {ver}")
    # Windows 文件属性用的数值版 (后缀不能进 exe 资源); 格式 X.Y.Z.N:
    # Preview / 正式版 → X.Y.Z.0, 旧 -beta.N → X.Y.Z.N (与 stamp_beta_version.py 同口径)
    mver = re.match(r"^(\d+\.\d+\.\d+)(?:-beta\.(\d+)|-Preview)?$", ver)
    if not mver:
        problems.append(f"pyproject version {ver} 不符合 X.Y.Z[-Preview|-beta.N] 规则")
    else:
        numeric_expected = f"{mver.group(1)}.{mver.group(2) or 0}"
        if f'#define MyAppVersionNumeric "{numeric_expected}"' not in _read("scripts/installer/installer.iss"):
            problems.append(
                f"installer.iss: MyAppVersionNumeric != {numeric_expected}")

    if f'"version {ver}"' not in _read("desktop/src/launcher.html"):
        problems.append(f"launcher.html: about fallback 文案 != version {ver}")

    if f"ADR-Studio-{ver}-x64" not in _read("README.md"):
        problems.append(f"README.md: 安装包文件名未含 ADR-Studio-{ver}-x64（下载链接/静默安装示例需同步）")

    # 批次69 (D2): Docker 镜像面同样属于版本面 — 容器 tag 与文档示例必须同源
    for rel, needle in (
        ("docker/Dockerfile", f"ARG ADR_VERSION={ver}"),
        ("docker/docker-compose.yml", f"adr-server:{ver}-cpu"),
        ("docker/docker-compose.gpu.yml", f"adr-server:{ver}-cuda"),
        ("docker/README.md", f"adr-server:{ver}-cpu"),
        ("docker/README.md", f"adr-server:{ver}-cuda"),
        ("README.md", f"adr-server:{ver}-cpu"),
        ("README.md", f"adr-server:{ver}-cuda"),
    ):
        if needle not in _read(rel):
            problems.append(f"{rel}: 未含 {needle}")

    if problems:
        for p in problems:
            print(f"check_versions: MISMATCH {p}", file=sys.stderr)
        print(f"check_versions: {len(problems)} 处不一致（事实源 pyproject = {ver}）", file=sys.stderr)
        return 1
    print(f"check_versions: all faces = {ver} (18 checks OK)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
