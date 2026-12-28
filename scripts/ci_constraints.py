#!/usr/bin/env python3
"""把容器钉版清单转成 pip constraints 可用的副本。

背景：`smoke.yml` / `docker-publish.yml` 用 `docker/requirements-linux.txt`
当 `pip install -c` 的约束清单（CI 与 Docker 共用同一份钉版），但 pip 的
约束文件不允许 extras —— 清单里的 `uvicorn[standard]==0.41.0` 会直接报
`ERROR: Constraints cannot have extras`，把依赖安装与发布门禁整条卡死。

Dockerfile 的 `pip install -r` 仍读原文件（extras 合法）；本脚本只为 `-c`
生成剥离 extras 的约束副本：`uvicorn[standard]==0.41.0` → `uvicorn==0.41.0`。
版本仍逐包钉死，extras 由 `-e .[all,dev]` 一侧的需求声明引入；注释行原样保留。

用法：python scripts/ci_constraints.py docker/requirements-linux.txt ci-constraints.txt
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

_EXTRAS = re.compile(r"\[[^\]]*\]")


def strip_extras(text: str) -> str:
    """逐行去掉依赖声明中的 `[extras]`，注释与行尾换行不动。"""
    out: list[str] = []
    for raw in text.splitlines(keepends=True):
        code, sep, comment = raw.partition("#")
        if code.strip() and not code.lstrip().startswith("-"):
            code = _EXTRAS.sub("", code)
        out.append(code + sep + comment)
    return "".join(out)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    src = Path(args[0] if len(args) > 0 else "docker/requirements-linux.txt")
    dst = Path(args[1] if len(args) > 1 else "ci-constraints.txt")
    if not src.is_file():
        print(f"ci_constraints: 缺源清单 {src}", file=sys.stderr)
        return 2
    dst.write_text(strip_extras(src.read_text(encoding="utf-8")), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
