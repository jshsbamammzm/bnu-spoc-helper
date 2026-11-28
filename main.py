#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""北京师范大学 SPOC (spoc.bnu.edu.cn) 协议级学习辅助工具入口（内置自动 .venv 隔离转发守卫）。

免激活快捷用法（推荐，PowerShell 与 CMD 通用）：
    .\\spoc courses                                    # 列出当前账号下的所有在修 SPOC 课程
    .\\spoc status                                     # 查看全部在修课程的视频、习题、讨论进度概览
    .\\spoc video -c "<课程名或ID>" -s 2.0             # 运行指定课程的视频学习（或使用 --all）
    .\\spoc homework -c "<课程名或ID>"                 # 并发生成指定课程习题草稿（不提交）
    .\\spoc homework --submit "drafts\\homework_*.json" # 依据草稿内部课程信息防重提交
    .\\spoc discuss -c "<课程名或ID>"                  # 并发生成指定课程讨论草稿（不提交）
    .\\spoc discuss --submit "drafts\\discussion_*.json"# 依据草稿内部课程信息防重发表

注：即便直接运行 `python main.py ...`，若项目内存在 `.venv`，本入口也会自动转发至 `.venv` 隔离解释器执行。
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def _ensure_project_venv() -> None:
    """若项目下存在 `.venv` 且当前解释器不在 `.venv` 中，自动透明转发至 `.venv` 执行。"""
    if os.environ.get("_BNU_SPOC_VENV_GUARD") == "1":
        return

    root = Path(__file__).resolve().parent
    venv_dir = root / ".venv"
    venv_py = (
        venv_dir / "Scripts" / "python.exe"
        if os.name == "nt"
        else venv_dir / "bin" / "python"
    )
    if not venv_py.is_file():
        return

    try:
        if Path(sys.prefix).resolve() == venv_dir.resolve():
            return
    except OSError:
        return

    env = os.environ.copy()
    env["_BNU_SPOC_VENV_GUARD"] = "1"
    env.setdefault("PYTHONIOENCODING", "utf-8")
    rc = subprocess.call([str(venv_py), str(Path(__file__).resolve()), *sys.argv[1:]], env=env)
    sys.exit(rc)


if __name__ == "__main__":
    _ensure_project_venv()
    from bnu_spoc.cli import main

    sys.exit(main())
