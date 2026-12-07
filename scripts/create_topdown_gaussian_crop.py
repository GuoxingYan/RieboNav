#!/usr/bin/env python3
"""兼容原有 create_topdown_gaussian_crop.py 命令和导入路径。"""

import importlib
from pathlib import Path
import runpy
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def __getattr__(name):
    """将旧路径导出委托给规范脚本模块。"""
    return getattr(importlib.import_module("scripts.scene.create_topdown_gaussian_crop"), name)


if __name__ == "__main__":
    runpy.run_module("scripts.scene.create_topdown_gaussian_crop", run_name="__main__")
