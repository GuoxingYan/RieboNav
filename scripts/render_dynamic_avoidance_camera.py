#!/usr/bin/env python3
"""兼容原有 render_dynamic_avoidance_camera.py 的脚本和导入路径。"""

import importlib
from pathlib import Path
import runpy
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def __getattr__(name):
    """按需转发旧路径上的函数与常量。"""
    return getattr(importlib.import_module("scripts.rendering.render_dynamic_avoidance_camera"), name)


if __name__ == "__main__":
    runpy.run_module("scripts.rendering.render_dynamic_avoidance_camera", run_name="__main__")
