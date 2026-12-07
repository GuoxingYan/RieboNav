"""兼容行人 validate_gamma_drivers 的原脚本及导入路径。"""

import importlib
from pathlib import Path
import runpy
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def __getattr__(name):
    """将旧脚本导入的函数与常量转发给行人命令模块。"""
    return getattr(importlib.import_module("scripts.obstacles.people.validate_gamma_drivers"), name)


if __name__ == "__main__":
    runpy.run_module("scripts.obstacles.people.validate_gamma_drivers", run_name="__main__")
