"""兼容 report_ackermann_diagnosis.py 的原始诊断脚本路径。"""

from pathlib import Path
import runpy
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


if __name__ == "__main__":
    runpy.run_module("scripts.tools.report_ackermann_diagnosis", run_name="__main__")
