#!/usr/bin/env python3
"""兼容原导航验证脚本路径。"""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.navigation.validate_navigation import main


if __name__ == '__main__':
    main()
