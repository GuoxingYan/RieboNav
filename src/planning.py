"""兼容旧导入路径，实际规划实现位于导航业务包。"""

import sys

from src.navigation import planner as _canonical_module

sys.modules[__name__] = _canonical_module
