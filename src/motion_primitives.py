"""兼容旧导入路径，实际运动原语实现位于导航业务包。"""

import sys

from src.navigation import motion_primitives as _canonical_module

sys.modules[__name__] = _canonical_module
