"""兼容旧 MCAP 导入路径，规范实现位于 recording 业务包。"""

import sys

from src.recording import mcap as _canonical_module

sys.modules[__name__] = _canonical_module
