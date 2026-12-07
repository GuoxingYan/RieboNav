"""兼容旧产物清单导入路径，规范实现位于 recording 业务包。"""

import sys

from src.recording import manifest as _canonical_module

sys.modules[__name__] = _canonical_module
