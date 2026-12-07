"""兼容旧导航场景导入，规范实现位于障碍物业务包。"""

import sys

from src.obstacles import scenarios as _canonical_module
from src.obstacles.asset_geometry import _glb_json, _obj_asset_bounds
from src.navigation.avoidance import plan_around_obstacles
from src.obstacles.orchestration import build_edge_follow_scenario

_canonical_module._glb_json = _glb_json
_canonical_module._obj_asset_bounds = _obj_asset_bounds
_canonical_module.plan_edge_follow = build_edge_follow_scenario
_canonical_module.plan_around_obstacles = plan_around_obstacles
sys.modules[__name__] = _canonical_module
