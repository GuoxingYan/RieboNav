"""兼容旧避障导入，规范实现位于导航与仿真业务包。"""

import sys

from src.navigation import avoidance as _canonical_module
from src.simulation.obstacles import (add_render_navigation_obstacles,
                                       add_render_obstacle, composite_obstacle_rgb)

_canonical_module.add_render_navigation_obstacles = add_render_navigation_obstacles
_canonical_module.add_render_obstacle = add_render_obstacle
_canonical_module.composite_obstacle_rgb = composite_obstacle_rgb
sys.modules[__name__] = _canonical_module
