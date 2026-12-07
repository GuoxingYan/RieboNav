"""静态障碍与行人场景的编排入口。"""

from .static_scenarios import build_obstacle_scenario, build_edge_follow_scenario

__all__ = ["build_obstacle_scenario", "build_edge_follow_scenario"]
