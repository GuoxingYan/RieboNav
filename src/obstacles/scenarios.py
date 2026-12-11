# 中文说明：定义导航障碍场景类型、标签规则和障碍物采样入口。
"""定义导航障碍场景类型、标签规则和障碍物采样入口。"""

import math

import numpy as np

from src.obstacles.asset_geometry import (glb_vertical_bounds, obj_vertical_bounds,
                                           scaled_asset_transform)
from src.obstacles.orchestration import build_edge_follow_scenario
from src.obstacles.placement import scenario_obstacles


SCENARIO_TAGS = {
    "obstacle_goal_bypass",
    "narrow_passage_detour",
    "edge_follow",
    "near_obstacle_avoid",
    "stair_up_down",
}
TAG_ORDER = (
    "in_place_rotation_minor", "in_place_rotation_moderate", "in_place_rotation_major",
    "curved_trajectory_minor", "curved_trajectory_moderate", "curved_trajectory_major",
    "straight_forward", "straight_backward", "elevation_change",
    "obstacle_goal_bypass", "narrow_passage_detour", "edge_follow",
    "narrow_passage_bypass",
    "near_obstacle_avoid",
    "stair_up_down",
)


def choose_scenario(weights, seed):
    """按配置权重确定性抽取场景，空配置时四种场景均匀抽取。"""
    names = tuple(sorted(SCENARIO_TAGS))
    if not weights:
        weights = {name: 1.0 for name in names}
    if any(name not in SCENARIO_TAGS for name in weights):
        raise ValueError("场景权重包含不支持的类型")
    if any(not math.isfinite(float(weight)) or float(weight) < 0
           for weight in weights.values()):
        raise ValueError("场景权重必须为有限非负数")
    names = tuple(name for name, weight in weights.items() if float(weight) > 0)
    values = np.asarray([float(weights[name]) for name in names], dtype=np.float64)
    if not names or not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
        raise ValueError("场景权重必须至少包含一个有限正数")
    rng = np.random.default_rng(int(seed))
    return str(rng.choice(names, p=values / values.sum()))


def gate_is_passable(gap_m, agent_width_m, clearance_m):
    """判断左右障碍间隙是否满足本体宽度与两侧安全余量。"""
    values = (float(gap_m), float(agent_width_m), float(clearance_m))
    if not all(math.isfinite(value) for value in values) or min(values[1:]) < 0:
        raise ValueError("门洞间隙、本体宽度和净距必须有限，宽度与净距不可为负")
    return values[0] >= 0 and values[0] >= values[1] + 2.0 * values[2]


def merge_scenario_tag(tags, scenario, succeeded):
    """仅在场景成功执行时添加场景标签，并保持规范顺序且去重。"""
    merged = set(tags)
    if succeeded and scenario in TAG_ORDER:
        merged.add(scenario)
    return [tag for tag in TAG_ORDER if tag in merged]


def narrow_passage_result_tag(obstacles):
    """将规划期的窄路分类转换为最终通行或绕行标签。"""
    if not obstacles:
        return None
    classification = obstacles[0].get("passage_classification")
    if classification == "passable":
        return "narrow_passage_detour"
    if classification == "bypass":
        return "narrow_passage_bypass"
    raise ValueError("窄路障碍缺少有效的 passage_classification")


# 旧场景模块继续暴露沿边场景名称；障碍绕行由 navigation 组合规划能力注入。
plan_edge_follow = build_edge_follow_scenario


__all__ = [
    "SCENARIO_TAGS",
    "TAG_ORDER",
    "choose_scenario",
    "gate_is_passable",
    "glb_vertical_bounds",
    "merge_scenario_tag",
    "narrow_passage_result_tag",
    "obj_vertical_bounds",
    "plan_edge_follow",
    "scaled_asset_transform",
    "scenario_obstacles",
]
