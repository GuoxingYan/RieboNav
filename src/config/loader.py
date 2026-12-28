# 中文文件说明：读取并验证导航数据生成配置，同时解析项目资源路径。

from collections.abc import Mapping
import math
from numbers import Real
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
_MISSING = object()


def resolve_path(value):
    """相对路径以项目根目录为基准，绝对路径不做改写。"""
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _mapping(value, field):
    """拒绝无法作为配置分组读取的输入。"""
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} 必须是配置映射")
    return value


def _value(group, key, name, default=_MISSING):
    """读取配置项，并在缺失时标明完整字段名。"""
    if key in group:
        return group[key]
    if default is _MISSING:
        raise ValueError(f"{name}.{key} 缺少必需值")
    return default


def _number(group, key, name, default=_MISSING):
    """读取数值项，避免比较时暴露难以定位的类型错误。"""
    value = _value(group, key, name, default)
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name}.{key} 必须是数值")
    return value


def _check(condition, field, requirement):
    """始终校验外部输入，包含 Python 优化模式。"""
    if not condition:
        raise ValueError(f"{field} {requirement}")


def load_config(path):
    """读取 YAML 并验证路径、运动约束和楼梯录制参数等运行配置。"""
    with path.open(encoding="utf-8") as stream:
        config = _mapping(yaml.safe_load(stream), "配置")
    motion = _mapping(_value(config, "motion", "配置"), "motion")
    camera = _mapping(_value(config, "camera", "配置"), "camera")
    nav = _mapping(_value(config, "navigation", "配置"), "navigation")
    navmesh = _mapping(_value(config, "navmesh", "配置"), "navmesh")
    output = _mapping(_value(config, "output", "配置"), "output")

    for group, name, keys in (
        (motion, "motion", ("linear_speed_mps", "angular_speed_radps", "fps")),
        (camera, "camera", ("width", "height")),
        (navmesh, "navmesh", ("agent_width_m", "agent_height_m")),
    ):
        for key in keys:
            _check(_number(group, key, name) > 0, f"{name}.{key}", "必须为正数")
    for key in ("max_acceleration_mps2", "max_deceleration_mps2"):
        _check(_number(motion, key, "motion", 0) > 0, f"motion.{key}", "必须为正数")
    if "max_angular_acceleration_radps2" in motion:
        alpha = _number(motion, "max_angular_acceleration_radps2", "motion")
        _check(math.isfinite(alpha) and alpha > 0, "motion.max_angular_acceleration_radps2",
               "必须是有限正数")

    avoidance = _mapping(config.get("avoidance", {}), "avoidance")
    if avoidance.get("enabled", False):
        for key, lower, strict in (
            ("obstacle_radius_m", 0, True), ("obstacle_height_m", 0.5, True),
            ("trigger_distance_m", 0, False), ("safety_margin_m", 0, False),
            ("grid_resolution_m", 0, True), ("max_search_cells", 0, True),
        ):
            value = _number(avoidance, key, "avoidance", 0 if strict else -1)
            _check(value > lower if strict else value >= lower,
                   f"avoidance.{key}", f"必须{'大于' if strict else '不小于'} {lower}")
        placement = _number(avoidance, "placement_fraction", "avoidance", 0.5)
        _check(0 < placement < 1, "avoidance.placement_fraction", "必须位于 0 和 1 之间")

    scenarios = _mapping(config.get("navigation_scenarios", {}), "navigation_scenarios")
    if scenarios.get("enabled", False):
        _check(scenarios.get("stair_render_mode", "auto") in ("auto", "original"),
               "navigation_scenarios.stair_render_mode", "必须为 auto 或 original")
        scale = scenarios.get("stair_rgb_supersampling", 2)
        _check(type(scale) is int and scale in (1, 2),
               "navigation_scenarios.stair_rgb_supersampling", "必须为整数 1 或 2")
        if scenarios.get("stair_descent_pitch_deg") is not None:
            pitch = _number(scenarios, "stair_descent_pitch_deg", "navigation_scenarios")
            _check(-90 <= pitch <= 90, "navigation_scenarios.stair_descent_pitch_deg",
                   "必须在 -90 至 90 度之间")
        mode = scenarios.get("mode", "weighted_random")
        _check(mode in ("fixed", "weighted_random"), "navigation_scenarios.mode", "不受支持")
        if mode == "fixed":
            from src.obstacles.scenarios import SCENARIO_TAGS
            _check(scenarios.get("fixed_type") in SCENARIO_TAGS,
                   "navigation_scenarios.fixed_type", "不受支持")
        weights = _mapping(scenarios.get("weights", {}), "navigation_scenarios.weights")
        try:
            values = [float(value) for value in weights.values()]
        except (TypeError, ValueError) as error:
            raise ValueError("navigation_scenarios.weights 必须为数值") from error
        _check(not weights or (all(value >= 0 for value in values)
                               and any(value > 0 for value in values)),
               "navigation_scenarios.weights", "必须非负且至少一个为正数")
        for key, lower, strict in (
            ("proxy_radius_m", 0, True), ("proxy_height_m", 0.4, True),
            ("trigger_distance_m", 0, False), ("safety_margin_m", 0, False),
            ("grid_resolution_m", 0, True), ("max_search_cells", 0, True),
            ("edge_distance_m", 0, True), ("edge_sample_spacing_m", 0, True),
        ):
            value = _number(scenarios, key, "navigation_scenarios", 0 if strict else -1)
            _check(value > lower if strict else value >= lower,
                   f"navigation_scenarios.{key}",
                   f"必须{'大于' if strict else '不小于'} {lower}")

    if nav.get("use_camera_trajectory_prior", False):
        for key, default in (("camera_trajectory_buffer_m", 0),
                             ("camera_anchor_snap_distance_m", 0.25)):
            _check(_number(nav, key, "navigation", default) > 0,
                   f"navigation.{key}", "必须为正数")
        _check(_number(nav, "camera_anchor_height_m", "navigation", 0) >= 0,
               "navigation.camera_anchor_height_m", "不能为负数")
        _check(bool(nav.get("camera_trajectory_file")), "navigation.camera_trajectory_file",
               "不能为空")
    _check(_number(nav, "sample_attempts", "navigation") > 0,
           "navigation.sample_attempts", "必须为正数")
    maximum_points = output.get("topdown_max_points")
    if maximum_points is not None:
        _check(_number(output, "topdown_max_points", "output") > 0,
               "output.topdown_max_points", "必须为正数或空值")
    minimum = _number(nav, "min_route_length_m", "navigation")
    maximum = _number(nav, "max_route_length_m", "navigation")
    _check(minimum >= 0, "navigation.min_route_length_m", "不能为负数")
    _check(maximum > minimum, "navigation.max_route_length_m", "必须大于最小路线长度")
    start = _value(nav, "start", "navigation")
    goal = _value(nav, "goal", "navigation")
    _check((start is None) == (goal is None), "navigation.start/goal", "必须同时指定或同时留空")

    profile = motion.get("generation_profile", "rich")
    _check(profile in ("rich", "legacy"), "motion.generation_profile", "不受支持")
    _check(isinstance(motion.get("smooth_navmesh_corners", True), bool),
           "motion.smooth_navmesh_corners", "必须是布尔值")
    _check(motion.get("model", "differential_drive") in ("differential_drive", "ackermann"),
           "motion.model", "不受支持")
    generation = _mapping(config.get("generation", {}), "generation")
    rotation_schedule = generation.get("in_place_rotation_angles_deg", [])
    _check(isinstance(rotation_schedule, (list, tuple)),
           "generation.in_place_rotation_angles_deg", "必须是角度列表")
    for angle in rotation_schedule:
        _check(isinstance(angle, Real) and not isinstance(angle, bool)
               and 15 <= float(angle) <= 180,
               "generation.in_place_rotation_angles_deg",
               "每个角度必须位于 15 至 180 度")
    _check(not rotation_schedule or motion.get("model", "differential_drive")
           == "differential_drive", "motion.model", "原地旋转排程仅支持差速底盘")
    for key, default in (("minimum_turn_radius_m", 1.0),
                         ("max_lateral_acceleration_mps2", 1.0),
                         ("curve_sample_spacing_m", 0.05)):
        _check(_number(motion, key, "motion", default) > 0, f"motion.{key}", "必须为正数")
    if profile == "rich":
        minimum = _number(motion, "min_generated_route_length_m", "motion", 50.0)
        maximum = _number(motion, "max_generated_route_length_m", "motion", 100.0)
        _check(0 <= minimum < maximum, "motion.min_generated_route_length_m",
               "不能为负数且必须小于最大长度")
        generation = _mapping(_value(config, "generation", "配置"), "generation")
        _check(generation.get("composition_mode", "mixed") in ("mixed", "single", "composite"),
               "generation.composition_mode", "不受支持")
        fraction = _number(generation, "composite_fraction", "generation", 0.70)
        _check(0 <= fraction <= 1, "generation.composite_fraction", "必须在 0 至 1 之间")
        _check(_number(generation, "action_attempts_per_scale", "generation", 20) > 0,
               "generation.action_attempts_per_scale", "必须为正数")
    actions = _mapping(motion.get("actions", {}), "motion.actions")
    probability = _number(actions, "tangent_connector_probability", "motion.actions", 1.0)
    _check(0 <= probability <= 1, "motion.actions.tangent_connector_probability",
           "必须在 0 至 1 之间")
    return config
