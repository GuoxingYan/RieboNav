# 中文说明：根据路线和场景规则采样静态障碍物位置及其渲染描述。
"""根据路线和场景规则采样障碍物位置及其渲染描述。"""

import copy
import math
from pathlib import Path

import numpy as np

from src.config import resolve_path
from src.obstacles.asset_geometry import _obj_asset_bounds


def point_at_route_fraction(points, fraction):
    """按路线累计弧长比例插值，返回对应的三维路线点。"""
    route = np.asarray(points, dtype=np.float64)
    if route.ndim != 2 or route.shape[1] != 3 or len(route) < 2:
        raise ValueError("路线至少需要两个 XYZ 点")
    lengths = np.linalg.norm(np.diff(route[:, [0, 2]], axis=0), axis=1)
    total = float(lengths.sum())
    if total <= 1e-8:
        return route[0].copy()
    target = np.clip(float(fraction), 0.0, 1.0) * total
    cumulative = np.cumsum(lengths)
    index = min(int(np.searchsorted(cumulative, target, side="right")), len(route) - 2)
    before = float(cumulative[index - 1]) if index else 0.0
    ratio = (target - before) / max(float(lengths[index]), 1e-12)
    return route[index] + ratio * (route[index + 1] - route[index])


def distance_to_polyline(point, points):
    """返回点到三维折线 X/Z 投影的最短水平距离。"""
    position = np.asarray(point, dtype=np.float64)
    route = np.asarray(points, dtype=np.float64)
    if route.ndim != 2 or route.shape[1] != 3 or len(route) < 2:
        raise ValueError("路线至少需要两个 XYZ 点")
    best = math.inf
    position_xz = position[[0, 2]]
    for first, second in zip(route[:-1], route[1:]):
        start_xz = first[[0, 2]]
        delta_xz = second[[0, 2]] - start_xz
        ratio = np.clip(np.dot(position_xz - start_xz, delta_xz)
                        / max(float(np.dot(delta_xz, delta_xz)), 1e-12), 0.0, 1.0)
        projected = start_xz + ratio * delta_xz
        best = min(best, float(np.linalg.norm(position_xz - projected)))
    return best


def _obj_material_libraries_exist(path):
    """确认 OBJ 声明的每个 MTL 文件都存在，避免不可渲染资产进入随机池。"""
    asset_path = Path(path)
    with asset_path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            fields = line.strip().split()
            if fields and fields[0] == "mtllib":
                if any(not (asset_path.parent / name).is_file()
                       for name in fields[1:]):
                    return False
    return True


def _asset_path(settings, rng):
    """从固定路径或资产目录中确定一个可用障碍物资产。"""
    asset_directory = settings.get("asset_directory")
    if not asset_directory:
        return settings.get("asset_path")
    asset_directory = resolve_path(asset_directory)
    asset_format = str(settings.get("asset_format", "glb")).lower()
    extension = ".obj" if asset_format == "obj" else ".glb"
    candidates = sorted(Path(asset_directory).glob(f"*{extension}"))
    if extension == ".obj":
        candidates = [path for path in candidates
                      if _obj_material_libraries_exist(path)]
        units = float(settings.get("asset_units_to_meters", 1.0))
        candidates = [
            path for path in candidates
            if (_obj_asset_bounds(str(path.resolve()), path.stat().st_size,
                                  path.stat().st_mtime_ns, units)[0][1]
                - _obj_asset_bounds(str(path.resolve()), path.stat().st_size,
                                    path.stat().st_mtime_ns, units)[0][0] >= 0.4)
        ]
    if not candidates:
        raise FileNotFoundError(
            f"障碍物资产目录没有满足最小高度要求的 {extension} 文件: {asset_directory}")
    return str(candidates[int(rng.integers(len(candidates)))].resolve())


def _asset_descriptor(asset, radius, height, settings):
    """解析 OBJ 资产的尺寸并返回障碍物描述所需的变换信息。"""
    if not asset or Path(asset).suffix.lower() != ".obj":
        return None, None, None, radius, height
    units = float(settings.get("asset_units_to_meters", 1.0))
    asset_path = Path(asset)
    stat = asset_path.stat()
    bounds, minimum, maximum = _obj_asset_bounds(
        str(asset_path.resolve()), stat.st_size, stat.st_mtime_ns, units)
    model_bounds, raw_minimum, raw_maximum = _obj_asset_bounds(
        str(asset_path.resolve()), stat.st_size, stat.st_mtime_ns, 1.0)
    model_extent = maximum - minimum
    model_radius = 0.5 * float(np.linalg.norm(model_extent[[0, 2]]))
    uniform_scale = max(0.41 / max(float(model_extent[1]), 1e-9),
                        min(1.0, radius / max(model_radius, 1e-9)))
    asset_extent = (model_extent * uniform_scale).tolist()
    transform = {
        "scale": uniform_scale * units,
        "translation_y": -model_bounds[0] * uniform_scale * units,
        "height_m": float(model_extent[1]) * uniform_scale,
        "units_to_meters": units,
    }
    raw_model_radius_m = 0.5 * float(np.linalg.norm(
        ((raw_maximum - raw_minimum) * units)[[0, 2]]))
    radius = max(radius, raw_model_radius_m * uniform_scale,
                 model_radius * uniform_scale)
    height = max(height, float(model_extent[1]) * uniform_scale)
    return bounds, asset_extent, transform, radius, height


def scenario_obstacles(scenario, points, config, seed):
    """依据路线和场景配置生成可复现障碍代理描述。"""
    settings = config.get("navigation_scenarios", {})
    route = np.asarray(points, dtype=np.float64)
    if scenario == "edge_follow":
        return []
    if len(route) < 2:
        raise ValueError("生成障碍物至少需要两个路线点")
    lengths = np.linalg.norm(np.diff(route[:, [0, 2]], axis=0), axis=1)
    total_length = float(lengths.sum())
    if total_length <= 1e-8:
        raise ValueError("路线水平长度为零，无法布置障碍物")
    fraction = float(settings.get("placement_fraction", 0.55))
    target = np.clip(fraction, 0.0, 1.0) * total_length
    segment_index = min(int(np.searchsorted(np.cumsum(lengths), target, side="right")),
                        len(route) - 2)
    tangent = route[segment_index + 1, [0, 2]] - route[segment_index, [0, 2]]
    tangent /= max(float(np.linalg.norm(tangent)), 1e-12)
    forward = tangent
    left = np.array([-forward[1], forward[0]])
    fraction = float(settings.get("placement_fraction", 0.55))
    center = point_at_route_fraction(route, fraction)
    radius = float(settings.get("proxy_radius_m", 0.35))
    height = float(settings.get("proxy_height_m", 1.0))
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("障碍代理半径必须是有限正数")
    if not math.isfinite(height) or height <= 0.4:
        raise ValueError("障碍代理高度必须大于 0.4 米")
    rng = np.random.default_rng(int(seed))
    positions = [center]
    if scenario == "obstacle_goal_bypass":
        positions = [point_at_route_fraction(
            route, settings.get("goal_obstacle_fraction", 0.85))]
    elif scenario == "near_obstacle_avoid":
        center = point_at_route_fraction(
            route, settings.get("near_obstacle_fraction", 0.45))
        lateral_offset = float(settings.get("near_obstacle_lateral_offset_m", 0.8))
        positions = [center + np.array([left[0], 0.0, left[1]]) * lateral_offset]
    elif scenario == "narrow_passage_detour":
        agent_width = float(config.get("navmesh", {}).get("agent_width_m", 0.75))
        requested = str(settings.get("passage_classification", "random"))
        if requested not in ("random", "passable", "bypass", "scheduled"):
            raise ValueError("passage_classification 必须是 random、passable、bypass 或 scheduled")
        if requested == "scheduled":
            schedule = settings.get("passage_schedule", [])
            batch_index = int(config.get("generation", {}).get("batch_index", 0))
            if not schedule or any(item not in ("passable", "bypass") for item in schedule):
                raise ValueError("passage_schedule 必须是非空的 passable/bypass 列表")
            requested = str(schedule[batch_index % len(schedule)])
        classification = requested if requested != "random" else (
            "bypass" if bool(rng.integers(0, 2)) else "passable")
        if classification == "bypass":
            free_width = rng.uniform(max(0.0, agent_width - 0.3), agent_width + 0.5)
        else:
            free_width = rng.uniform(agent_width + 0.5, agent_width + 2.0)
        center_separation = free_width + 2.0 * radius
        lateral = np.array([left[0], 0.0, left[1]]) * (center_separation / 2.0)
        positions = [center - lateral, center + lateral]

    asset = _asset_path(settings, rng)
    asset_bounds, asset_extent, asset_transform, radius, height = _asset_descriptor(
        asset, radius, height, settings)
    trigger_distance = float(settings.get("trigger_distance_m", 2.0))
    jitter_limit = float(settings.get("placement_jitter_m", 0.0))
    descriptors = []
    for index, position in enumerate(positions):
        jitter = rng.uniform(-jitter_limit, jitter_limit)
        location = np.asarray(position, dtype=np.float64).copy()
        location[[0, 2]] += forward * jitter
        route_distance = distance_to_polyline(location, route)
        triggered = route_distance <= trigger_distance + radius
        descriptors.append({
            "type": "navigation_proxy", "scenario": scenario, "index": index,
            "center": location.tolist(), "radius_m": radius, "height_m": height,
            "trigger_distance_m": trigger_distance, "active": True,
            "triggered": triggered, "route_distance_m": route_distance,
            "asset_path": asset, "asset_vertical_bounds_m": asset_bounds,
            "asset_extent_m": asset_extent, "asset_transform": asset_transform,
            "footprint_radius_m": radius,
            **({"passage_clear_width_m": float(free_width),
               "passage_classification": classification,
               "passage_tag": ("narrow_passage_bypass" if classification == "bypass"
                               else "narrow_passage_detour")}
               if scenario == "narrow_passage_detour" else {}),
        })
    if scenario == "narrow_passage_detour":
        actual_gap = float(np.linalg.norm(
            np.asarray(positions[0][[0, 2]]) - np.asarray(positions[1][[0, 2]]))
            - 2.0 * radius)
        for descriptor in descriptors:
            descriptor["actual_passage_clear_width_m"] = actual_gap
    return descriptors


def vary_scenario_placement_candidate(config, scenario, seed):
    """为一次布局重试生成可复现且覆盖不同路线区段的放置参数。"""
    candidate = copy.deepcopy(config)
    settings = candidate.setdefault("navigation_scenarios", {})
    rng = np.random.default_rng(int(seed))
    if scenario == "obstacle_goal_bypass":
        settings["goal_obstacle_fraction"] = float(rng.uniform(0.68, 0.92))
    elif scenario == "near_obstacle_avoid":
        settings["near_obstacle_fraction"] = float(rng.uniform(0.25, 0.75))
        base_offset = abs(float(settings.get("near_obstacle_lateral_offset_m", 0.8)))
        settings["near_obstacle_lateral_offset_m"] = base_offset * (
            -1.0 if rng.integers(0, 2) else 1.0)
    else:
        settings["placement_fraction"] = float(rng.uniform(0.25, 0.75))
    settings["placement_jitter_m"] = max(
        float(settings.get("placement_jitter_m", 0.1)), 0.25)
    return candidate


__all__ = ["distance_to_polyline", "point_at_route_fraction", "scenario_obstacles",
           "vary_scenario_placement_candidate"]
