"""规划沿边路线的进出接缝，让贴边段与两端连接共用里程和运动约束。"""

import math

import numpy as np

from src.navigation.camera_prior import load_camera_trajectory, route_within_camera_buffer
from src.navigation.motion_primitives import motion_smoothness
from src.navigation.planner import (_path_endpoint_tangent, _path_length, _shortest_path,
                                    _smooth_navmesh_connector, build_motion,
                                    frames_within_navmesh)
from src.obstacles.orchestration import build_edge_follow_scenario


def _simplify_boundary(pathfinder, points, tolerance):
    """去除相邻网格面法线变化造成的锯齿，只合并偏差受限且可通行的线段。"""
    result = [points[0]]
    start = 0
    while start < len(points) - 1:
        last = start + 1
        for end in range(start + 2, len(points)):
            delta = points[end] - points[start]
            offsets = points[start + 1:end] - points[start]
            ratios = np.clip(offsets @ delta / max(1e-9, delta @ delta), 0.0, 1.0)
            if np.max(np.linalg.norm(offsets - ratios[:, None] * delta, axis=1)) > tolerance:
                break
            count = max(1, math.ceil(np.linalg.norm(delta) / 0.05))
            if all(pathfinder.is_navigable(p.astype(np.float32), 0.15)
                   for p in np.linspace(points[start], points[end], count + 1)):
                last = end
        result.append(points[last])
        start = last
    return np.asarray(result)


def _edge_candidates(pathfinder, points, boundary, minimum, maximum):
    """双向选择边界子段，复用端点测地连接，优先持续贴边、少折返的组合。"""
    stations = np.r_[0., np.cumsum(np.linalg.norm(np.diff(boundary, axis=0), axis=1))]
    # 端点组合按里程均匀抽取，限制每条原始边界最多查询 64 条测地连接。
    indices = np.unique(np.searchsorted(stations, np.linspace(0., stations[-1], 32)))
    starts, ends = {}, {}
    for index in indices:
        try:
            starts[index] = _shortest_path(pathfinder, points[0], boundary[index])
            ends[index] = _shortest_path(pathfinder, boundary[index], points[-1])
        except RuntimeError:
            continue
    target = _path_length(points)
    options = []
    for i, first in starts.items():
        for j, last in ends.items():
            span = abs(stations[j] - stations[i])
            total = _path_length(first) + span + _path_length(last)
            if span < min(3.0, target * 0.1) or not minimum <= total <= maximum:
                continue
            middle = boundary[min(i, j):max(i, j) + 1]
            if i > j:
                middle = middle[::-1]
            route = np.vstack((first[:-1], middle, last[1:]))
            delta = np.diff(middle[:, [0, 2]], axis=0)
            yaw = np.unwrap(np.arctan2(delta[:, 0], delta[:, 1]))
            turn = np.abs(np.diff(yaw)).sum()
            alignment = 0.0
            for a, b in ((first, middle), (middle, last)):
                if _path_length(a) > 1e-5 and _path_length(b) > 1e-5:
                    alignment += _path_endpoint_tangent(a, True) @ _path_endpoint_tangent(b, False)
            # 只用于候选排序，最终逐帧检查里程、可行域和采集范围。
            cost = abs(total - target) / 4 - span + 1.2 * turn - 3 * alignment
            options.append((cost, route))
    for _, route in sorted(options, key=lambda item: item[0]):
        yield route


def build_edge_follow_motion(pathfinder, points, config):
    """保留原有采集端点，在有效沿边段和接缝一起平滑后验收实际运动帧。"""
    motion = config["motion"]
    smooth = motion.get("smooth_navmesh_corners", True)
    edge = build_edge_follow_scenario(pathfinder, points, config, include_connectors=not smooth)
    if not smooth:
        return edge, build_motion(pathfinder, edge, config)
    offset = float(config["navigation_scenarios"].get("edge_distance_m", 0.6))
    boundary = _simplify_boundary(pathfinder, edge, offset / 2)
    minimum, maximum = 0.0, math.inf
    if motion.get("generation_profile", "rich") == "rich":
        minimum = float(motion.get("min_generated_route_length_m", 50.0))
        maximum = float(motion.get("max_generated_route_length_m", 100.0))
    prior = load_camera_trajectory(config)
    buffer = config["navigation"].get("camera_trajectory_buffer_m", 0.0)
    best = None
    feasible = 0
    for route in _edge_candidates(pathfinder, points, boundary, minimum, maximum):
        try:
            route = _smooth_navmesh_connector(pathfinder, route, config,
                                              simplify=False, follow_ground=True)
            frames = build_motion(pathfinder, route, config, preserve_shape=True)
        except RuntimeError:
            continue
        positions = np.asarray([frame[0] for frame in frames])
        if (minimum <= _path_length(positions) <= maximum
                and frames_within_navmesh(pathfinder, frames)
                and route_within_camera_buffer(positions, prior, buffer)
                and route_within_camera_buffer(route, prior, buffer)):
            # 贴边会替换原有动作，必须比较最终进出边界的接缝，不能用原模板的转角代替。
            stats = motion_smoothness(frames, float(motion["fps"]))
            cost = stats["in_place_turn_count"], stats["in_place_turn_duration_s"]
            feasible += 1
            if best is None or cost < best[0]:
                best = (cost, route, frames)
            if cost[0] == 0 or feasible >= 3:
                break
    if best is not None:
        return best[1].astype(np.float32), best[2]
    raise RuntimeError("沿边路线无法同时满足端点连接、里程、运动学和采集范围")
