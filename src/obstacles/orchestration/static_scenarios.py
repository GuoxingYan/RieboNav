# 中文说明：编排静态障碍物绕行与沿 NavMesh 边界行驶场景。
"""编排静态障碍物绕行与沿 NavMesh 边界行驶场景。"""

import math

import numpy as np


def _route_obstacles_are_clear(route, obstacle_values, spacing_m=0.05):
    """密集检查完整路线是否始终位于障碍物膨胀安全半径之外。"""
    route = np.asarray(route, dtype=np.float64)
    values = np.asarray(obstacle_values, dtype=np.float64).reshape(-1, 4)
    for first, second in zip(route[:-1], route[1:]):
        count = max(1, int(math.ceil(np.linalg.norm(
            second[[0, 2]] - first[[0, 2]]) / spacing_m)))
        samples = np.linspace(first, second, count + 1)
        if len(values) and np.any(
                np.linalg.norm(samples[:, None, [0, 2]]
                               - values[None, :, [0, 2]], axis=2)
                <= values[None, :, 3]):
            return False
    return True


def build_obstacle_scenario(pathfinder, points, obstacles, config, route_planner):
    """使用统一 A* 为多个代理障碍重新规划，并计算每个障碍的规划净距。"""
    from src.obstacles.scenarios import gate_is_passable

    points = np.asarray(points, dtype=np.float64)
    settings = config.get("navigation_scenarios", {})
    requested_obstacles = list(obstacles)
    obstacles = [item for item in requested_obstacles if item.get("triggered")]
    if not obstacles:
        return points.astype(np.float32), requested_obstacles
    if any(not item.get("triggered") for item in requested_obstacles):
        raise RuntimeError("窄通道障碍触发距离设置不一致，未能形成完整双障碍门洞")
    safe_radius = float(config["navmesh"]["agent_width_m"]) / 2.0 + float(
        settings.get("safety_margin_m", 0.25))
    smoothing_margin = float(settings.get("trajectory_smoothing_margin_m", 0.0))
    resolution = float(settings.get("grid_resolution_m", 0.15))
    route = points.astype(np.float32)
    if len(obstacles) > 1:
        gap = float(np.linalg.norm(np.asarray(obstacles[0]["center"])[[0, 2]]
                                   - np.asarray(obstacles[1]["center"])[[0, 2]]))
        free_gap = gap - float(obstacles[0]["radius_m"]) - float(obstacles[1]["radius_m"])
        passable = obstacles[0].get("passage_classification") == "passable"
        if passable:
            for item in requested_obstacles:
                item["triggered"] = False
            return route, requested_obstacles

    centers = np.asarray([item["center"] for item in obstacles], dtype=np.float64)
    cumulative = np.concatenate(([0.0], np.cumsum(np.linalg.norm(
        np.diff(route[:, [0, 2]], axis=0), axis=1))))
    projections = []
    approach = float(settings.get("detour_approach_m", 0.75))
    for item, center in zip(obstacles, centers):
        best = (math.inf, 0.0)
        nearby = []
        for index, (first, second) in enumerate(zip(route[:-1], route[1:])):
            delta = second[[0, 2]] - first[[0, 2]]
            ratio = float(np.clip(np.dot(center[[0, 2]] - first[[0, 2]], delta)
                                  / max(float(np.dot(delta, delta)), 1e-12), 0.0, 1.0))
            projected = first[[0, 2]] + ratio * delta
            distance = float(np.linalg.norm(center[[0, 2]] - projected))
            station = cumulative[index] + ratio * float(np.linalg.norm(delta))
            if distance <= float(item["radius_m"]) + safe_radius + smoothing_margin + approach:
                nearby.append(station)
            if distance < best[0]:
                best = (distance, station)
        projections.extend(nearby or [best[1]])
    # 局部替换段必须延伸到障碍物完整膨胀净距之外，否则 A* 起终点
    # 会被强制还原为原路线上的不安全点，最终整条路线检查必然拒绝。
    local_extent = max(float(item["radius_m"]) for item in obstacles) + safe_radius \
        + smoothing_margin + float(settings.get("detour_approach_m", 0.75)) \
        + resolution * math.sqrt(2.0)
    start_distance = max(0.0, min(projections) - local_extent)
    end_distance = min(float(cumulative[-1]), max(projections) + local_extent)
    if end_distance - start_distance < resolution * 2:
        raise RuntimeError("障碍附近的路线长度不足，无法构造局部绕行段")

    def interpolate(distance):
        """按累计里程插值获取局部替换段的准确连接点。"""
        index = min(int(np.searchsorted(cumulative, distance, side="right") - 1),
                    len(route) - 2)
        ratio = (distance - cumulative[index]) / max(
            float(cumulative[index + 1] - cumulative[index]), 1e-12)
        return route[index] + ratio * (route[index + 1] - route[index])

    local_route = np.vstack([interpolate(start_distance),
                             *[route[index] for index in range(1, len(route) - 1)
                               if start_distance < cumulative[index] < end_distance],
                             interpolate(end_distance)])
    obstacle_values = [
        list(item["center"]) + [float(item["radius_m"]) + smoothing_margin]
        for item in obstacles]
    base_corridor = float(settings.get("corridor_width_m", 4.0))
    corridor_widths = []
    for candidate in (base_corridor, base_corridor + 2.0, base_corridor * 2.0):
        if candidate > 0 and all(abs(candidate - value) > 1e-6
                                 for value in corridor_widths):
            corridor_widths.append(candidate)
    obstacle_route = None
    search_attempts = []
    for corridor_width in corridor_widths:
        obstacle_route = route_planner(
            pathfinder, local_route[0], local_route[-1], obstacle_values,
            safe_radius, resolution, int(settings.get("max_search_cells", 250000)),
            local_route, corridor_width)
        search_attempts.append({"corridor_width_m": corridor_width,
                                "route_found": obstacle_route is not None})
        if obstacle_route is not None:
            break
    if obstacle_route is None:
        error = RuntimeError("临时障碍物附近没有找到满足净距的 NavMesh 绕行路线")
        error.diagnostics = {
            "stage": "astar", "corridor_attempts": search_attempts,
            "obstacles": [{"center": item["center"],
                           "radius_m": item["radius_m"]} for item in obstacles],
            "physical_clearance_m": safe_radius,
            "smoothing_margin_m": smoothing_margin,
            "local_route_length_m": float(np.linalg.norm(
                np.diff(local_route[:, [0, 2]], axis=0), axis=1).sum()),
        }
        raise error
    prefix = np.asarray([point for point, distance in zip(route, cumulative)
                         if distance < start_distance], dtype=np.float32).reshape(-1, 3)
    suffix = np.asarray([point for point, distance in zip(route, cumulative)
                         if distance > end_distance], dtype=np.float32).reshape(-1, 3)
    obstacle_constraints = np.asarray([
        list(item["center"]) + [float(item["radius_m"]) + safe_radius
                                 + smoothing_margin]
        for item in obstacles], dtype=np.float64)
    route = np.vstack([prefix, obstacle_route, suffix]).astype(np.float32)
    if not _route_obstacles_are_clear(route, obstacle_constraints):
        distances = []
        for item in obstacles:
            center = np.asarray(item["center"], dtype=np.float64)[[0, 2]]
            minimum = float(np.linalg.norm(route[:, [0, 2]] - center, axis=1).min())
            required = (float(item["radius_m"]) + safe_radius
                        + smoothing_margin)
            distances.append({"center": item["center"],
                              "actual_min_center_distance_m": minimum,
                              "required_center_distance_m": required})
        error = RuntimeError("拼接后的完整绕行路线未满足障碍物净距")
        error.diagnostics = {
            "stage": "route_join_clearance",
            "corridor_attempts": search_attempts,
            "obstacle_clearances": distances,
        }
        raise error
    for item in obstacles:
        item["trajectory_smoothing_margin_m"] = smoothing_margin
        item["planning_clearance_radius_m"] = (
            float(item["radius_m"]) + safe_radius + smoothing_margin)
        item["detour_search_attempts"] = len(search_attempts)
        item["detour_corridor_attempts"] = search_attempts
    return route, requested_obstacles


def build_edge_follow_scenario(pathfinder, points, config, *, include_connectors=True):
    """向可行区域内侧偏移边界，可交给运动规划器在里程预算内选择两端接缝。"""
    settings = config.get("navigation_scenarios", {})
    distance = float(settings.get("edge_distance_m", 0.6))
    spacing = float(settings.get("edge_sample_spacing_m", 0.5))
    if distance <= 0 or spacing <= 0:
        raise ValueError("edge-follow 距离和采样间隔必须为正数")
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        raise RuntimeError("edge-follow 路线至少需要两个点")
    island = int(pathfinder.get_island(points[0]))
    vertices = np.asarray(pathfinder.build_navmesh_vertices(island), dtype=np.float64)
    triangles = vertices.reshape(-1, 3, 3)
    edge_counts = {}
    for triangle in triangles:
        for first, second, opposite in ((triangle[0], triangle[1], triangle[2]),
                                        (triangle[1], triangle[2], triangle[0]),
                                        (triangle[2], triangle[0], triangle[1])):
            key = tuple(sorted((tuple(np.round(first[[0, 2]], 3)),
                                tuple(np.round(second[[0, 2]], 3)))))
            edge_counts.setdefault(key, (first.copy(), second.copy(), opposite.copy(), 0))
            stored = edge_counts[key]
            edge_counts[key] = (*stored[:3], stored[3] + 1)
    boundary_edges = []
    for first, second, opposite, count in edge_counts.values():
        if count != 1:
            continue
        direction = second[[0, 2]] - first[[0, 2]]
        length = float(np.linalg.norm(direction))
        if length <= 1e-4:
            continue
        inward = np.array([-direction[1], direction[0]]) / length
        midpoint = (first[[0, 2]] + second[[0, 2]]) / 2.0
        if np.dot(opposite[[0, 2]] - midpoint, inward) < 0:
            inward *= -1.0
        boundary_edges.append((first, second, inward, midpoint))
    if not boundary_edges:
        raise RuntimeError("当前 NavMesh 连通岛没有可用于 edge-follow 的边界边")
    adjacency = {}
    edge_data = {}
    for first, second, inward, _ in boundary_edges:
        first_key = tuple(np.round(first[[0, 2]], 3))
        second_key = tuple(np.round(second[[0, 2]], 3))
        adjacency.setdefault(first_key, []).append(second_key)
        adjacency.setdefault(second_key, []).append(first_key)
        edge_data[frozenset((first_key, second_key))] = (first, second, inward)
    start_key = min(adjacency, key=lambda key: min(
        float(np.linalg.norm(np.asarray(key) - point[[0, 2]])) for point in points))
    boundary_path = [start_key]
    previous_key = None
    current_key = start_key
    target_length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    travelled = 0.0
    while travelled < target_length and len(boundary_path) <= len(adjacency) * 2:
        candidates = [key for key in adjacency[current_key] if key != previous_key]
        if not candidates:
            break
        if previous_key is None:
            next_key = min(candidates, key=lambda key: float(np.linalg.norm(
                np.asarray(key) - points[0][[0, 2]])))
        else:
            incoming = np.asarray(current_key) - np.asarray(previous_key)
            next_key = max(candidates, key=lambda key: float(np.dot(
                incoming, np.asarray(key) - np.asarray(current_key))))
        travelled += float(np.linalg.norm(np.asarray(next_key) - np.asarray(current_key)))
        previous_key, current_key = current_key, next_key
        boundary_path.append(current_key)
        if current_key == start_key and travelled < target_length:
            boundary_path.pop()
            previous_key, current_key = current_key, next_key
            break
    result = []
    for first_key, second_key in zip(boundary_path[:-1], boundary_path[1:]):
        first, second, inward = edge_data[frozenset((first_key, second_key))]
        direction = second[[0, 2]] - first[[0, 2]]
        if tuple(np.round(first[[0, 2]], 3)) != first_key:
            first, second = second, first
        edge_length = float(np.linalg.norm(direction))
        inset = min(distance, edge_length * 0.45)
        count = max(1, int(math.ceil(max(0.0, edge_length - 2.0 * inset) / spacing)))
        for ratio in np.linspace(inset / edge_length,
                                 1.0 - inset / edge_length, count + 1)[:-1]:
            boundary = first + ratio * (second - first)
            candidate = boundary.copy()
            candidate[[0, 2]] += inward * distance
            snapped = np.asarray(pathfinder.snap_point(
                candidate.astype(np.float32)), dtype=np.float64)
            if not pathfinder.is_navigable(snapped.astype(np.float32), 0.15):
                raise RuntimeError("edge-follow 偏移后无法保持在 NavMesh 可行区域")
            result.append(snapped)
    route = np.asarray(result, dtype=np.float32)
    if len(route) < 2:
        raise RuntimeError("edge-follow 未生成有效边界轨迹")
    connected = [route[0]]
    for first, second in zip(route[:-1], route[1:]):
        count = max(1, int(math.ceil(float(np.linalg.norm(
            second[[0, 2]] - first[[0, 2]])) / 0.1)))
        samples = np.linspace(first, second, count + 1)
        if all(pathfinder.is_navigable(point.astype(np.float32), 0.15)
               for point in samples):
            connected.append(second)
            continue
        if not hasattr(pathfinder, "find_path"):
            raise RuntimeError("edge-follow 采样段未通过 NavMesh 检查")
        import habitat_sim as hs

        connector = hs.ShortestPath()
        connector.requested_start = first.astype(np.float32)
        connector.requested_end = second.astype(np.float32)
        if not pathfinder.find_path(connector):
            raise RuntimeError("edge-follow 边界拐角之间没有 NavMesh 连接")
        connected.extend(np.asarray(connector.points, dtype=np.float32)[1:])
    boundary_route = np.asarray(connected, dtype=np.float32)
    if not include_connectors or not hasattr(pathfinder, "find_path"):
        return boundary_route
    endpoints = (points[0].astype(np.float32), points[-1].astype(np.float32))
    anchored = [endpoints[0]]
    for start, end in ((endpoints[0], boundary_route[0]),
                       (boundary_route[-1], endpoints[1])):
        import habitat_sim as hs

        connector = hs.ShortestPath()
        connector.requested_start = start
        connector.requested_end = end
        if not pathfinder.find_path(connector):
            raise RuntimeError("edge-follow 边界路线无法连接到采集轨迹端点")
        segment = np.asarray(connector.points, dtype=np.float32)
        if np.linalg.norm(segment[0] - anchored[-1]) > 1e-4:
            anchored.extend(segment)
        else:
            anchored.extend(segment[1:])
        if np.array_equal(start, endpoints[0]):
            anchored.extend(boundary_route[1:])
    return np.asarray(anchored, dtype=np.float32)


__all__ = ["build_obstacle_scenario", "build_edge_follow_scenario"]
