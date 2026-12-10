"""实现不依赖 Habitat 渲染器的机器人静态障碍绕行规划。"""

import heapq
import math
from functools import lru_cache

import numpy as np


def _cell(point, origin_xz, resolution):
    """将世界坐标转换为二维栅格单元索引。"""
    return tuple(np.rint((np.asarray(point)[[0, 2]] - origin_xz) / resolution).astype(int))


def _world(cell, origin_xz, y, resolution):
    """将二维栅格单元索引转换回带高度的世界坐标。"""
    xz = origin_xz + np.asarray(cell, dtype=np.float64) * resolution
    return np.array([xz[0], y, xz[1]], dtype=np.float64)


def astar(pathfinder, start, goal, obstacle_center, blocked_radius, resolution,
          max_expansions, corridor_points, corridor_width):
    """在 NavMesh 可行单元上搜索八邻接路径，障碍圆盘连代理净距一起膨胀。"""
    bounds = np.asarray(pathfinder.get_bounds(), dtype=np.float64)
    origin = bounds[0, [0, 2]]
    shape = np.ceil((bounds[1, [0, 2]] - origin) / resolution).astype(int) + 1
    start_cell, goal_cell = _cell(start, origin, resolution), _cell(goal, origin, resolution)
    obstacle_values = np.asarray(obstacle_center, dtype=np.float64).reshape(-1, 4)
    obstacle_xz = obstacle_values[:, [0, 2]]
    obstacle_radii = obstacle_values[:, 3]
    corridor = np.asarray(corridor_points, dtype=np.float64)[:, [0, 2]]
    neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1),
                 (1, -1), (1, 0), (1, 1))

    @lru_cache(maxsize=250000)
    def usable(cell):
        """判断一个栅格单元是否在走廊、净距和 NavMesh 约束内。"""
        if not (0 <= cell[0] < shape[0] and 0 <= cell[1] < shape[1]):
            return False
        point = _world(cell, origin, float(start[1]), resolution)
        nearest_route_distance = math.inf
        for first, second in zip(corridor[:-1], corridor[1:]):
            delta = second - first
            fraction = np.clip(np.dot(point[[0, 2]] - first, delta)
                               / max(float(np.dot(delta, delta)), 1e-12), 0.0, 1.0)
            nearest_route_distance = min(nearest_route_distance, float(np.linalg.norm(
                point[[0, 2]] - (first + fraction * delta))))
        if nearest_route_distance > corridor_width:
            return False
        if np.any(np.linalg.norm(point[[0, 2]] - obstacle_xz, axis=1)
                  <= blocked_radius + obstacle_radii):
            return False
        snapped = np.asarray(pathfinder.snap_point(point.astype(np.float32)), dtype=np.float64)
        return (np.linalg.norm(snapped[[0, 2]] - point[[0, 2]]) <= resolution * 1.5
                and pathfinder.is_navigable(snapped.astype(np.float32), 0.15))

    def nearest(cell):
        """将贴近栅格边界的起终点吸附到附近可用单元。"""
        candidates = []
        radius = max(1, int(math.ceil(1.0 / resolution)))
        for dx in range(-radius, radius + 1):
            for dz in range(-radius, radius + 1):
                candidate = (cell[0] + dx, cell[1] + dz)
                if usable(candidate):
                    candidates.append((dx * dx + dz * dz, candidate))
        if not candidates:
            return None
        return min(candidates)[1]

    start_cell, goal_cell = nearest(start_cell), nearest(goal_cell)
    if start_cell is None or goal_cell is None:
        return None
    frontier = [(0.0, start_cell)]
    came_from = {start_cell: None}
    costs = {start_cell: 0.0}
    expansions = 0
    while frontier and expansions < max_expansions:
        _, current = heapq.heappop(frontier)
        if current == goal_cell:
            cells = [current]
            while came_from[cells[-1]] is not None:
                cells.append(came_from[cells[-1]])
            cells.reverse()
            points = [np.asarray(pathfinder.snap_point(
                _world(cell, origin, float(start[1]), resolution).astype(np.float32)),
                dtype=np.float64) for cell in cells]
            points[0] = np.asarray(start, dtype=np.float64)
            points[-1] = np.asarray(goal, dtype=np.float64)
            points = np.asarray(points, dtype=np.float32)
            simplified = [points[0]]
            previous_direction = None
            for first, second in zip(points, points[1:]):
                direction = np.sign((second - first)[[0, 2]]).astype(int)
                if previous_direction is not None and not np.array_equal(
                        direction, previous_direction):
                    simplified.append(first)
                previous_direction = direction
            simplified.append(points[-1])
            simplified[0] = np.asarray(start, dtype=np.float32)
            simplified[-1] = np.asarray(goal, dtype=np.float32)
            simplified = np.asarray(simplified, dtype=np.float32)

            def segment_is_safe(first, second):
                """验证简化后的直线仍满足 NavMesh 和障碍物净距。"""
                distance = float(np.linalg.norm(second[[0, 2]] - first[[0, 2]]))
                count = max(1, int(math.ceil(distance / max(resolution * 0.5, 1e-3))))
                start_island = None
                get_island = getattr(pathfinder, "get_island", None)
                if get_island is not None:
                    start_island = get_island(
                        np.asarray(start, dtype=np.float32))
                for sample in np.linspace(first, second, count + 1):
                    sample32 = sample.astype(np.float32)
                    same_island = (start_island is None
                                   or get_island(sample32) == start_island)
                    if not pathfinder.is_navigable(sample32, 0.15) or not same_island:
                        return False
                    if np.any(np.linalg.norm(sample[[0, 2]] - obstacle_xz, axis=1)
                              <= blocked_radius + obstacle_radii):
                        return False
                return True

            if all(segment_is_safe(first, second)
                   for first, second in zip(simplified, simplified[1:])):
                return simplified
            # 保留栅格级路径，避免为了减少航点而生成穿过障碍安全圆的长线段。
            return points
        expansions += 1
        for dx, dz in neighbors:
            neighbor = (current[0] + dx, current[1] + dz)
            if not usable(neighbor):
                continue
            step = resolution * (math.sqrt(2.0) if dx and dz else 1.0)
            new_cost = costs[current] + step
            if new_cost >= costs.get(neighbor, math.inf):
                continue
            costs[neighbor] = new_cost
            came_from[neighbor] = current
            heuristic = resolution * math.hypot(goal_cell[0] - neighbor[0],
                                                goal_cell[1] - neighbor[1])
            heapq.heappush(frontier, (new_cost + heuristic, neighbor))
    return None


def plan_around_synthetic_obstacle(pathfinder, original_points, config):
    """在原路线中段放置圆柱 footprint，并在触发时生成绕行折线。"""
    settings = config.get("avoidance", {})
    if not settings.get("enabled", False):
        return np.asarray(original_points, dtype=np.float32), None
    points = np.asarray(original_points, dtype=np.float64)
    segment_lengths = np.linalg.norm(np.diff(points[:, [0, 2]], axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    total = float(cumulative[-1])
    if total <= 0:
        raise RuntimeError("原始路线长度为零，无法放置避障物")
    target_distance = total * float(settings.get("placement_fraction", 0.5))
    segment = min(int(np.searchsorted(cumulative, target_distance, side="right") - 1),
                  len(points) - 2)
    ratio = (target_distance - cumulative[segment]) / max(segment_lengths[segment], 1e-9)
    center = points[segment] + ratio * (points[segment + 1] - points[segment])
    radius = float(settings["obstacle_radius_m"])
    height = float(settings["obstacle_height_m"])
    trigger = float(settings["trigger_distance_m"])
    if height <= 0.5 or radius <= 0:
        raise ValueError("避障物高度必须大于 0.5 m，半径必须为正数")
    route_distance = 0.0
    center_xz = center[[0, 2]]
    route_distance = min(float(np.linalg.norm(
        center_xz - (first[[0, 2]] + np.clip(np.dot(
            center_xz - first[[0, 2]], second[[0, 2]] - first[[0, 2]]) /
            max(float(np.dot(second[[0, 2]] - first[[0, 2]],
                             second[[0, 2]] - first[[0, 2]])), 1e-12), 0.0, 1.0) *
            (second[[0, 2]] - first[[0, 2]]))))
        for first, second in zip(points[:-1], points[1:]))
    triggered = bool(settings.get("force", False) or route_distance <= trigger + radius)
    descriptor = {"type": "procedural_cylinder", "center": center.tolist(),
                  "radius_m": radius, "height_m": height,
                  "trigger_distance_m": trigger, "triggered": triggered,
                  "placement_fraction": float(settings.get("placement_fraction", 0.5))}
    if not triggered:
        return points.astype(np.float32), descriptor
    safe_radius = float(config["navmesh"]["agent_width_m"]) / 2.0 + float(
        settings.get("safety_margin_m", 0.2))
    route = astar(pathfinder, points[0], points[-1], [list(center) + [radius]],
                  safe_radius + float(settings["grid_resolution_m"]) * math.sqrt(2.0),
                  float(settings["grid_resolution_m"]),
                  int(settings["max_search_cells"]), points,
                  float(settings.get("corridor_width_m", 4.0)))
    if route is None:
        raise RuntimeError("临时障碍物附近没有找到满足净距的 NavMesh 绕行路线")
    descriptor["planning_clearance_radius_m"] = radius + safe_radius
    descriptor["detour_waypoints"] = len(route)
    return route, descriptor


def plan_around_obstacles(pathfinder, points, obstacles, config):
    """保留原导航导出，转交障碍物场景编排能力执行路径重规划。"""
    from src.obstacles.orchestration import build_obstacle_scenario

    return build_obstacle_scenario(
        pathfinder, points, obstacles, config, astar)


__all__ = ["astar", "plan_around_obstacles",
           "plan_around_synthetic_obstacle"]
