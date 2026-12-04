"""导航测试场景选择、障碍资产几何解析与场景描述工具。"""

import json
import math
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np


SCENARIO_TAGS = {
    "obstacle_goal_bypass",
    "narrow_passage_detour",
    "edge_follow",
    "near_obstacle_avoid",
}
TAG_ORDER = (
    "in_place_rotation_minor", "in_place_rotation_moderate", "in_place_rotation_major",
    "curved_trajectory_minor", "curved_trajectory_moderate", "curved_trajectory_major",
    "straight_forward", "straight_backward", "elevation_change",
    "obstacle_goal_bypass", "narrow_passage_detour", "edge_follow",
    "near_obstacle_avoid",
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
    if succeeded and scenario in SCENARIO_TAGS:
        merged.add(scenario)
    return [tag for tag in TAG_ORDER if tag in merged]


def _glb_json(glb_bytes):
    """读取 GLB 容器中的 JSON chunk。"""
    if len(glb_bytes) < 20:
        raise ValueError("GLB 文件长度不足")
    magic, version, total_length = struct.unpack_from("<4sII", glb_bytes)
    if magic != b"glTF" or version != 2 or total_length > len(glb_bytes):
        raise ValueError("仅支持有效的 GLB 2.0 文件")
    chunk_length, chunk_type = struct.unpack_from("<I4s", glb_bytes, 12)
    if chunk_type != b"JSON" or 20 + chunk_length > total_length:
        raise ValueError("GLB 缺少有效 JSON chunk")
    return json.loads(glb_bytes[20:20 + chunk_length].decode("utf-8"))


def glb_vertical_bounds(glb_bytes):
    """从 GLB POSITION accessor 的边界元数据计算本地 Y 轴高度。"""
    payload = _glb_json(glb_bytes)
    accessor_indices = set()
    for mesh in payload.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            index = primitive.get("attributes", {}).get("POSITION")
            if index is not None:
                accessor_indices.add(int(index))
    bounds = [payload.get("accessors", [])[index]
              for index in accessor_indices
              if index < len(payload.get("accessors", []))]
    bounds = [item for item in bounds if "min" in item and "max" in item]
    if not bounds:
        raise ValueError("GLB POSITION accessor 缺少 min/max，无法校准尺寸")
    low = min(float(item["min"][1]) for item in bounds)
    high = max(float(item["max"][1]) for item in bounds)
    if not math.isfinite(low) or not math.isfinite(high) or high <= low:
        raise ValueError("GLB 垂直范围无效")
    return low, high


def scaled_asset_transform(low_y, high_y, minimum_height_m=0.41):
    """将资产等比放大到指定最小高度，并把底面校准至世界 Y=0。"""
    low_y, high_y, minimum_height_m = map(float, (low_y, high_y, minimum_height_m))
    if not all(math.isfinite(value) for value in (low_y, high_y, minimum_height_m)):
        raise ValueError("资产变换参数必须为有限数")
    if high_y <= low_y or minimum_height_m <= 0.4:
        raise ValueError("资产高度必须有效，目标高度必须大于 0.4 米")
    scale = max(1.0, minimum_height_m / (high_y - low_y))
    return {"scale": scale, "translation_y": -low_y * scale,
            "height_m": (high_y - low_y) * scale}


def obj_vertical_bounds(text, units_to_meters=1.0):
    """解析 OBJ 顶点的 Y 轴包围范围并换算到米。"""
    scale = float(units_to_meters)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("OBJ 单位换算比例必须为有限正数")
    vertices = []
    for line in text.splitlines():
        fields = line.strip().split()
        if len(fields) >= 4 and fields[0] == "v":
            vertex = [float(value) for value in fields[1:4]]
            if not all(math.isfinite(value) for value in vertex):
                raise ValueError("OBJ 顶点包含非有限坐标")
            vertices.append(vertex)
    if not vertices:
        raise ValueError("OBJ 文件没有有效顶点")
    values = np.asarray(vertices, dtype=np.float64) * scale
    low, high = float(values[:, 1].min()), float(values[:, 1].max())
    if high <= low:
        raise ValueError("OBJ 垂直范围无效")
    return (low, high), values.min(axis=0), values.max(axis=0)


@lru_cache(maxsize=128)
def _obj_asset_bounds(path_string, file_size, file_mtime_ns, units_to_meters):
    """按文件状态缓存 OBJ 尺寸解析结果，批次采样不重复扫描网格文本。"""
    path = Path(path_string)
    return obj_vertical_bounds(path.read_text(encoding="utf-8", errors="replace"),
                               units_to_meters)


def scenario_obstacles(scenario, points, config, seed):
    """依据路线和场景配置生成可复现障碍代理描述。"""
    settings = config.get("navigation_scenarios", {})
    route = np.asarray(points, dtype=np.float64)
    if scenario == "edge_follow":
        return []
    if len(route) < 2:
        raise ValueError("生成障碍物至少需要两个路线点")
    delta = route[-1, [0, 2]] - route[0, [0, 2]]
    norm = float(np.linalg.norm(delta))
    if norm <= 1e-8:
        raise ValueError("路线水平长度为零，无法布置障碍物")
    forward = delta / norm
    left = np.array([-forward[1], forward[0]])
    def point_at_fraction(fraction):
        """按累计行程比例在折线路线上插值。"""
        lengths = np.linalg.norm(np.diff(route[:, [0, 2]], axis=0), axis=1)
        total = float(lengths.sum())
        target = np.clip(float(fraction), 0.0, 1.0) * total
        if total <= 1e-8:
            return route[0].copy()
        index = min(int(np.searchsorted(np.cumsum(lengths), target, side="right")),
                    len(route) - 2)
        before = float(np.sum(lengths[:index]))
        ratio = (target - before) / max(float(lengths[index]), 1e-12)
        return route[index] + ratio * (route[index + 1] - route[index])

    fraction = float(settings.get("placement_fraction", 0.55))
    center = point_at_fraction(fraction)
    radius = float(settings.get("proxy_radius_m", 0.35))
    height = float(settings.get("proxy_height_m", 1.0))
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("障碍代理半径必须是有限正数")
    if not math.isfinite(height) or height <= 0.4:
        raise ValueError("障碍代理高度必须大于 0.4 米")
    offset = float(settings.get("gate_half_gap_m", 0.25))
    rng = np.random.default_rng(int(seed))
    descriptors = []
    positions = [center]
    if scenario == "obstacle_goal_bypass":
        fraction = float(settings.get("goal_obstacle_fraction", 0.85))
        center = point_at_fraction(fraction)
        positions = [center]
    if scenario == "near_obstacle_avoid":
        fraction = float(settings.get("near_obstacle_fraction", 0.45))
        center = point_at_fraction(fraction)
        lateral_offset = float(settings.get("near_obstacle_lateral_offset_m", 0.8))
        positions = [center + np.array([left[0], 0.0, left[1]]) * lateral_offset]
    if scenario == "narrow_passage_detour":
        center = point_at_fraction(float(settings.get("placement_fraction", 0.55)))
    if scenario == "narrow_passage_detour":
        lateral = np.array([left[0], 0.0, left[1]]) * offset
        positions = [center - lateral, center + lateral]
    asset_directory = settings.get("asset_directory")
    if asset_directory:
        from src.planning import resolve_path

        asset_directory = resolve_path(asset_directory)
        asset_format = str(settings.get("asset_format", "glb")).lower()
        extension = ".obj" if asset_format == "obj" else ".glb"
        candidates = sorted(Path(asset_directory).glob(f"*{extension}"))
        if extension == ".obj":
            units = float(settings.get("asset_units_to_meters", 1.0))
            valid_candidates = []
            for path in candidates:
                stat = path.stat()
                bounds, _, _ = _obj_asset_bounds(
                    str(path.resolve()), stat.st_size, stat.st_mtime_ns, units)
                if bounds[1] - bounds[0] >= 0.4:
                    valid_candidates.append(path)
            candidates = valid_candidates
        if not candidates:
            raise FileNotFoundError(
                f"障碍物资产目录没有满足最小高度要求的 {extension} 文件: {asset_directory}")
        asset = str(candidates[int(rng.integers(len(candidates)))].resolve())
    else:
        asset = settings.get("asset_path")
    asset_bounds = None
    asset_extent = None
    asset_transform_data = None
    if asset and Path(asset).suffix.lower() == ".obj":
        units = float(settings.get("asset_units_to_meters", 1.0))
        asset_path = Path(asset)
        stat = asset_path.stat()
        bounds, minimum, maximum = _obj_asset_bounds(
            str(asset_path.resolve()), stat.st_size, stat.st_mtime_ns, units)
        model_bounds, raw_minimum, raw_maximum = _obj_asset_bounds(
            str(asset_path.resolve()), stat.st_size, stat.st_mtime_ns, 1.0)
        asset_bounds = bounds
        model_extent = maximum - minimum
        model_radius = 0.5 * float(np.linalg.norm(model_extent[[0, 2]]))
        uniform_scale = max(0.41 / max(float(model_extent[1]), 1e-9),
                            min(1.0, radius / max(model_radius, 1e-9)))
        asset_extent = (model_extent * uniform_scale).tolist()
        asset_transform_data = {"scale": uniform_scale * units,
                                "translation_y": -model_bounds[0] * uniform_scale * units,
                                "height_m": float(model_extent[1]) * uniform_scale,
                                "units_to_meters": units}
        raw_model_radius_m = 0.5 * float(np.linalg.norm(
            ((raw_maximum - raw_minimum) * units)[[0, 2]]))
        radius = max(radius, raw_model_radius_m * uniform_scale)
        radius = max(radius, model_radius * uniform_scale)
        height = max(height, float(model_extent[1]) * uniform_scale)
    for index, position in enumerate(positions):
        jitter = rng.uniform(-float(settings.get("placement_jitter_m", 0.0)),
                             float(settings.get("placement_jitter_m", 0.0)))
        location = position.copy()
        location[[0, 2]] += forward * jitter
        route_distance = min(float(np.linalg.norm(
            location[[0, 2]] - (first[[0, 2]] + np.clip(np.dot(
                location[[0, 2]] - first[[0, 2]], second[[0, 2]] - first[[0, 2]]) /
                max(float(np.dot(second[[0, 2]] - first[[0, 2]],
                                 second[[0, 2]] - first[[0, 2]])), 1e-12), 0.0, 1.0) *
                (second[[0, 2]] - first[[0, 2]]))))
            for first, second in zip(route[:-1], route[1:]))
        triggered = route_distance <= float(settings.get("trigger_distance_m", 2.0)) + radius
        descriptors.append({
            "type": "navigation_proxy", "scenario": scenario, "index": index,
            "center": location.tolist(), "radius_m": radius, "height_m": height,
            "trigger_distance_m": float(settings.get("trigger_distance_m", 2.0)),
            "active": True, "triggered": triggered, "route_distance_m": route_distance,
            "asset_path": asset, "asset_vertical_bounds_m": asset_bounds,
            "asset_extent_m": asset_extent, "asset_transform": asset_transform_data,
            "footprint_radius_m": radius,
        })
    return descriptors


def plan_around_obstacles(pathfinder, points, obstacles, config):
    """使用统一 A* 为多个代理障碍重新规划，并计算每个障碍的规划净距。"""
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
        if gate_is_passable(free_gap, config["navmesh"]["agent_width_m"],
                            settings.get("safety_margin_m", 0.25)):
            for item in requested_obstacles:
                item["triggered"] = False
            return route, requested_obstacles
    from src.avoidance import _astar

    centers = np.asarray([item["center"] for item in obstacles], dtype=np.float64)
    cumulative = np.concatenate(([0.0], np.cumsum(np.linalg.norm(
        np.diff(route[:, [0, 2]], axis=0), axis=1))))
    projections = []
    for center in centers:
        best = (math.inf, 0.0)
        for index, (first, second) in enumerate(zip(route[:-1], route[1:])):
            delta = second[[0, 2]] - first[[0, 2]]
            ratio = float(np.clip(np.dot(center[[0, 2]] - first[[0, 2]], delta)
                                  / max(float(np.dot(delta, delta)), 1e-12), 0.0, 1.0))
            projected = first[[0, 2]] + ratio * delta
            distance = float(np.linalg.norm(center[[0, 2]] - projected))
            if distance < best[0]:
                segment_length = float(np.linalg.norm(delta))
                best = (distance, cumulative[index] + ratio * segment_length)
        projections.append(best[1])
    center_distance = float(np.mean(projections))
    local_extent = safe_radius + float(settings.get("detour_approach_m", 0.75))
    start_distance = max(0.0, center_distance - local_extent)
    end_distance = min(float(cumulative[-1]), center_distance + local_extent)
    if end_distance - start_distance < resolution * 2:
        raise RuntimeError("障碍附近的路线长度不足，无法构造局部绕行段")

    def interpolate(distance):
        """按累计里程插值获取局部替换段的准确连接点。"""
        index = min(int(np.searchsorted(cumulative, distance, side="right") - 1), len(route) - 2)
        ratio = (distance - cumulative[index]) / max(
            float(cumulative[index + 1] - cumulative[index]), 1e-12)
        return route[index] + ratio * (route[index + 1] - route[index])

    local_route = np.vstack([interpolate(start_distance),
                             *[route[index] for index in range(1, len(route) - 1)
                               if start_distance < cumulative[index] < end_distance],
                             interpolate(end_distance)])
    obstacle_route = _astar(
        pathfinder, local_route[0], local_route[-1],
        [list(item["center"]) + [float(item["radius_m"]) + smoothing_margin]
         for item in obstacles], safe_radius,
        resolution, int(settings.get("max_search_cells", 250000)), local_route,
        float(settings.get("corridor_width_m", 4.0)))
    if obstacle_route is None:
        raise RuntimeError("临时障碍物附近没有找到满足净距的 NavMesh 绕行路线")
    prefix = np.asarray([point for point, distance in zip(route, cumulative)
                         if distance < start_distance], dtype=np.float32).reshape(-1, 3)
    suffix = np.asarray([point for point, distance in zip(route, cumulative)
                         if distance > end_distance], dtype=np.float32).reshape(-1, 3)
    route = np.vstack([prefix, obstacle_route, suffix]).astype(np.float32)
    for item in obstacles:
        item["trajectory_smoothing_margin_m"] = smoothing_margin
        item["planning_clearance_radius_m"] = (
            float(item["radius_m"]) + safe_radius + smoothing_margin)
    return route, requested_obstacles


def plan_edge_follow(pathfinder, points, config):
    """从真实 NavMesh 边界边提取持续贴边路线，并向可行区域内侧偏移。"""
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
        candidates = [key for key in adjacency[current_key]
                      if key != previous_key]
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
        if current_key == start_key:
            if travelled < target_length:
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
    # 边界拐角内缩后若直线段穿出 NavMesh，用 NavMesh 短程连接保留可行轨迹。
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
    if not hasattr(pathfinder, "find_path"):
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
