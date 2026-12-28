# 中文文件说明：负责路线采样、运动规划，以及 NavMesh 可行区域内的路径约束。
import math
from pathlib import Path

import habitat_sim as hs
import numpy as np
from scipy.interpolate import BPoly
from scipy.ndimage import gaussian_filter1d
from habitat_sim.utils.common import quat_from_angle_axis
from src.config.loader import ROOT, load_config, resolve_path
from src.navigation.camera_prior import (
    _SNAPPED_CANDIDATE_CACHE,
    _load_camera_trajectory_file,
    _snapped_camera_candidates,
    camera_trajectory_island_stats,
    choose_weighted_camera_candidate,
    classify_camera_trajectory_islands,
    load_camera_trajectory,
    max_camera_trajectory_distance,
    route_within_camera_buffer,
)
from src.core.geometry import navmesh_agent_radius
from src.navigation.motion import (DEFAULT_ANGULAR_ACCELERATION, build_linear_segment,
                                   yaw_steps)
from src.navigation.motion_primitives import (ACTION_TYPES, assign_batch_actions,
                                             motion_smoothness,
                                             rich_action_fallbacks,
                                             generate_curve_action,
                                             smooth_clothoid_polyline,
                                             time_parameterize_path)



def yaw_quaternion(yaw):
    """Habitat 绕 Y 轴旋转；JSON 导出时统一转换为 x,y,z,w。"""
    return quat_from_angle_axis(float(yaw), np.array([0.0, 1.0, 0.0]))


def rich_action_scales(motion):
    """返回 rich 动作幅度，并保证圆弧半径不低于底盘约束。"""
    radius = float(motion.get("actions", {}).get("curve_radius_m", 4.0))
    minimum = float(motion.get("minimum_turn_radius_m", 1.0))
    if radius <= 0 or minimum <= 0:
        raise ValueError("rich 动作半径和底盘最小转弯半径必须为正数")
    min_scale = min(1.0, minimum / radius)
    return tuple(sorted({1.0, 0.85, 0.70, min_scale}, reverse=True))


def quaternion_xyzw(rotation):
    """Habitat 使用 numpy-quaternion，其属性为 x、y、z、w。"""
    return [float(rotation.x), float(rotation.y), float(rotation.z), float(rotation.w)]


def sample_triangle_point(triangles, weights, rng):
    """按三角形面积抽取 NavMesh 点，避免在不可行空间做盲目坐标采样。"""
    index = int(rng.choice(len(triangles), p=weights))
    a, b, c = triangles[index]
    r1, r2 = np.sqrt(rng.random()), rng.random()
    return (1.0 - r1) * a + r1 * (1.0 - r2) * b + r1 * r2 * c








def append_capture_goal(pathfinder, points, config, seed, candidate_offset=0):
    """以采集轨迹点作为丰富轨迹终点，并用 NavMesh 最短连接补齐末段。"""
    camera_prior = load_camera_trajectory(config)
    nav = config["navigation"]
    if camera_prior is None or not nav.get("prefer_camera_trajectory_endpoints", True):
        return np.asarray(points, dtype=np.float32), np.empty((0, 3), dtype=np.float32)
    navmesh_path = resolve_path(config["scene"]["directory"]) / "wanda.navmesh"
    candidates, islands = _snapped_camera_candidates(
        pathfinder, camera_prior, navmesh_path,
        max(float(nav.get("camera_trajectory_buffer_m", 5.0)), 1.0))
    route = np.asarray(points, dtype=np.float32)
    island = int(pathfinder.get_island(route[-1]))
    same_island = candidates[islands == island]
    if not len(same_island):
        raise RuntimeError("丰富轨迹终点所在 NavMesh 岛没有采集轨迹点")
    distances = np.linalg.norm(same_island[:, [0, 2]] - route[-1, [0, 2]], axis=1)
    # 终点附近有多个采集点时，优先选前方可顺行到达的点，避免绕回几厘米。
    score = distances
    if config["motion"].get("smooth_navmesh_corners", True):
        tangent = _path_endpoint_tangent(route, at_end=True)
        direction = same_island[:, [0, 2]] - route[-1, [0, 2]]
        alignment = (direction @ tangent) / np.maximum(distances, 1e-9)
        score = distances + np.where(distances < 0.005, 0.0, 1.0 - alignment)
    order = np.argsort(score, kind="stable")
    selected = None
    candidate_offset = max(0, int(candidate_offset))
    candidate_order = order[candidate_offset:min(len(order), candidate_offset + 80)]
    for index in candidate_order:
        goal = same_island[index]
        connector = hs.ShortestPath()
        connector.requested_start = route[-1]
        connector.requested_end = goal
        if (pathfinder.find_path(connector)
                and route_within_camera_buffer(
                    connector.points, camera_prior,
                    float(nav.get("camera_trajectory_buffer_m", 5.0)))):
            selected = (goal, connector)
            break
    if selected is None:
        raise RuntimeError("无法将丰富轨迹连接到 5 m 采集轨迹缓冲内的采集点终点")
    goal, connector = selected
    connector_points = np.asarray(connector.points, dtype=np.float32)
    minimum_connector_length = max(
        1e-3, float(config["motion"].get("curve_sample_spacing_m", 0.05)) * 0.1)
    if (len(connector_points) < 2
            or _path_length(connector_points) <= minimum_connector_length):
        # 亚厘米吸附误差不值得重新参数化整条 rich 轨迹，否则短末段会压低全程速度。
        return route, np.empty((0, 3), dtype=np.float32)
    if config["motion"].get("smooth_navmesh_corners", True):
        connector_points = _smooth_navmesh_connector(
            pathfinder, connector_points, config).astype(np.float32)
    combined = np.vstack([route, connector_points[1:]])
    return combined.astype(np.float32), connector_points












def choose_route(pathfinder, config, navmesh_path=None):
    """按岛面积和三角面采样起终点，再以真实测地距离筛选路线。"""
    nav = config["navigation"]
    camera_prior = load_camera_trajectory(config)
    prefer_trajectory_endpoints = bool(
        camera_prior is not None and nav.get("prefer_camera_trajectory_endpoints", True))
    island_areas = np.asarray([pathfinder.island_area(i) for i in range(pathfinder.num_islands)])
    if nav["island_index"] is not None:
        islands = [int(nav["island_index"])]
    else:
        islands = [int(i) for i in np.argsort(island_areas)[::-1]
                   if island_areas[i] >= nav["min_island_area_m2"]]
    if not islands:
        raise RuntimeError("没有达到 min_island_area_m2 的可行走连通岛")
    density_stats = None
    if (camera_prior is not None
            and nav.get("use_camera_trajectory_density_filter", True)):
        density_stats = camera_trajectory_island_stats(pathfinder, camera_prior, navmesh_path, config)
        islands = [island for island in islands if bool(density_stats["keep"][island])]
        if not islands:
            raise RuntimeError(
                "采集轨迹密度过滤后没有可行走连通岛；请降低 "
                "camera_trajectory_density_min_points 或 "
                "camera_trajectory_density_min_points_per_100m2，或关闭过滤")
    if nav["start"] is not None:
        start = pathfinder.snap_point(np.asarray(nav["start"], dtype=np.float32))
        goal = pathfinder.snap_point(np.asarray(nav["goal"], dtype=np.float32))
        if pathfinder.get_island(start) != pathfinder.get_island(goal):
            raise RuntimeError("配置的起点和终点不属于同一个 NavMesh 连通岛")
        if density_stats is not None and not bool(density_stats["keep"][pathfinder.get_island(start)]):
            raise RuntimeError("配置的起点/终点位于采集轨迹稀疏而被过滤的连通岛")
        if prefer_trajectory_endpoints:
            limit = float(nav.get("camera_anchor_snap_distance_m", 0.25))
            start_distance = float(camera_prior["tree"].query(np.asarray(start)[[0, 2]])[0])
            goal_distance = float(camera_prior["tree"].query(np.asarray(goal)[[0, 2]])[0])
            if max(start_distance, goal_distance) > limit:
                raise RuntimeError("手动起终点不属于采集轨迹点位置")
        candidates = [(start, goal)]
    else:
        rng = np.random.default_rng(nav["seed"])
        trajectory_candidates = []
        if camera_prior is not None and nav.get("prefer_camera_trajectory_endpoints", True):
            # 轨迹相机中心只用 XYZ 位置，吸附结果按 NavMesh/轨迹文件状态缓存。
            snap_limit = max(float(nav["camera_trajectory_buffer_m"]), 1.0)
            navmesh_path = (Path(navmesh_path) if navmesh_path is not None else
                            resolve_path(config["scene"]["directory"]) / "wanda.navmesh")
            trajectory_candidates, trajectory_islands = _snapped_camera_candidates(
                pathfinder, camera_prior, navmesh_path, snap_limit)
            allowed_islands = np.asarray(islands, dtype=np.int64)
            keep = np.isin(trajectory_islands, allowed_islands)
            trajectory_candidates = trajectory_candidates[keep]
            trajectory_islands = trajectory_islands[keep]
            if len(trajectory_candidates) < 2:
                raise RuntimeError("相机轨迹在所选 NavMesh 岛上不足两个候选点")
        else:
            trajectory_islands = None
        # 用该岛实际三角面跨度排除明显无法达到目标测地长度的小岛。
        viable = []
        for island in islands:
            triangles = np.asarray(pathfinder.build_navmesh_vertices(island)).reshape(-1, 3, 3)
            if not len(triangles):
                continue
            span = np.linalg.norm(np.ptp(triangles.reshape(-1, 3)[:, [0, 2]], axis=0))
            if span >= nav["min_route_length_m"]:
                areas = 0.5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                                      triangles[:, 2] - triangles[:, 0]), axis=1)
                viable.append((island, triangles, areas / areas.sum()))
        if not viable:
            raise RuntimeError("没有几何跨度足以达到 min_route_length_m 的 NavMesh 连通岛")
        def candidates_from_navmesh():
            """逐一生成候选点，找到合适路线后立即停止采样。"""
            for _ in range(nav["sample_attempts"]):
                if prefer_trajectory_endpoints:
                    start = choose_weighted_camera_candidate(trajectory_candidates, rng)
                    same_island = trajectory_candidates[trajectory_islands ==
                                                        pathfinder.get_island(start)]
                    if len(same_island) < 2:
                        continue
                    goal = choose_weighted_camera_candidate(same_island, rng)
                    yield start, goal
                    continue
                island, triangles, weights = viable[int(rng.choice(len(viable), p=np.asarray(
                    [island_areas[x[0]] for x in viable]) / sum(island_areas[x[0]] for x in viable)))]
                a = sample_triangle_point(triangles, weights, rng)
                b = sample_triangle_point(triangles, weights, rng)
                yield a, b
        candidates = candidates_from_navmesh()
    for start, goal in candidates:
        path = hs.ShortestPath()
        path.requested_start, path.requested_end = start, goal
        if (pathfinder.find_path(path)
                and nav["min_route_length_m"] < path.geodesic_distance < nav["max_route_length_m"]
                and route_within_camera_buffer(
                    path.points, camera_prior, nav.get("camera_trajectory_buffer_m", 0.0))):
            # 连续圆角和固定帧率下的弦都可能切出可行域，接受候选前复核实际运动。
            try:
                candidate = build_motion(pathfinder, path.points, config)
                if not frames_within_navmesh(pathfinder, candidate):
                    raise RuntimeError("路线帧间连线离开 NavMesh")
            except RuntimeError as error:
                if nav["start"] is not None:
                    raise RuntimeError("配置路线无法通过 NavMesh 逐帧运动学验证") from error
                continue
            return path, int(pathfinder.get_island(path.requested_start))
        if nav["start"] is not None:
            raise RuntimeError("配置的起终点无法构成满足距离及采集轨迹缓冲区条件的 NavMesh 路径")
    raise RuntimeError("起终点采样达到上限，仍未找到符合距离与采集轨迹缓冲区条件的路线；可扩大缓冲区或增加采样次数")


def _legacy_build_motion(pathfinder, points, config):
    """沿旧折线路径生成停车原地转向与直线运动帧。"""
    motion = config["motion"]
    dt = 1.0 / motion["fps"]
    max_speed = motion["linear_speed_mps"]
    acceleration = motion["max_acceleration_mps2"]
    deceleration = motion["max_deceleration_mps2"]
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        raise ValueError("导航路径至少需要两个点")
    position = points[0].copy()
    delta = points[1] - points[0]
    yaw = math.atan2(-delta[0], -delta[2])
    frames = [(position.copy(), yaw, 0.0)]
    for target in points[1:]:
        target = np.asarray(target, dtype=np.float64)
        delta = target - position
        distance = float(np.linalg.norm(delta))
        if distance < 1e-6:
            continue
        desired = math.atan2(-delta[0], -delta[2])
        for yaw in yaw_steps(yaw, desired, motion["angular_speed_radps"], dt,
                             motion.get("max_angular_acceleration_radps2",
                                        DEFAULT_ANGULAR_ACCELERATION)):
            frames.append((position.copy(), yaw, len(frames) * dt))
        # 固定 fps 的梯形速度序列，起终速度为零，满足线加速度与制动上限。
        delta = target - position
        distance = float(np.linalg.norm(delta))
        direction = delta / distance
        segment_frames, position, _ = build_linear_segment(
            position, target, yaw, frames[-1][2], motion["fps"], max_speed,
            acceleration, deceleration, pathfinder.try_step, pathfinder.is_navigable)
        frames.extend(segment_frames)
    return frames


def prepend_scheduled_in_place_rotation(frames, config):
    """按批次角度表在路线起点插入差速原地转向，再恢复路线原朝向行驶。"""
    schedule = config.get("generation", {}).get(
        "in_place_rotation_angles_deg", [])
    if not schedule:
        return list(frames)
    if config.get("motion", {}).get("model", "differential_drive") != "differential_drive":
        raise ValueError("Ackermann 底盘不支持差速原地旋转排程")
    if not frames:
        raise ValueError("原地旋转排程需要至少一帧路线")
    batch_index = int(config.get("generation", {}).get("batch_index", 0))
    angle_deg = float(schedule[batch_index % len(schedule)])
    if not 15.0 <= angle_deg <= 180.0:
        raise ValueError("原地旋转角度必须位于 15 至 180 度")
    motion = config["motion"]
    dt = 1.0 / float(motion["fps"])
    base_yaw = float(frames[0][1])
    initial_yaw = base_yaw - math.radians(angle_deg)
    rotation_yaws = yaw_steps(
        initial_yaw, base_yaw, float(motion["angular_speed_radps"]), dt,
        motion.get("max_angular_acceleration_radps2", DEFAULT_ANGULAR_ACCELERATION))
    position = np.asarray(frames[0][0], dtype=np.float64).copy()
    # 恰好 180 度时最短转角有两个解，让前缀与后续帧使用同一圈的连续角度。
    offset = base_yaw - rotation_yaws[-1]
    result = [(position.copy(), initial_yaw + offset, 0.0)]
    for index, yaw in enumerate(rotation_yaws, start=1):
        result.append((position.copy(), float(yaw + offset), index * dt))
    rotation_duration = len(rotation_yaws) * dt
    result.extend((np.asarray(point, dtype=np.float64).copy(), float(yaw),
                   float(timestamp) + rotation_duration)
                  for point, yaw, timestamp in frames[1:])
    return result


def _shortest_path(pathfinder, start, goal):
    """获取同一 NavMesh 连通岛内两点间的 Habitat 测地连接路径。"""
    path = hs.ShortestPath()
    path.requested_start = np.asarray(start, dtype=np.float32)
    path.requested_end = np.asarray(goal, dtype=np.float32)
    if not pathfinder.find_path(path):
        raise RuntimeError("动作锚点之间不存在 NavMesh 连接路径")
    return np.asarray(path.points, dtype=np.float64)


def _simplify_navmesh_path(pathfinder, points, spacing_m=0.05, obstacle_constraints=()):
    """用 NavMesh 线段可见性贪心删去冗余路径点，保留真实不可直连的转折。"""
    points = np.asarray(points, dtype=np.float64)
    if len(points) <= 2:
        return points.copy()
    island = int(pathfinder.get_island(points[0]))
    simplified = [points[0]]
    current = 0
    while current < len(points) - 1:
        selected = current + 1
        for candidate in range(len(points) - 1, current + 1, -1):
            start, end = points[current], points[candidate]
            if len(obstacle_constraints) and not _polyline_clear_of_obstacles(
                    [start, end], obstacle_constraints):
                continue
            distance = float(np.linalg.norm(end[[0, 2]] - start[[0, 2]]))
            count = max(1, int(math.ceil(distance / spacing_m)))
            samples = np.linspace(start, end, count + 1)
            if all(pathfinder.is_navigable(sample.astype(np.float32), 0.15)
                   and pathfinder.get_island(sample.astype(np.float32)) == island
                   for sample in samples):
                selected = candidate
                break
        simplified.append(points[selected])
        current = selected
    return np.asarray(simplified, dtype=np.float64)


def _polyline_clear_of_obstacles(points, obstacle_constraints):
    """连续检查折线各线段到障碍代理中心的距离是否满足硬净距。"""
    route = np.asarray(points, dtype=np.float64)
    obstacles = np.asarray(obstacle_constraints, dtype=np.float64).reshape(-1, 4)
    if not len(obstacles):
        return True
    segments = list(zip(route[:-1], route[1:]))
    if not segments:
        segments = [(route[0], route[0])]
    for first, second in segments:
        delta = second[[0, 2]] - first[[0, 2]]
        denominator = max(float(np.dot(delta, delta)), 1e-12)
        for obstacle in obstacles:
            center = obstacle[[0, 2]]
            fraction = float(np.clip(np.dot(center - first[[0, 2]], delta)
                                     / denominator, 0.0, 1.0))
            closest = first[[0, 2]] + fraction * delta
            distance = float(np.linalg.norm(closest - center))
            if distance < float(obstacle[3]) - 1e-3:
                return False
    return True


def _follow_ground(pathfinder, points, spacing):
    """沿折线查询地面起伏，只平滑高程，保留拐角和首尾锚点。"""
    samples = [points[0]]
    for start, end in zip(points[:-1], points[1:]):
        count = max(1, math.ceil(np.linalg.norm(end - start) / spacing))
        samples.extend(np.linspace(start, end, count + 1)[1:])
    result = np.asarray(samples, dtype=np.float64)
    snapped = np.asarray([pathfinder.snap_point(p.astype(np.float32)) for p in result])
    if (not np.isfinite(snapped).all()
            or np.any(np.abs(snapped[:, 1] - result[:, 1]) > 0.25)):
        raise RuntimeError("连接段无法连续贴合 NavMesh 地面")
    heights = snapped[:, 1].astype(np.float64)
    smooth = gaussian_filter1d(heights, 0.20 / spacing, mode="nearest")
    result[1:-1, 1] = np.clip(smooth, heights - 0.07, heights + 0.07)[1:-1]
    return result


def _inset_boundary_corners(pathfinder, points, constraints):
    """对紧贴边界的折点沿外角平分线留出圆角余量，保持两端和开阔区域不变。"""
    result = points.copy()
    for index in range(1, len(points) - 1):
        corner = points[index - 1:index + 2]
        legs = np.diff(corner[:, [0, 2]], axis=0)
        lengths = np.linalg.norm(legs, axis=1)
        if min(lengths) < 0.1:
            continue
        outward = legs[0] / lengths[0] - legs[1] / lengths[1]
        bend = np.linalg.norm(outward)
        if bend < 0.025 or bend > 1.98:
            continue
        shift = np.zeros(3)
        shift[[0, 2]] = outward / bend * min(0.08, 0.15 * min(lengths))
        inside = corner[1] - shift
        if (pathfinder.is_navigable(inside.astype(np.float32), 0.15)
                and _polyline_clear_of_obstacles([inside], constraints)):
            continue
        candidate = corner[1] + shift
        if (pathfinder.is_navigable(candidate.astype(np.float32), 0.15)
                and _polyline_clear_of_obstacles(
                    [result[index - 1], candidate, corner[2]], constraints)):
            result[index] = candidate
    return result


def _fit_navmesh_corner(corner, radius, spacing, minimum_radius):
    """标准过渡放不下时，仅在最小半径尝试短缓和段，保留两端零曲率。"""
    try:
        return smooth_clothoid_polyline(corner, radius, spacing, minimum_corner_angle_rad=0.025)
    except RuntimeError:
        if radius != minimum_radius:
            raise
        return smooth_clothoid_polyline(corner, radius, min(spacing, 0.01),
                                        minimum_corner_angle_rad=0.025, ramp_scale=0.5)


def _smooth_navmesh_connector(pathfinder, points, config,
                              obstacle_constraints=None, *, simplify=True, follow_ground=False):
    """逐角选择可通行的缓和曲线，空间不足时只保留该处原折点。"""
    motion = config["motion"]
    original = np.asarray(points, dtype=np.float64)
    constraints = obstacle_constraints if obstacle_constraints is not None else []
    simplified = (_simplify_navmesh_path(pathfinder, points, obstacle_constraints=constraints)
                  if simplify else original)
    if not _polyline_clear_of_obstacles(simplified, constraints):
        return original
    if not motion.get("smooth_navmesh_corners", True) or len(simplified) < 3:
        return simplified

    unmodified = simplified
    simplified = _inset_boundary_corners(pathfinder, simplified, constraints)
    radius = float(motion.get("minimum_turn_radius_m", 0.3))
    spacing = float(motion.get("curve_sample_spacing_m", 0.05))
    # 有空间时优先让机器人以巡航速度转过缓弯，窄处再逐步退至底盘最小半径。
    cruise_radius = float(motion.get("linear_speed_mps", 1.0))**2 / float(
        motion.get("max_lateral_acceleration_mps2", 1.0))
    preferred = max(radius, min(1.5, cruise_radius))
    radii = sorted({preferred, (preferred + radius) / 2, radius}, reverse=True)
    result = [simplified[0].copy()]
    previous_trim = 0.0
    for index in range(1, len(simplified) - 1):
        corner = simplified[index - 1:index + 2]
        incoming = np.linalg.norm(corner[1, [0, 2]] - corner[0, [0, 2]])
        outgoing = np.linalg.norm(corner[2, [0, 2]] - corner[1, [0, 2]])
        # 短公共边也要给下一个圆角预留最小半径所需的切线长度。
        reserve = 0.
        if index + 2 < len(simplified) and len(radii) > 1:
            try:
                following = _fit_navmesh_corner(simplified[index:index + 3], radius, spacing, radius)
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                following = ()
            if len(following) > 3:
                reserve = np.linalg.norm(following[1, [0, 2]] - corner[2, [0, 2]])
        accepted = None
        for candidate_radius in radii:
            try:
                candidate = _fit_navmesh_corner(corner, candidate_radius, spacing, radius)
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                continue
            if len(candidate) <= 3:
                break
            trim = np.linalg.norm(candidate[1, [0, 2]] - corner[1, [0, 2]])
            # 相邻圆角已经各自含有完整的零曲率端点，公共直段只需防重合。
            # 统一按里程重采样，无需在此额外保留两个固定采样间距。
            if previous_trim + trim > incoming - min(0.01, spacing):
                continue
            if (not _polyline_clear_of_obstacles(candidate, constraints)
                    or not _validate_rich_path(pathfinder, candidate[1:-1], None, config,
                                               spacing_m=min(0.01, spacing))):
                continue
            exit_trim = np.linalg.norm(candidate[-2, [0, 2]] - corner[1, [0, 2]])
            # 若两个最小弯都放不下，仍保留当前可行圆角，不丢掉整段平滑结果。
            if accepted is None:
                accepted = candidate
            if exit_trim + reserve <= outgoing - min(0.01, spacing):
                accepted = candidate
                break
        if accepted is None:
            result.append(corner[1].copy())
            previous_trim = 0.0
        else:
            result.extend(accepted[1:-1])
            previous_trim = np.linalg.norm(accepted[-2, [0, 2]] - corner[1, [0, 2]])
    result.append(simplified[-1].copy())
    smoothed = np.asarray(result, dtype=np.float64)
    checked = smoothed
    if follow_ground or motion.get("generation_profile") == "legacy":
        checked = _follow_ground(pathfinder, smoothed, min(0.05, spacing))
    if (not _validate_rich_path(pathfinder, checked, None, config)
            or not _polyline_clear_of_obstacles(smoothed, constraints)):
        return unmodified
    return checked if follow_ground else smoothed


def _junction_anchor(pathfinder, route, index, direction, constraints, config):
    """从接缝向外找一段同向直道，为圆角留出实际距离，不跨越既有弯道或折返点。"""
    radius = float(config["motion"].get("minimum_turn_radius_m", 0.3))
    reach = max(1.5, 2. * radius)
    end, tangent = index, None
    while 0 <= end + direction < len(route):
        delta = route[end + direction, [0, 2]] - route[end, [0, 2]]
        length = np.linalg.norm(delta)
        if length > 1e-6:
            if tangent is None:
                tangent = delta / length
            elif tangent @ (delta / length) < math.cos(math.radians(3.)):
                break
        end += direction
        if np.linalg.norm(route[end] - route[index]) >= reach:
            break
    if abs(end - index) > 1:
        chord = route[[index, end]]
        if (not _polyline_clear_of_obstacles(chord, constraints)
                or not _validate_rich_path(pathfinder, chord, None, config)):
            return index + direction
    return end


def smooth_obstacle_detour(pathfinder, original, detour, constraints, config):
    """仅简化 A* 改写的局部路径，并把两个接缝一起圆滑，保留原曲线和折返点。"""
    if not config["motion"].get("smooth_navmesh_corners", True):
        return detour
    n = min(len(original), len(detour))
    prefix = 0
    while prefix < n and np.array_equal(original[prefix], detour[prefix]):
        prefix += 1
    if prefix == len(detour):
        return detour
    suffix = 0
    while suffix < n - prefix and np.array_equal(original[-1 - suffix], detour[-1 - suffix]):
        suffix += 1
    first = max(0, prefix - 1)
    last = min(len(detour), len(detour) - suffix + 1)
    segment = _simplify_navmesh_path(pathfinder, detour[first:last], 0.05, constraints)
    left = _junction_anchor(pathfinder, detour, first, -1, constraints, config)
    right = _junction_anchor(pathfinder, detour, last - 1, 1, constraints, config)
    window = np.vstack((detour[[left]] if left < first else detour[:0], segment,
                        detour[[right]] if right >= last else detour[:0]))
    window = _smooth_navmesh_connector(pathfinder, window, config, constraints, simplify=False)
    return np.vstack((detour[:left], window, detour[right + 1:])).astype(np.float32)


def _path_endpoint_tangent(points, at_end):
    """从折线路径指定端点附近提取 XZ 平面行进切线。"""
    points = np.asarray(points, dtype=np.float64)
    pairs = (zip(range(len(points) - 1, 0, -1), range(len(points) - 2, -1, -1))
             if at_end else zip(range(1, len(points)), range(len(points) - 1)))
    for first, second in pairs:
        delta = points[first, [0, 2]] - points[second, [0, 2]]
        length = float(np.linalg.norm(delta))
        if length > 1e-6:
            return delta / length
    raise RuntimeError("运动段端点附近没有可用的水平切线")


def _maximum_discrete_curvature(points):
    """估算稠密折线路径的最大离散平面曲率。"""
    points = np.asarray(points, dtype=np.float64)
    delta = np.diff(points[:, [0, 2]], axis=0)
    distances = np.linalg.norm(delta, axis=1)
    valid = distances > 1e-6
    if np.count_nonzero(valid) < 2:
        return float("inf")
    courses = np.unwrap(np.arctan2(delta[valid, 1], delta[valid, 0]))
    valid_distances = distances[valid]
    if len(courses) < 2:
        return 0.0
    interval_distance = (valid_distances[:-1] + valid_distances[1:]) * 0.5
    curvature = np.abs(np.diff(courses)) / np.maximum(interval_distance, 1e-8)
    return float(curvature.max(initial=0.0))


def _direct_blend(pathfinder, start, end, tangent, exit_tangent, prior, config):
    """短接缝优先用端点曲率为零的五次 Hermite 曲线，拒绝折返、越界和过紧的弯。"""
    motion = config["motion"]
    chord = end[[0, 2]] - start[[0, 2]]
    length = np.linalg.norm(chord)
    if length < 1e-5 or length > 8.0:
        return None
    direction = chord / length
    exit_tangent = direction if exit_tangent is None else exit_tangent
    if min(tangent @ direction, exit_tangent @ direction) < 0:
        return None
    spacing = min(0.05, motion.get("curve_sample_spacing_m", 0.05))
    radius = motion.get("minimum_turn_radius_m", 1.0)
    count = max(12, math.ceil(1.5 * length / spacing))
    knots = np.linspace(0., 1., count + 1)
    zero = np.zeros(2)
    for scale in (1., 1.5, 0.7):
        curve = BPoly.from_derivatives([0., 1.], [
            [start[[0, 2]], scale * length * tangent, zero],
            [end[[0, 2]], scale * length * exit_tangent, zero]])
        velocity = curve(knots, 1)
        accel = curve(knots, 2)
        curvature = np.abs(velocity[:, 0] * accel[:, 1] - velocity[:, 1] * accel[:, 0])
        if (np.min(velocity @ direction) < -1e-8
                or np.any(curvature * radius > np.linalg.norm(velocity, axis=1)**3)):
            continue
        points = np.linspace(start, end, count + 1)
        points[:, [0, 2]] = curve(knots)
        if _validate_rich_path(pathfinder, points, prior, config):
            return points
    return None


def _try_tangent_connector(pathfinder, start, end, start_tangent, end_tangent,
                           island, camera_prior, config):
    """开关启用时尝试构造切向平滑连接，并拒绝越出 NavMesh 的曲线。"""
    if not config["motion"].get("smooth_navmesh_corners", True):
        return None
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    start_tangent = np.array(start_tangent, dtype=np.float64)
    start_tangent /= max(float(np.linalg.norm(start_tangent)), 1e-12)
    if end_tangent is not None:
        end_tangent = np.array(end_tangent, dtype=np.float64)
        end_tangent /= max(float(np.linalg.norm(end_tangent)), 1e-12)

    direct = _direct_blend(pathfinder, start, end, start_tangent, end_tangent,
                           camera_prior, config)
    if direct is not None:
        return direct
    motion = config["motion"]
    spacing = float(motion.get("curve_sample_spacing_m", 0.05))
    radius = float(motion.get("minimum_turn_radius_m", 1.0))
    if end_tangent is None:
        stub_pairs = [(length, None) for length in (0.75, 1.0, 1.5, 2.0, 3.0, 4.0)]
    else:
        stub_pairs = [(0.75, 0.75), (1.0, 1.0), (1.5, 1.5), (2.0, 2.0),
                      (3.0, 3.0), (4.0, 4.0), (0.75, 1.5), (1.5, 0.75),
                      (1.0, 2.0), (2.0, 1.0)]

    for start_length, end_length in stub_pairs:
        start_stub_raw = start.copy()
        start_stub_raw[[0, 2]] += start_tangent * start_length
        start_stub = np.asarray(pathfinder.snap_point(
            start_stub_raw.astype(np.float32)), dtype=np.float64)
        if (not np.isfinite(start_stub).all()
                or np.linalg.norm(start_stub[[0, 2]] - start_stub_raw[[0, 2]]) > 0.15
                or pathfinder.get_island(start_stub) != island
                or not pathfinder.is_navigable(start_stub.astype(np.float32), 0.15)):
            continue

        end_stub = None
        if end_tangent is not None:
            end_stub_raw = end.copy()
            end_stub_raw[[0, 2]] -= end_tangent * float(end_length)
            end_stub = np.asarray(pathfinder.snap_point(
                end_stub_raw.astype(np.float32)), dtype=np.float64)
            if (not np.isfinite(end_stub).all()
                    or np.linalg.norm(end_stub[[0, 2]] - end_stub_raw[[0, 2]]) > 0.15
                    or pathfinder.get_island(end_stub) != island
                    or not pathfinder.is_navigable(end_stub.astype(np.float32), 0.15)):
                continue

        try:
            middle = _simplify_navmesh_path(
                pathfinder, _shortest_path(
                    pathfinder, start_stub,
                    end_stub if end_stub is not None else end))
            # 只内移中间折点，保持两端用于匹配动作切线的引导段。
            middle = _inset_boundary_corners(pathfinder, middle, [])
            pieces = [start, start_stub, *middle[1:]]
            if end_stub is not None:
                pieces.extend((end_stub, end))
            candidate = [pieces[0]]
            for point in pieces[1:]:
                if np.linalg.norm(point - candidate[-1]) > 1e-5:
                    candidate.append(point)
            candidate = smooth_clothoid_polyline(
                np.asarray(candidate), radius, min(0.015, spacing),
                minimum_corner_angle_rad=0.025)
            candidate = _follow_ground(pathfinder, candidate, min(0.05, spacing))
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            continue

        if not _validate_rich_path(pathfinder, candidate, camera_prior, config):
            continue
        curvature_limit = 1.0 / radius + 0.08
        if _maximum_discrete_curvature(candidate) > curvature_limit:
            continue
        try:
            actual_start_tangent = _path_endpoint_tangent(candidate, at_end=False)
            if np.dot(actual_start_tangent, start_tangent) < math.cos(math.radians(1.0)):
                continue
            if end_tangent is not None:
                actual_end_tangent = _path_endpoint_tangent(candidate, at_end=True)
                if np.dot(actual_end_tangent, end_tangent) < math.cos(math.radians(1.0)):
                    continue
        except RuntimeError:
            continue
        return candidate
    return None


def _merge_forward_operations(previous, connector, following=None):
    """合并已验证的切向连接，使连续段共享一次速度规划且保留事件距离。"""
    previous_points = np.asarray(previous["points"], dtype=np.float64)
    connector = np.asarray(connector, dtype=np.float64)
    pieces = [*previous_points, *connector[1:]]
    distance_offset = _path_length(previous_points) + _path_length(connector)
    events = [dict(event) for event in previous.get("events", [])]
    connector_count = int(previous.get("tangent_connector_count", 0)) + 1
    if following is not None:
        following_points = np.asarray(following["points"], dtype=np.float64)
        pieces.extend(following_points[1:])
        for event in following.get("events", []):
            shifted = dict(event)
            shifted["start_distance_m"] += distance_offset
            shifted["end_distance_m"] += distance_offset
            events.append(shifted)
        connector_count += int(following.get("tangent_connector_count", 0))
    return {"points": np.asarray(pieces), "reverse": False,
            "type": "continuous_forward", "events": events,
            "tangent_connector_count": connector_count}


def _path_length(points):
    """计算三维折线的实际几何弧长。"""
    points = np.asarray(points, dtype=np.float64)
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _validate_rich_path(pathfinder, points, camera_prior, config, spacing_m=0.05):
    """对稠密曲线路径逐点和逐段检查 NavMesh、连通岛与采集轨迹缓冲。"""
    nav = config["navigation"]
    island = int(pathfinder.get_island(points[0]))
    if island < 0:
        return False
    for start, end in zip(points[:-1], points[1:]):
        horizontal_length = float(np.linalg.norm(end[[0, 2]] - start[[0, 2]]))
        count = max(1, int(math.ceil(horizontal_length / spacing_m)))
        samples = np.linspace(start, end, count + 1)
        for point in samples:
            point32 = point.astype(np.float32)
            if (not pathfinder.is_navigable(point32, 0.15)
                    or pathfinder.get_island(point32) != island):
                return False
        if not route_within_camera_buffer(
                np.asarray([start, end]), camera_prior,
                nav.get("camera_trajectory_buffer_m", 0.0), sample_spacing_m=0.25):
            return False
    return True


def frames_within_navmesh(pathfinder, frames, spacing_m=0.05):
    """逐帧及逐段验证输出轨迹，防止时间插值跨越 NavMesh 边界。"""
    if not frames:
        return False
    positions = np.asarray([frame[0] for frame in frames], dtype=np.float64)
    island = int(pathfinder.get_island(positions[0].astype(np.float32)))
    if island < 0:
        return False
    for start, end in zip(positions[:-1], positions[1:]):
        count = max(1, int(math.ceil(np.linalg.norm(end - start) / spacing_m)))
        for point in np.linspace(start, end, count + 1):
            point32 = point.astype(np.float32)
            if (not pathfinder.is_navigable(point32, 0.15)
                    or pathfinder.get_island(point32) != island):
                return False
    return len(positions) > 1


def _sample_dead_end(pathfinder, rng, island, config, camera_prior,
                    anchor_candidates=None):
    """在真实 NavMesh 采样前探测出可驶入且能原路倒出的盲端直廊。"""
    motion = config["motion"]
    settings = motion.get("actions", {})
    minimum_length = float(settings.get("dead_end_min_length_m", 8.0))
    maximum_length = float(settings.get("dead_end_max_length_m", 20.0))
    probe_spacing = float(settings.get("dead_end_probe_spacing_m", 0.5))
    side_clearance = (float(config["navmesh"]["agent_width_m"]) / 2.0
                      + float(config["navmesh"].get("obstacle_clearance_m", 0.0)))
    start = (choose_weighted_camera_candidate(anchor_candidates, rng)
             if anchor_candidates is not None and len(anchor_candidates) else np.asarray(
                 pathfinder.get_random_navigable_point(island_index=island), dtype=np.float64))
    yaw = float(rng.uniform(-math.pi, math.pi))
    direction = np.array([-math.sin(yaw), 0.0, -math.cos(yaw)])
    last_valid = start.copy()
    travelled = 0.0
    for distance in np.arange(probe_spacing, maximum_length + probe_spacing,
                              probe_spacing):
        raw = start + direction * distance
        snapped = np.asarray(pathfinder.snap_point(raw.astype(np.float32)), dtype=np.float64)
        if (not np.isfinite(snapped).all()
                or np.linalg.norm(snapped[[0, 2]] - raw[[0, 2]]) > 0.15
                or pathfinder.get_island(snapped) != island
                or not pathfinder.is_navigable(snapped.astype(np.float32), 0.15)):
            break
        last_valid, travelled = snapped, float(distance)
    if not minimum_length <= travelled <= maximum_length:
        raise RuntimeError("本次采样没有找到长度合适的真实盲端")
    ahead = last_valid + direction * probe_spacing
    ahead_snap = np.asarray(pathfinder.snap_point(ahead.astype(np.float32)), dtype=np.float64)
    if (np.isfinite(ahead_snap).all()
            and np.linalg.norm(ahead_snap[[0, 2]] - ahead[[0, 2]]) <= 0.15
            and pathfinder.get_island(ahead_snap) == island
            and pathfinder.is_navigable(ahead_snap.astype(np.float32), 0.15)):
        raise RuntimeError("前向探测未确认真实盲端")

    right = np.array([direction[2], 0.0, -direction[0]])
    for sign in (-1.0, 1.0):
        side = last_valid + right * sign * side_clearance
        if (not pathfinder.is_navigable(side.astype(np.float32), 0.15)
                or pathfinder.get_island(side) != island):
            raise RuntimeError("盲端两侧净宽不足以容纳代理安全倒车")
    if not route_within_camera_buffer(
            np.asarray([start, last_valid]), camera_prior,
            config["navigation"].get("camera_trajectory_buffer_m", 0.0)):
        raise RuntimeError("盲端超出 cameras.json 轨迹缓冲区")
    outbound = np.asarray([start, last_valid], dtype=np.float64)
    return [{"points": outbound, "reverse": False},
            {"points": outbound[::-1].copy(), "reverse": True}]


def _sample_action_segment(pathfinder, action, rng, island, scale,
                           camera_prior, config, anchor_candidates=None):
    """按动作类型在指定 NavMesh 连通岛生成并验证一个动作模板。"""
    if action == "dead_end_reverse":
        return _sample_dead_end(
            pathfinder, rng, island, config, camera_prior, anchor_candidates)

    settings = config["motion"].get("actions", {})
    start = (choose_weighted_camera_candidate(anchor_candidates, rng)
             if anchor_candidates is not None and len(anchor_candidates) else np.asarray(
                 pathfinder.get_random_navigable_point(island_index=island), dtype=np.float64))
    yaw = float(rng.uniform(-math.pi, math.pi))
    radius = float(settings.get("curve_radius_m", 4.0)) * scale
    if action == "arc_u_turn":
        angle = math.pi * scale
    elif action == "s_curve":
        angle = float(settings.get("s_curve_angle_deg", 55.0)) * math.pi / 180.0 * scale
    else:
        angle = float(settings.get("tangent_curve_angle_deg", 70.0)) * math.pi / 180.0 * scale
    spacing = float(config["motion"].get("curve_sample_spacing_m", 0.05))
    # 靠墙时只绕采集起点微调整段曲线的方位。逐点水平吸附会把连续弧线压成锯齿。
    for adjustment in (0., -3., 3., -6., 6., -12., 12.):
        segment = generate_curve_action(start, yaw + math.radians(adjustment),
                                        action, radius, angle, spacing)
        projected = np.asarray([pathfinder.snap_point(p) for p in segment.astype(np.float32)],
                               dtype=np.float64)
        if not np.isfinite(projected).all():
            continue
        shift = np.linalg.norm((projected - segment)[:, [0, 2]], axis=1).max()
        if adjustment == 0. and shift > 0.15:
            break
        if shift > 1e-3 or pathfinder.get_island(projected[0]) != island:
            continue
        projected[:, [0, 2]] = segment[:, [0, 2]]
        if _validate_rich_path(pathfinder, projected, camera_prior, config):
            return [{"points": projected, "reverse": False}]
    raise RuntimeError(f"{action} 曲线无法保持原形并通过 NavMesh/采集范围检查")


def _connect_segments(pathfinder, action_operations, rng, island, config):
    """保留动作模板曲率，仅平滑段间 NavMesh 连接路并补足目标路程。"""
    motion = config["motion"]
    minimum = float(motion.get("min_generated_route_length_m", 50.0))
    maximum = float(motion.get("max_generated_route_length_m", 100.0))
    settings = motion.get("actions", {})
    tangent_probability = float(settings.get("tangent_connector_probability", 1.0))
    operations = []
    for group in action_operations:
        for operation in group:
            points = np.asarray(operation["points"], dtype=np.float64)
            if operations and np.linalg.norm(operations[-1]["points"][-1] - points[0]) > 1e-4:
                previous = operations[-1]
                following = {**operation, "points": points}
                tangent_connector = None
                if (not previous.get("reverse", False)
                        and not following.get("reverse", False)
                        and rng.random() < tangent_probability):
                    try:
                        tangent_connector = _try_tangent_connector(
                            pathfinder, previous["points"][-1], points[0],
                            _path_endpoint_tangent(previous["points"], at_end=True),
                            _path_endpoint_tangent(points, at_end=False), island,
                            load_camera_trajectory(config), config)
                    except RuntimeError:
                        tangent_connector = None
                if tangent_connector is not None:
                    operations[-1] = _merge_forward_operations(
                        previous, tangent_connector, following)
                    continue
                connector = _smooth_navmesh_connector(
                    pathfinder, _shortest_path(
                        pathfinder, previous["points"][-1], points[0]), config)
                operations.append({"points": connector, "reverse": False,
                                   "type": "connector", "events": []})
            operations.append({**operation, "points": points})

    def total_length(items):
        """累计正向与倒车操作的实际移动长度。"""
        return sum(_path_length(item["points"]) for item in items)

    length = total_length(operations)
    if length > maximum:
        raise RuntimeError("动作模板与连接路径已经超过最大累计路程")
    for _ in range(int(settings.get("route_extension_attempts", 40))):
        if length >= minimum:
            return operations
        remaining = maximum - length
        anchor = operations[-1]["points"][-1]
        goal = np.asarray(pathfinder.get_random_navigable_point_near(
            anchor.astype(np.float32), max(remaining, minimum - length), 250, island),
            dtype=np.float64)
        tangent_connector = None
        previous = operations[-1]
        if (not previous.get("reverse", False)
                and rng.random() < tangent_probability):
            try:
                tangent_connector = _try_tangent_connector(
                    pathfinder, anchor, goal,
                    _path_endpoint_tangent(previous["points"], at_end=True), None,
                    island, load_camera_trajectory(config), config)
            except RuntimeError:
                tangent_connector = None
        try:
            if tangent_connector is not None:
                connector = tangent_connector
            else:
                connector = _shortest_path(pathfinder, anchor, goal)
                if _path_length(connector) <= 1.0:
                    continue
                connector = _smooth_navmesh_connector(pathfinder, connector, config)
        except RuntimeError:
            continue
        extension = {"points": connector, "reverse": False,
                     "type": "connector", "events": []}
        candidate_length = length + _path_length(connector)
        if candidate_length <= maximum:
            if tangent_connector is not None:
                operations[-1] = _merge_forward_operations(previous, connector)
            else:
                operations.append(extension)
            length = candidate_length
    raise RuntimeError(f"无法将动作模板扩展到 {minimum:.1f}–{maximum:.1f} 米实际路程")


def _build_operation_frames(operations, config):
    """连续段共用里程时钟，换向时保留车头、制动和暂停，并按最终帧映射事件。"""
    motion = config["motion"]
    fps = float(motion["fps"])
    frames, motion_events, route_points = [], [], []
    for operation in operations:
        points = np.asarray(operation["points"], dtype=np.float64)
        if len(points) < 2 or _path_length(points) < 1e-8:
            continue
        reverse = bool(operation.get("reverse", False))
        segment = time_parameterize_path(points, config, reverse=reverse)
        offset = 0.0
        if frames:
            position, yaw, _ = frames[-1]
            if np.linalg.norm(position - points[0]) > 1e-4:
                raise RuntimeError("相邻运动段端点未连接")
            start_yaw = segment[0][1]
            offset = round((yaw - start_yaw) / (2 * math.pi)) * 2 * math.pi
            angle = start_yaw + offset - yaw
            if abs(angle) > 1e-5:
                if motion.get("model", "differential_drive") == "ackermann":
                    raise RuntimeError("Ackermann 底盘无法在原地完成连接段朝向调整")
                for heading in yaw_steps(
                        yaw, start_yaw, motion["angular_speed_radps"], 1.0 / fps,
                        motion.get("max_angular_acceleration_radps2",
                                   DEFAULT_ANGULAR_ACCELERATION)):
                    frames.append((position.copy(), heading, len(frames) / fps))
                # 正好掉头时转向器可能选中等价的另一侧 π。
                offset = frames[-1][1] - start_yaw
            if reverse and operation.get("pause_before", True):
                pause = motion.get("actions", {}).get("dead_end_pause_s", 0.5)
                for _ in range(round(pause * fps)):
                    frames.append((position.copy(), frames[-1][1], len(frames) / fps))
        anchor = max(0, len(frames) - 1)
        for position, yaw, _ in segment[1 if frames else 0:]:
            frames.append((position, yaw + offset, len(frames) / fps))
        route_points.extend(points[1:] if route_points else points)
        if operation.get("events"):
            # 事件距离和连接长度都用三维弧长，避免坡道后逐渐错帧。
            positions = np.asarray([frame[0] for frame in segment])
            progress = np.r_[0., np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))]
            for event in operation["events"]:
                start = int(np.argmin(np.abs(progress - event["start_distance_m"])))
                end = int(np.argmin(np.abs(progress - event["end_distance_m"])))
                start = min(start, len(segment) - 2)
                motion_events.append({"type": event["type"], "start_frame": anchor + start,
                                      "end_frame": anchor + max(start + 1, end)})
        if reverse:
            motion_events.append({"type": "dead_end_reverse", "start_frame": anchor,
                                  "end_frame": len(frames) - 1})
    if len(frames) < 2:
        raise RuntimeError("运动操作未生成足够帧")
    return np.asarray(route_points, dtype=np.float64), frames, motion_events


def _blend_capture_tail(pathfinder, previous, goal, prior, config):
    """只回溯末尾无动作的连接路，预留滚动转向空间，禁止截断动作或倒车。"""
    if previous.get("reverse") or previous.get("type") not in ("continuous_forward", "connector"):
        return None
    points = np.asarray(previous["points"])
    stations = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    protected = max((event["end_distance_m"] for event in previous.get("events", [])),
                    default=0.0)
    radius = float(config["motion"].get("minimum_turn_radius_m", 1.0))
    for lookback in (max(1.5, 2 * radius), max(3.0, 3 * radius), 0.0):
        cut = max(protected + 0.05, stations[-1] - lookback)
        if cut >= stations[-1]:
            prefix = points
        else:
            start = np.array([np.interp(cut, stations, axis) for axis in points.T])
            prefix = np.vstack((points[stations < cut], start))
        arc = _direct_blend(pathfinder, prefix[-1], goal,
                            _path_endpoint_tangent(prefix, True), None, prior, config)
        if arc is not None:
            return _merge_forward_operations({**previous, "points": prefix}, arc), arc
    return None


def _attach_capture_goal(pathfinder, operations, config, points, frames, events, diagnostics):
    """追加采集终点时保留原操作方向和事件，优先沿末段切线连续驶入。"""
    motion = config["motion"]
    length_limit = float(motion.get("max_generated_route_length_m", 100.0))
    attempts = max(1, int(motion.get("actions", {}).get("capture_goal_attempts", 8)))
    failures = []
    previous = operations[-1]
    prior = load_camera_trajectory(config)
    for index in range(attempts):
        diagnostics["capture_goal_connector_attempts"] = index + 1
        try:
            _, connector = append_capture_goal(
                pathfinder, points, config, config["navigation"]["seed"], index)
            if not len(connector):
                diagnostics["capture_goal_connector_length_m"] = 0.0
                return points, frames, events
            smooth = motion.get("smooth_navmesh_corners", True)
            blend = (_blend_capture_tail(pathfinder, previous, connector[-1], prior, config)
                     if smooth else None)
            if blend is not None:
                final, connector = blend
                extended = [*operations[:-1], final]
            else:
                if smooth and _path_length(connector) < 1.0:
                    raise RuntimeError("短终点接缝无法连续驶入，改选其他采集点")
                extended = [*operations, {"points": connector, "type": "connector"}]
            route, updated, aligned = _build_operation_frames(extended, config)
            distance = _path_length(np.asarray([frame[0] for frame in updated]))
            if (not float(motion.get("min_generated_route_length_m", 50.0)) <= distance <= length_limit
                    or not frames_within_navmesh(pathfinder, updated)):
                raise RuntimeError("采集终点连接超出长度限制或离开 NavMesh")
            if not route_within_camera_buffer(
                    np.asarray([frame[0] for frame in updated]), prior,
                    config["navigation"].get("camera_trajectory_buffer_m", 0.0)):
                raise RuntimeError("终点连接离开采集轨迹缓冲区")
            diagnostics.update(capture_goal_connector_length_m=_path_length(connector),
                               cumulative_distance_m=distance,
                               tangent_connector_count=sum(
                                   op.get("tangent_connector_count", 0) for op in extended))
            return route, updated, aligned
        except RuntimeError as error:
            failures.append({"candidate_offset": index, "error": str(error)})
    diagnostics.update(capture_goal_connector_fallback=True,
                       capture_goal_connector_failures=failures)
    return points, frames, events


def build_rich_motion(pathfinder, config, batch_index=0, batch_size=1, *,
                      capture_goal=False, select_junctions=True):
    """排程动作模板、构造长距离连接路线并输出可复现的运动与诊断记录。"""
    nav = config["navigation"]
    motion = config["motion"]
    generation = config["generation"]
    batch_seed = int(generation.get("batch_seed", nav["seed"]))
    rng = np.random.default_rng(np.random.SeedSequence([
        int(nav["seed"]), int(batch_index), int(batch_size), 0xC10A]))
    requested_action_plan = assign_batch_actions(
        batch_seed, int(batch_size), int(batch_index),
        generation.get("composition_mode", "mixed"),
        float(generation.get("composite_fraction", 0.70)))
    action_plans = [requested_action_plan] + [
        {"composition": "fallback", "actions": actions}
        for actions in rich_action_fallbacks(requested_action_plan["actions"])]
    camera_prior = load_camera_trajectory(config)
    islands = [index for index in range(pathfinder.num_islands)
               if pathfinder.island_area(index) >= nav["min_island_area_m2"]]
    anchor_candidates = {}
    if camera_prior is not None and nav.get("prefer_camera_trajectory_endpoints", True):
        navmesh_path = resolve_path(config["scene"]["directory"]) / "wanda.navmesh"
        camera_points, camera_islands = _snapped_camera_candidates(
            pathfinder, camera_prior, navmesh_path,
            max(float(nav["camera_trajectory_buffer_m"]), 1.0))
        density_stats = None
        if nav.get("use_camera_trajectory_density_filter", True):
            density_stats = camera_trajectory_island_stats(
                pathfinder, camera_prior, navmesh_path, config)
            islands = [island for island in islands if density_stats["keep"][island]]
        for island in islands:
            mask = camera_islands == island
            anchor_candidates[island] = camera_points[mask]
        islands = [island for island in islands
                   if len(anchor_candidates.get(island, [])) > 0]
    if nav.get("island_index") is not None:
        islands = [int(nav["island_index"])]
        if camera_prior is not None and nav.get("prefer_camera_trajectory_endpoints", True):
            if not len(anchor_candidates.get(islands[0], [])):
                raise RuntimeError("指定 NavMesh 岛没有可用采集轨迹锚点")
    if not islands:
        raise RuntimeError("没有面积符合条件的 NavMesh 连通岛")

    diagnostics = {"generation_profile": "rich",
                   "requested_composition": requested_action_plan["composition"],
                   "requested_actions": requested_action_plan["actions"],
                   "actions": [], "attempts": 0, "rejection_reasons": {}}
    scale_factors = rich_action_scales(motion)
    attempts_per_scale = int(generation.get("action_attempts_per_scale", 20))
    for action_plan in action_plans:
      for scale in scale_factors:
        best = None
        feasible = 0
        for _ in range(attempts_per_scale):
            diagnostics["attempts"] += 1
            island = int(rng.choice(islands))
            action_operations = []
            try:
                for action in action_plan["actions"]:
                    operations = _sample_action_segment(
                        pathfinder, action, rng, island, scale,
                        camera_prior, config, anchor_candidates.get(island))
                    for operation in operations:
                        operation["type"] = action
                        operation["events"] = ([{
                            "type": action,
                            "start_distance_m": 0.0,
                            "end_distance_m": _path_length(operation["points"]),
                        }] if operation is operations[0] and action != "dead_end_reverse"
                            else [])
                        if not _validate_rich_path(pathfinder, operation["points"],
                                                   camera_prior, config):
                            raise RuntimeError(f"{action} 操作未通过 NavMesh/先验验证")
                    action_operations.append(operations)
                operations = _connect_segments(pathfinder, action_operations,
                                               rng, island, config)
                points, frames, motion_events = _build_operation_frames(operations, config)
                if not _validate_rich_path(pathfinder, points, camera_prior, config):
                    raise RuntimeError("完整动作路径未通过 NavMesh/轨迹缓冲验证")
                if not frames_within_navmesh(pathfinder, frames):
                    raise RuntimeError("时间参数化后的逐帧轨迹离开 NavMesh")
                route_length = float(sum(_path_length(operation["points"])
                                         for operation in operations))
                if not float(motion.get("min_generated_route_length_m", 50.0)) <= route_length <= float(
                        motion.get("max_generated_route_length_m", 100.0)):
                    raise RuntimeError("动作路线累计路程不在配置范围内")
                actual_length = float(sum(np.linalg.norm(
                    frames[index][0] - frames[index - 1][0])
                    for index in range(1, len(frames))))
                minimum = float(motion.get("min_generated_route_length_m", 50.0))
                maximum = float(motion.get("max_generated_route_length_m", 100.0))
                if not minimum <= actual_length <= maximum:
                    raise RuntimeError("时间参数化后的实际逐帧路程超出目标范围")
                candidate = dict(diagnostics)
                candidate.update({"action_types": action_plan["actions"],
                                    "actual_composition": action_plan["composition"],
                                    "action_scale": scale,
                                    "cumulative_distance_m": actual_length,
                                    "route_island": island,
                                    "tangent_connector_count": sum(
                                        int(operation.get("tangent_connector_count", 0))
                                        for operation in operations)})
                if capture_goal:
                    points, frames, motion_events = _attach_capture_goal(
                        pathfinder, operations, config, points, frames, motion_events, candidate)
                candidate["motion_events"] = motion_events
                candidate["actions"] = [dict(event) for event in motion_events]
                # 同一动作和尺度下优先选连续的接缝。每次停转还需要制动和重新起步，
                # 将二者按巡航速度折算为额外时间，避免单看角度而选中频繁停车的路线。
                stats = motion_smoothness(frames, float(motion["fps"]))
                restart = 0.5 * motion["linear_speed_mps"] * (
                    1. / motion["max_acceleration_mps2"] + 1. / motion["max_deceleration_mps2"])
                cost = stats["in_place_turn_duration_s"] + restart * stats["in_place_turn_count"]
                feasible += 1
                if best is None or cost < best[0]:
                    best = (cost, points, island, frames, candidate)
                # 连续通过就结束。仍要停车时继续使用当前动作和尺度剩余的采样次数。
                if (not select_junctions or cost == 0.
                        or not motion.get("smooth_navmesh_corners", True)):
                    break
            except RuntimeError as error:
                reason = str(error)
                diagnostics["last_error"] = reason
                rejection_reasons = diagnostics["rejection_reasons"]
                rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
                continue
        if best is not None:
            _, points, island, frames, candidate = best
            candidate.update(attempts=diagnostics["attempts"], feasible_candidates=feasible)
            return points.astype(np.float32), island, frames, candidate
    raise RuntimeError(
        f"丰富运动路线在原计划及 {len(action_plans) - 1} 个备选计划中仍不可行："
        f"{diagnostics.get('last_error', 'unknown')}；原动作={requested_action_plan['actions']}")


def build_motion(pathfinder, points, config, obstacle_constraints=None, *,
                 preserve_shape=False, reverse_span=None, reverse_events=None):
    """连续计时曲线，有倒车模板时保留成对折返点和真实退行区间。"""
    motion = config["motion"]
    legacy = motion.get("generation_profile", "rich") == "legacy"
    if legacy and not motion.get("smooth_navmesh_corners", True):
        return _legacy_build_motion(pathfinder, points, config)
    if legacy and not preserve_shape:
        points = _smooth_navmesh_connector(pathfinder, points, config, obstacle_constraints)
    points = np.asarray(points, dtype=np.float64)
    steps = np.diff(points[:, [0, 2]], axis=0)
    keep = np.r_[True, np.linalg.norm(steps, axis=1) > 1e-6]
    points = points[keep]
    steps = np.diff(points[:, [0, 2]], axis=0)
    turns = np.abs(np.diff(np.unwrap(np.arctan2(steps[:, 0], steps[:, 1]))))
    # 已通过几何验证的连续小弧段不拆分；残留尖角避免原地瞬时改变朝向。
    pivots = np.flatnonzero(turns > math.radians(20)) + 1
    if motion.get("model", "differential_drive") == "ackermann":
        pivots = np.empty(0, dtype=int)
    reverse_start = reverse_end = -1
    if reverse_span is not None:
        # 规划器给出盲端和退行终点的原始索引，去除重合点后同步平移。
        reverse_start, reverse_end = (np.cumsum(keep) - 1)[list(reverse_span)]
        if not 0 < reverse_start < reverse_end < len(points):
            raise RuntimeError("倒车区间与绕行轨迹不匹配")
        pivots = np.r_[pivots, reverse_start, reverse_end]
    boundaries = np.unique(np.r_[0, pivots, len(points) - 1])
    operations = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        reverse = reverse_start <= start < reverse_end
        section = points[start:end + 1]
        if legacy:
            section = _follow_ground(pathfinder, section, min(
                0.05, motion.get("curve_sample_spacing_m", 0.05)))
        operations.append({"points": section, "reverse": reverse,
                           "pause_before": start == reverse_start})
    _, frames, events = _build_operation_frames(operations, config)
    if reverse_events is not None and events:
        reverse_events.append({**events[0], "end_frame": events[-1]["end_frame"]})
    return frames
