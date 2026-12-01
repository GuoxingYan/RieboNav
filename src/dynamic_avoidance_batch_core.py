"""中文文件头：提供动态避障批次的路线投影、行人变换和绕行几何。"""

"""批量动态避障实验的路线采样、SMPL-X刚体重定向与绕行几何。"""

import math

import numpy as np


def _route_metrics(route):
    """校验 XZ 折线路线并返回分段长度、累计里程与单位切向。"""
    points = np.asarray(route, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ValueError("路线必须是至少包含两个点的 N×2 XZ 数组")
    segments = np.diff(points, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    if not np.isfinite(points).all() or np.any(lengths <= 1e-8):
        raise ValueError("路线坐标必须有限，且相邻点不可重合")
    return points, lengths, np.r_[0.0, np.cumsum(lengths)], segments / lengths[:, None]


def _sample_route(route, stations):
    """按累计里程插值折线路线位置及局部单位切向。"""
    points, _, cumulative, tangents = _route_metrics(route)
    stations = np.clip(np.asarray(stations, dtype=np.float64), 0.0, cumulative[-1])
    indices = np.clip(np.searchsorted(cumulative, stations, side="right") - 1,
                      0, len(tangents) - 1)
    fractions = ((stations - cumulative[indices])
                 / (cumulative[indices + 1] - cumulative[indices]))
    positions = points[indices] + fractions[:, None] * (points[indices + 1] - points[indices])
    return positions, tangents[indices]


def route_has_lateral_corridor(pathfinder, route, crossing_stations, ground_y,
                               offsets, approach_m=6.0, clear_m=2.0,
                               return_m=6.0, snap_tolerance_m=0.15):
    """检查至少一个交会点是否存在完整且落在 NavMesh 上的侧向绕行走廊。"""
    route, _, cumulative, _ = _route_metrics(route)
    offsets = tuple(float(value) for value in offsets)
    for crossing in crossing_stations:
        stations = np.arange(float(crossing) - approach_m,
                             float(crossing) + clear_m + return_m + 0.01, 0.5)
        stations = np.clip(stations, 0.0, cumulative[-1])
        positions, tangents = _sample_route(route, stations)
        normals = np.column_stack((tangents[:, 1], -tangents[:, 0]))
        for offset in offsets:
            for side in (-1.0, 1.0):
                candidate = positions + side * offset * normals
                valid = True
                for point in candidate:
                    query = np.array([point[0], ground_y, point[1]], dtype=np.float32)
                    snapped = np.asarray(pathfinder.snap_point(query))
                    if (not pathfinder.is_navigable(snapped, 0.0)
                            or np.linalg.norm(snapped[[0, 2]] - point)
                            > snap_tolerance_m):
                        valid = False
                        break
                if valid:
                    return True
    return False


def project_route_stations(points_xz, route_xz):
    """将轨迹点投影到参考折线，返回最近线段上的累计路线里程。"""
    points = np.asarray(points_xz, dtype=np.float64)
    route = np.asarray(route_xz, dtype=np.float64)
    _, lengths, cumulative, _ = _route_metrics(route)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("待投影轨迹必须是有限的 N×2 XZ 数组")
    segments = np.diff(route, axis=0)
    stations = np.empty(len(points), dtype=np.float64)
    for point_index, point in enumerate(points):
        fractions = np.clip(np.sum((point - route[:-1]) * segments, axis=1)
                            / (lengths ** 2), 0.0, 1.0)
        projections = route[:-1] + fractions[:, None] * segments
        segment_index = int(np.argmin(np.linalg.norm(projections - point, axis=1)))
        stations[point_index] = (cumulative[segment_index]
                                 + fractions[segment_index] * lengths[segment_index])
    return stations


def sample_crossing_stations(route, count, seed, endpoint_margin_m=2.0,
                             minimum_separation_m=4.0):
    """以固定种子从有效路线区间采样互相分离的行人交会里程。"""
    _, _, cumulative, _ = _route_metrics(route)
    count = int(count)
    low, high = float(endpoint_margin_m), float(cumulative[-1] - endpoint_margin_m)
    if count < 1 or minimum_separation_m < 0 or high <= low:
        raise ValueError("行人数、端点余量或路线长度不满足采样要求")
    rng = np.random.default_rng(int(seed))
    for _ in range(500):
        values = np.sort(rng.uniform(low, high, count))
        if count == 1 or np.diff(values).min() >= minimum_separation_m:
            return values
    raise RuntimeError("无法在路线有效区间内采样出满足间距的行人交会点")


def align_driver_segment(driver, start_xz, end_xz, ground_y):
    """按起终点把完整 SMPL-X driver 映射到指定横穿线段并保留步态进度。"""
    data = {key: (np.array(value, copy=True) if isinstance(value, np.ndarray) else value)
            for key, value in driver.items()}
    translation = np.asarray(data["transl"], dtype=np.float64)
    if translation.ndim != 2 or translation.shape[1] != 3 or len(translation) < 2:
        raise ValueError("driver.transl 必须是至少两帧的 [T,3] 数组")
    start = np.asarray(start_xz, dtype=np.float64)
    end = np.asarray(end_xz, dtype=np.float64)
    source = translation[-1, [0, 2]] - translation[0, [0, 2]]
    target = end - start
    source_length, target_length = float(np.linalg.norm(source)), float(np.linalg.norm(target))
    if min(source_length, target_length) <= 1e-8:
        raise ValueError("driver 原始路线和目标横穿线段都必须有正长度")
    source_yaw = math.atan2(source[1], source[0])
    target_yaw = math.atan2(target[1], target[0])
    # Habitat 的 yaw 正角会让前向向量在 XZ 平面按反时针旋转。
    angle = source_yaw - target_yaw
    cosine, sine = math.cos(angle), math.sin(angle)
    rotation = np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0],
                         [-sine, 0.0, cosine]], dtype=np.float64)
    scale = target_length / source_length
    origin = translation[0].copy()

    def transform_root(values):
        """缩放根轨迹步幅并刚体旋转平移到目标横穿线段。"""
        flat = np.asarray(values, dtype=np.float64).reshape(-1, 3)
        transformed = (flat - origin) @ rotation.T * scale
        transformed[:, 0] += start[0]
        transformed[:, 1] += float(ground_y) - origin[1] * scale
        transformed[:, 2] += start[1]
        return transformed.reshape(np.asarray(values).shape)

    transformed_root = transform_root(translation)
    data["transl"] = transformed_root.astype(np.float32)
    if "joint_mats" in data:
        matrices = np.asarray(data["joint_mats"], dtype=np.float64)
        local_offsets = matrices[..., :3, 3] - translation[:, None, :]
        matrices[..., :3, 3] = (np.einsum("ij,...j->...i", rotation, local_offsets)
                                 + transformed_root[:, None, :])
        matrices[..., :3, :3] = np.einsum("ij,...jk->...ik", rotation,
                                            matrices[..., :3, :3])
        data["joint_mats"] = matrices.astype(np.float32)
    if "proxy_capsules" in data:
        capsules = np.asarray(data["proxy_capsules"], dtype=np.float64).copy()
        for endpoint in (slice(0, 3), slice(3, 6)):
            local_offsets = capsules[..., endpoint] - translation[:, None, :]
            capsules[..., endpoint] = (np.einsum("ij,...j->...i", rotation,
                                                   local_offsets)
                                      + transformed_root[:, None, :])
        data["proxy_capsules"] = capsules.astype(np.float32)
    if "global_orient" in data:
        orient = np.asarray(data["global_orient"], dtype=np.float64).copy()
        orient[:, 1] += angle
        data["global_orient"] = orient.astype(np.float32)
    if "navmesh_path" in data:
        nav_path = np.asarray(data["navmesh_path"], dtype=np.float64)
        if nav_path.ndim != 2 or nav_path.shape[1] != 3 or len(nav_path) < 2:
            raise ValueError("driver.navmesh_path 必须是至少两个点的 N×3 数组")
        nav_lengths = np.linalg.norm(np.diff(nav_path[:, [0, 2]], axis=0), axis=1)
        nav_cumulative = np.r_[0.0, np.cumsum(nav_lengths)]
        if nav_cumulative[-1] <= 1e-8:
            raise ValueError("driver.navmesh_path 水平长度必须为正数")
        nav_query = np.linspace(0.0, nav_cumulative[-1], len(translation))
        nav_samples = np.column_stack([
            np.interp(nav_query, nav_cumulative, nav_path[:, axis])
            for axis in range(3)])
        nav_origin = nav_samples[0].copy()
        nav_offsets = (nav_samples - nav_origin) @ rotation.T * scale
        data["navmesh_path"] = np.column_stack((
            nav_offsets[:, 0] + start[0],
            nav_offsets[:, 1] + float(ground_y),
            nav_offsets[:, 2] + start[1])).astype(np.float32)
    else:
        data["navmesh_path"] = data["transl"].copy()
    return data


def transform_driver(driver, start_xz, end_xz, ground_y):
    """兼容单元测试与调用方的 SMPL-X 横穿轨迹重定向入口。"""
    return align_driver_segment(driver, start_xz, end_xz, ground_y)


def combine_lateral_detours(route, stations, sides, offset_m, approach_m=3.0,
                            clear_m=2.0, return_m=4.0):
    """叠加多个交会点的平滑侧向偏移，并保持路线首尾回到原轨迹。"""
    points, _, cumulative, tangents = _route_metrics(route)
    stations = np.asarray(stations, dtype=np.float64)
    sides = np.asarray(sides, dtype=np.float64)
    if stations.ndim != 1 or sides.shape != stations.shape or len(stations) == 0:
        raise ValueError("绕行站位和侧向必须是同长度的非空一维数组")
    if np.any(np.diff(np.sort(stations)) < 1e-6) or np.any(np.abs(sides) != 1):
        raise ValueError("绕行站位不可重复，侧向必须为 -1 或 +1")
    if min(offset_m, approach_m, clear_m, return_m) <= 0:
        raise ValueError("横移、接近、清障和回归距离必须为正数")
    station_grid = np.linspace(0.0, cumulative[-1], max(401, len(points) * 8))
    _, sampled_tangent = _sample_route(points, station_grid)
    lateral = np.zeros(len(station_grid), dtype=np.float64)
    for crossing, side in zip(stations, sides):
        begin, full, clear, finish = (crossing - approach_m, crossing,
                                      crossing + clear_m, crossing + clear_m + return_m)
        before = (station_grid >= begin) & (station_grid < full)
        during = (station_grid >= full) & (station_grid <= clear)
        after = (station_grid > clear) & (station_grid <= finish)
        u = np.clip((station_grid[before] - begin) / approach_m, 0.0, 1.0)
        lateral[before] += side * offset_m * (u ** 3 * (10 - 15 * u + 6 * u ** 2))
        lateral[during] += side * offset_m
        u = np.clip((station_grid[after] - clear) / return_m, 0.0, 1.0)
        lateral[after] += side * offset_m * (1 - u ** 3 * (10 - 15 * u + 6 * u ** 2))
    normal = np.column_stack((sampled_tangent[:, 1], -sampled_tangent[:, 0]))
    return station_grid, lateral, normal


def resample_polyline(points, spacing_m):
    """按固定米制间距重采样三维折线，保留首尾端点。"""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("三维路径必须包含至少两个 XYZ 点")
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    if cumulative[-1] <= 1e-8 or spacing_m <= 0:
        raise ValueError("三维路线长度和重采样间距必须为正数")
    stations = np.arange(0.0, cumulative[-1], spacing_m)
    stations = np.unique(np.r_[stations, cumulative[-1]])
    return np.column_stack([np.interp(stations, cumulative, points[:, axis])
                            for axis in range(3)])


def apply_lateral_detours(route_xyz, stations, sides, offset_m, spacing_m=0.15,
                          approach_m=3.0, clear_m=2.0, return_m=4.0):
    """把多人绕行横移合并到三维路线，并返回每点对应的原路线里程。"""
    route_xyz = resample_polyline(route_xyz, spacing_m)
    xz = route_xyz[:, [0, 2]]
    station_grid, lateral, normals = combine_lateral_detours(
        xz, stations, sides, offset_m, approach_m, clear_m, return_m)
    positions, _ = _sample_route(xz, station_grid)
    heights = np.interp(station_grid,
                        np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xz, axis=0), axis=1))],
                        route_xyz[:, 1])
    detoured = np.column_stack((positions + normals * lateral[:, None], heights))
    return detoured, station_grid


def remap_driver_to_crossing(driver, route_xyz, station_m, half_width_m, time_begin_s,
                             side_sign=1.0):
    """按机器人路线局部法线生成横穿 driver，并设置明确的场景起播时刻。"""
    route_xyz = np.asarray(route_xyz, dtype=np.float64)
    route_xz = route_xyz[:, [0, 2]]
    points, _, cumulative, tangents = _route_metrics(route_xz)
    station = np.array([float(station_m)])
    center, tangent = _sample_route(points, station)
    normal = np.array([-tangent[0, 1], tangent[0, 0]], dtype=np.float64) * float(side_sign)
    start, end = center[0] - half_width_m * normal, center[0] + half_width_m * normal
    ground_y = float(np.interp(float(station_m), cumulative, route_xyz[:, 1]))
    result = align_driver_segment(driver, start, end, ground_y)
    result["time_begin"] = float(time_begin_s)
    return result
