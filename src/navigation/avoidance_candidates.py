"""构造行人交会下的机器人绕行候选路线。"""

import numpy as np
from src.navigation.route_geometry import _route_metrics, _sample_route, project_route_stations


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
