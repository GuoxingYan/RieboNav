"""提供路线里程、采样与点投影的纯几何计算。"""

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
