"""中文文件说明：构造逐级踩踏面中心、顶部掉头并逆序下楼的轨迹。"""

from dataclasses import dataclass
import math

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from src.navigation.motion import DEFAULT_ANGULAR_ACCELERATION, yaw_steps
from src.navigation.motion_primitives import _motion_stations

from src.stairs.assets import stair_route_centers
from src.stairs.scenario import transform_stair_points


@dataclass(frozen=True)
class StairTrajectory:
    """保存楼梯往返轨迹帧、强制中心点和转向区间。"""

    route_points: np.ndarray
    frames: list
    tread_centers_up: np.ndarray
    tread_centers_down: np.ndarray
    turnaround_index: int
    centerline_max_error_m: float
    forced_tread_center_count: int
    turnaround_end_index: int


def _navmesh_route(pathfinder, start, goal):
    """用 Habitat 最短路提取宽踏面楼梯的可行走中心路径。"""
    import habitat_sim as hs

    path = hs.ShortestPath()
    path.requested_start = start.astype(np.float32)
    path.requested_end = goal.astype(np.float32)
    if not pathfinder.find_path(path):
        raise RuntimeError("宽踏面楼梯入口与顶层平台之间没有 NavMesh 路径")
    points = np.asarray(path.points, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 2
            or not np.isfinite(points).all()):
        raise RuntimeError("宽踏面楼梯 NavMesh 路径点无效")
    return points


def _round_landing(samples, indices, turn, depth):
    """仅在平台内弯转，保留两侧半级踏面的直线和平台中心这个硬锚点。"""
    first, center, last = indices[turn - 1:turn + 2]
    xz = samples[:, [0, 2]]
    incoming = xz[first] - xz[indices[turn - 2]]
    outgoing = xz[indices[turn + 2]] - xz[last]
    if min(np.linalg.norm(incoming), np.linalg.norm(outgoing)) <= 1e-6:
        raise RuntimeError("平台两侧缺少有效的水平切向")
    incoming /= np.linalg.norm(incoming)
    outgoing /= np.linalg.norm(outgoing)
    margin = 0.5 * depth
    a, b = xz[first] + margin * incoming, xz[last] - margin * outgoing
    lengths = np.linalg.norm(np.diff([a, xz[center], b], axis=0), axis=1)
    if min(lengths) < 0.10:
        raise RuntimeError("转角平台没有足够空间连续转向")
    knots = np.r_[0., np.cumsum(lengths)]
    if incoming @ outgoing < -0.7:
        spline = CubicSpline(knots, [a, xz[center], b], bc_type=((1, incoming), (1, outgoing)))
    else:
        # 直角平台的中心位于两条中心线的交点，缩短中心切线可抑制两侧过冲。
        middle = 0.45 * (b - a) / max(np.linalg.norm(b - a), 1e-8)
        spline = CubicHermiteSpline(knots, [a, xz[center], b], [incoming, middle, outgoing])
    left = first + max(1, round((center - first) * margin / (lengths[0] + margin)))
    right = last - max(1, round((last - center) * margin / (lengths[1] + margin)))
    xz[first:left + 1] = np.linspace(xz[first], a, left - first + 1)
    xz[left:center + 1] = spline(np.linspace(0., lengths[0], center - left + 1))
    xz[center:right + 1] = spline(np.linspace(lengths[0], lengths.sum(), right - center + 1))
    xz[right:last + 1] = np.linspace(b, xz[last], last - right + 1)
    samples[:, [0, 2]] = xz


def _flight_positions(pathfinder, anchors, motion, turn=None, depth=0.0):
    """连续加减速，将每级中心对齐到整数帧，平台转弯与位置共用里程时钟。"""
    fps = float(motion["fps"])
    speed = float(motion["linear_speed_mps"])
    acceleration = float(motion.get("max_acceleration_mps2", 1.0))
    brake = float(motion.get("max_deceleration_mps2", 1.5))
    lengths = np.linalg.norm(np.diff(anchors, axis=0), axis=1)
    counts = np.maximum(2, np.ceil(lengths / 0.02).astype(int))
    indices = np.r_[0, np.cumsum(counts)]
    samples = np.vstack([anchors[0], *[
        np.linspace(start, end, n + 1)[1:]
        for start, end, n in zip(anchors[:-1], anchors[1:], counts)]])
    if turn is not None:
        _round_landing(samples, indices, turn, depth)
    surface = np.asarray([pathfinder.snap_point(p.astype(np.float32)) for p in samples])
    if (not np.isfinite(surface).all() or np.any(
            np.linalg.norm(surface[:, [0, 2]] - samples[:, [0, 2]], axis=1) > 0.01)):
        raise RuntimeError("楼梯中心线插值点无法吸附到对应踏面")
    # 仅平滑高度，在踏面中心恢复精确锚点，水平方向始终沿中心线。
    heights = surface[:, 1].astype(np.float64)
    smooth = gaussian_filter1d(heights, sigma=4, mode="nearest")
    smooth += np.interp(np.arange(len(samples)), indices, anchors[:, 1] - smooth[indices])
    samples[:, 1] = np.clip(smooth, heights - 0.035, heights + 0.035)
    samples[indices] = anchors
    stations = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(samples, axis=0), axis=1))]
    if np.any(np.diff(stations) <= 0):
        raise RuntimeError("楼梯梯段含重合的踏面采样点")
    limits = np.full_like(stations, speed)
    if turn is not None:
        tangent = np.gradient(samples[:, [0, 2]], axis=0)
        yaw = np.unwrap(np.arctan2(-tangent[:, 0], -tangent[:, 1]))
        # 轨迹经过平台中心时允许微小横移，镜头只在进出梯段的方向之间转动。
        yaw = np.clip(yaw, *sorted((yaw[0], yaw[-1])))
        yaw = gaussian_filter1d(yaw, sigma=2.5, mode="nearest")
        angular = float(motion["angular_speed_radps"])
        alpha = float(motion.get("max_angular_acceleration_radps2", DEFAULT_ANGULAR_ACCELERATION))
        lateral = float(motion.get("max_lateral_acceleration_mps2", 1.0))
        curvature = np.maximum(np.abs(np.gradient(yaw, stations)), 1e-9)
        limits = np.minimum(limits, np.minimum(angular / curvature, np.sqrt(lateral / curvature)))
    # 逐级落点还要取整到实际视频帧。过长的缓冲会放大平台两侧的取整等待时间。
    travel = _motion_stations(stations, limits, acceleration, brake, 1.0 / fps,
                              half_window_s=0.5)
    original = np.arange(len(travel))
    times = np.interp(stations[indices], travel, original)
    clock = PchipInterpolator(original, travel)
    # 对整段时钟做单调变换，保留锚点，避免每一级都重新从零加速。
    scale = 1.0
    for _ in range(12):
        ticks = np.r_[0, np.cumsum(np.maximum(1, np.ceil(np.diff(times) * scale).astype(int)))]
        warped = PchipInterpolator(ticks, times)(np.arange(ticks[-1] + 1))
        progress = clock(warped)
        progress[ticks] = stations[indices]
        positions = np.column_stack([np.interp(progress, stations, axis) for axis in samples.T])
        positions[ticks] = anchors
        velocity = np.linalg.norm(np.diff(positions, axis=0), axis=1) * fps
        acc = np.diff(np.r_[0., velocity, 0.]) * fps
        ratio = max(velocity.max() / speed, math.sqrt(acc.max() / acceleration),
                    math.sqrt(-acc.min() / brake))
        angles = None
        if turn is not None:
            angles = np.interp(progress, stations, yaw)
            omega = np.diff(angles) * fps
            angular_acc = np.diff(np.r_[0., omega, 0.]) * fps
            ratio = max(ratio, np.abs(omega).max() / angular,
                        math.sqrt(np.abs(angular_acc).max() / alpha),
                        math.sqrt((velocity * np.abs(omega)).max() / lateral))
        if ratio <= 1.0 + 1e-8:
            if not all(pathfinder.is_navigable(p.astype(np.float32), 0.05)
                       for p in positions):
                raise RuntimeError("楼梯中心线插值轨迹离开 NavMesh")
            return positions, angles
        scale *= max(1.05, 1.02 * ratio)
    raise RuntimeError("无法同时满足楼梯中心采样和运动速度约束")


def build_stair_round_trip(pathfinder, placement, motion_config,
                           tread_center_max_depth_m=0.5):
    """短踏面强制经过中心；宽踏面沿 NavMesh 路径上行、掉头并返回。"""
    asset = placement.asset
    transform = placement.transform
    centers = transform_stair_points(
        asset.tread_centers, transform["translation"], transform["yaw_rad"])
    route_centers = transform_stair_points(
        stair_route_centers(asset), transform["translation"],
        transform["yaw_rad"])
    landing = transform_stair_points(
        asset.top_landing_center, transform["translation"], transform["yaw_rad"])
    sample_centers = (asset.tread_depth_m
                      < float(tread_center_max_depth_m))
    ordered = (np.vstack((placement.entry_point, route_centers, landing))
               if sample_centers else
               np.vstack((placement.entry_point, landing)))
    nav_centers = []
    for point_index, point in enumerate(ordered):
        snapped = np.asarray(pathfinder.snap_point(point.astype(np.float32)),
                             dtype=np.float64)
        vertical_limit = 0.20 if point_index == 0 else 0.12
        if (not np.isfinite(snapped).all()
                or np.linalg.norm(snapped[[0, 2]] - point[[0, 2]]) > 0.01
                or abs(float(snapped[1] - point[1])) > vertical_limit):
            horizontal_error = float(np.linalg.norm(
                snapped[[0, 2]] - point[[0, 2]]))
            vertical_error = abs(float(snapped[1] - point[1]))
            raise RuntimeError(
                f"楼梯第 {point_index} 个踏面/平台中心无法吸附到 NavMesh "
                f"（水平偏差 {horizontal_error:.3f} m，"
                f"竖直偏差 {vertical_error:.3f} m）")
        point_on_navmesh = point.copy()
        point_on_navmesh[1] = snapped[1]
        if not pathfinder.is_navigable(point_on_navmesh.astype(np.float32), 0.05):
            raise RuntimeError("楼梯踏面中心或顶部平台不在可行走 NavMesh 上")
        nav_centers.append(point_on_navmesh)
    nav_centers = np.asarray(nav_centers)
    entry = nav_centers[0]
    if sample_centers:
        route_centers, landing = nav_centers[1:-1], nav_centers[-1]
        centers = route_centers.copy()
        if asset.turn_landing_center is not None:
            first_flight_count = sum(
                name.startswith("flight_0_tread_")
                for name in asset.tread_node_names)
            centers = np.delete(centers, first_flight_count, axis=0)
        ascent = np.vstack((entry, route_centers, landing))
    else:
        landing = nav_centers[-1]
        ascent = _navmesh_route(pathfinder, entry, landing)
        ascent[0], ascent[-1] = entry, landing
        centers = np.empty((0, 3), dtype=np.float64)
    if len({int(pathfinder.get_island(p.astype(np.float32)))
            for p in nav_centers}) != 1:
        raise RuntimeError("楼梯踏面中心不属于同一 NavMesh 连通岛")

    fps = float(motion_config["fps"])
    speed = float(motion_config["linear_speed_mps"])
    angular_speed = float(motion_config["angular_speed_radps"])
    if min(fps, speed, angular_speed) <= 0:
        raise ValueError("楼梯轨迹帧率、线速度和角速度必须为正数")
    # 顶部踏面可能就是掉头平台，去掉重复坐标，避免空段和多余转向。
    ascent = ascent[np.r_[True, np.linalg.norm(np.diff(ascent, axis=0), axis=1) > 1e-7]]
    if len(ascent) < 2:
        raise RuntimeError("楼梯上行路径缺少有效梯段")
    route = np.vstack((ascent, ascent[-2::-1]))
    delta = np.diff(route[:, [0, 2]], axis=0)
    headings = np.unwrap(np.arctan2(-delta[:, 0], -delta[:, 1]))
    corners = np.flatnonzero(np.abs(np.diff(headings)) > math.radians(1.0)) + 1
    boundaries = np.unique(np.r_[0, corners, len(ascent) - 1, len(route) - 1])
    # 两个直梯段之间只在转角平台连续转弯。模型过窄或平台不连通时沿原中心线停车转向。
    curved = {}
    if sample_centers and asset.turn_landing_center is not None:
        turn = first_flight_count + 1
        other = corners[corners < len(ascent) - 1]
        if 2 <= turn <= len(ascent) - 3 and np.all(np.abs(other - turn) <= 1):
            try:
                up = _flight_positions(pathfinder, ascent, motion_config, turn, asset.tread_depth_m)
                down = _flight_positions(pathfinder, ascent[::-1], motion_config,
                                         len(ascent) - 1 - turn, asset.tread_depth_m)
            except RuntimeError:
                pass
            else:
                curved = {0: up, len(ascent) - 1: down}
                boundaries = [0, len(ascent) - 1, len(route) - 1]
    yaw = float(headings[0])
    frames = [(route[0].copy(), yaw, 0.0)]
    turnaround_index = turnaround_end = None
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if start == len(ascent) - 1:
            turnaround_index = len(frames) - 1
        for yaw in yaw_steps(yaw, headings[start], angular_speed, 1.0 / fps,
                             motion_config.get("max_angular_acceleration_radps2",
                                               DEFAULT_ANGULAR_ACCELERATION)):
            frames.append((route[start].copy(), yaw, len(frames) / fps))
        if start == len(ascent) - 1:
            turnaround_end = len(frames) - 1
        positions, angles = (curved[start] if curved else
                             _flight_positions(pathfinder, route[start:end + 1], motion_config))
        for index, position in enumerate(positions[1:], start=1):
            if angles is not None:
                yaw += float(angles[index] - angles[index - 1])
            frames.append((position, yaw, len(frames) / fps))

    if turnaround_index is None:
        raise RuntimeError("路线没有在顶部平台生成掉头动作")
    error = 0.0
    if len(centers):
        target = centers[:, [0, 2]]
        for phase in (frames[:turnaround_index + 1], frames[turnaround_end:]):
            xz = np.asarray([frame[0] for frame in phase])[:, [0, 2]]
            distances = np.linalg.norm(xz[:, None, :] - target[None, :, :], axis=2)
            error = max(error, float(distances.min(axis=0).max()))
    return StairTrajectory(
        route_points=route, frames=frames,
        tread_centers_up=centers.copy(),
        tread_centers_down=centers[::-1].copy(),
        turnaround_index=turnaround_index, centerline_max_error_m=error,
        forced_tread_center_count=len(centers), turnaround_end_index=turnaround_end)


__all__ = ["StairTrajectory", "build_stair_round_trip"]
