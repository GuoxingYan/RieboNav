"""中文文件说明：构造逐级踩踏面中心、顶部掉头并逆序下楼的轨迹。"""

from dataclasses import dataclass
import math

import numpy as np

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
    dt = 1.0 / fps
    route = np.vstack((ascent, ascent[-2::-1]))
    frames = [(route[0].copy(), 0.0, 0.0)]
    time = 0.0
    yaw = 0.0
    turnaround_index = None
    for start, end in zip(route[:-1], route[1:]):
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length <= 1e-8:
            continue
        target_yaw = math.atan2(-float(delta[0]), -float(delta[2]))
        horizontal = float(np.linalg.norm(delta[[0, 2]]))
        if horizontal > 1e-8:
            yaw_delta = (target_yaw - yaw + math.pi) % (2 * math.pi) - math.pi
            turn_count = int(math.ceil(abs(yaw_delta) / (angular_speed * dt)))
            if np.allclose(start, landing, atol=1e-8):
                turnaround_index = len(frames) - 1
            for turn_index in range(1, turn_count + 1):
                time += dt
                frames.append((start.copy(),
                               yaw + yaw_delta * turn_index / turn_count, time))
            yaw = target_yaw
        count = max(1, int(math.ceil(length / (speed * dt))))
        for index in range(1, count + 1):
            point = start + delta * (index / count)
            snapped = np.asarray(
                pathfinder.snap_point(point.astype(np.float32)),
                dtype=np.float64)
            if (not np.isfinite(snapped).all()
                    or np.linalg.norm(snapped[[0, 2]] - point[[0, 2]]) > 0.01):
                raise RuntimeError("楼梯中心线插值点无法吸附到对应踏面")
            point[1] = snapped[1]
            if not pathfinder.is_navigable(point.astype(np.float32), 0.05):
                raise RuntimeError("楼梯中心线插值轨迹离开 NavMesh")
            time += dt
            frames.append((point.copy(), yaw, time))

    if turnaround_index is None:
        raise RuntimeError("路线没有在顶部平台生成掉头动作")
    return StairTrajectory(
        route_points=route, frames=frames,
        tread_centers_up=centers.copy(),
        tread_centers_down=centers[::-1].copy(),
        turnaround_index=turnaround_index, centerline_max_error_m=0.0,
        forced_tread_center_count=len(centers))


__all__ = ["StairTrajectory", "build_stair_round_trip"]
