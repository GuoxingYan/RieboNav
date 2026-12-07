"""同步变换行人根轨迹、关节矩阵和碰撞胶囊。"""

import math
import numpy as np
from src.navigation.route_geometry import _route_metrics, _sample_route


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
