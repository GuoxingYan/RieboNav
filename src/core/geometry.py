"""提供与仿真器无关的导航几何和配置计算。"""

import numpy as np


def navmesh_agent_radius(nav_config):
    """计算 NavMesh 代理半径，并叠加额外障碍物净距。"""
    width = float(nav_config["agent_width_m"])
    clearance = float(nav_config.get("obstacle_clearance_m", 0.0))
    if not np.isfinite(width) or width <= 0:
        raise ValueError("navmesh.agent_width_m 必须是有限正数")
    if not np.isfinite(clearance) or clearance < 0:
        raise ValueError("navmesh.obstacle_clearance_m 必须是有限非负数")
    return width / 2.0 + clearance


def minimum_horizontal_distance(positions, center):
    """求 Y-up 轨迹点到障碍物中心在 XZ 平面的最近距离。"""
    points = np.asarray(positions, dtype=np.float64)
    target = np.asarray(center, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError("轨迹位置必须是非空的 N×3 数组")
    if target.shape != (3,) or not np.isfinite(points).all() or not np.isfinite(target).all():
        raise ValueError("轨迹和中心坐标必须是有限的三维向量")
    return float(np.linalg.norm(points[:, [0, 2]] - target[[0, 2]], axis=1).min())


__all__ = ["navmesh_agent_radius", "minimum_horizontal_distance"]
