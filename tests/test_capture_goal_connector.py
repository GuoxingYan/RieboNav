# 中文说明：验证采集轨迹终点吸附不会因亚厘米连接重算整条 rich 轨迹。
"""覆盖丰富轨迹追加采集终点时的短连接边界。"""

import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src.navigation import planner


class CaptureGoalConnectorTest(unittest.TestCase):
    """确认极短吸附连接被忽略，保留原始 rich 路线点。"""

    def test_亚厘米连接不追加到丰富轨迹(self):
        """小于采样间隔十分之一的连接不应触发全路线时间参数化。"""
        start = np.asarray([1.0, 0.0, 2.0], dtype=np.float32)
        route = np.asarray([start, [2.0, 0.0, 2.0]], dtype=np.float32)
        target = np.asarray([2.0005, 0.0, 2.0], dtype=np.float32)

        class ShortestPath:
            """提供 Habitat 最短路径对象所需的最小字段。"""

            def __init__(self):
                """初始化请求端点和结果点列。"""
                self.requested_start = None
                self.requested_end = None
                self.points = []

        class Pathfinder:
            """为终点连接测试提供固定连通岛和路径结果。"""

            def get_island(self, _point):
                """将测试端点置于同一 NavMesh 连通岛。"""
                return 0

            def find_path(self, path):
                """返回从路线终点到亚厘米目标点的连接。"""
                path.points = np.asarray(
                    [path.requested_start, path.requested_end], dtype=np.float32)
                return True

        config = {
            "scene": {"directory": Path(".")},
            "navigation": {
                "use_camera_trajectory_prior": True,
                "prefer_camera_trajectory_endpoints": True,
                "camera_trajectory_buffer_m": 10.0,
            },
            "motion": {
                "smooth_navmesh_corners": False,
                "curve_sample_spacing_m": 0.05,
            },
        }
        with (
            mock.patch.object(planner, "load_camera_trajectory", return_value={}),
            mock.patch.object(
                planner, "_snapped_camera_candidates",
                return_value=(target.reshape(1, 3), np.asarray([0]))),
            mock.patch.object(planner, "route_within_camera_buffer", return_value=True),
            mock.patch.object(planner.hs, "ShortestPath", ShortestPath),
        ):
            updated_route, connector = planner.append_capture_goal(
                Pathfinder(), route, config, seed=1)

        np.testing.assert_array_equal(updated_route, route)
        self.assertEqual(connector.shape, (0, 3))


if __name__ == "__main__":
    unittest.main()
