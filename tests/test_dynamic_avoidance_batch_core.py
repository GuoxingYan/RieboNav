"""批量动态避障轨迹变换与多人安全筛选的回归测试。"""

import unittest

import numpy as np

from src.navigation.avoidance_candidates import (
    combine_lateral_detours, route_has_lateral_corridor,
)
from src.navigation.route_geometry import project_route_stations
from src.obstacles.pedestrians.crossing import sample_crossing_stations
from src.obstacles.pedestrians.transform import align_driver_segment, transform_driver


class BatchCoreTests(unittest.TestCase):
    """验证可复现行人采样、SMPL-X刚体变换和多人绕行几何。"""

    def test_crossing_stations_are_reproducible_and_separated(self):
        """固定种子产生可复现且满足最小间距的交会站位。"""
        route = np.column_stack((np.arange(101, dtype=float), np.zeros(101)))
        first = sample_crossing_stations(route, 3, 17, 8.0, 2.0)
        second = sample_crossing_stations(route, 3, 17, 8.0, 2.0)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(first), 3)
        self.assertGreaterEqual(np.diff(np.sort(first)).min(), 8.0)
        self.assertTrue(np.all((first >= 2.0) & (first <= 98.0)))

    def test_route_corridor_filter_accepts_open_side_and_rejects_narrow_route(self):
        """路线筛选器只接受完整偏移都落在可行走宽度内的绕行侧。"""
        class CorridorPathfinder:
            """提供以 z 轴半宽模拟的确定性可行走区域。"""

            def __init__(self, half_width):
                """初始化测试走廊的半宽。"""
                self.half_width = half_width

            def snap_point(self, point):
                """测试场景中的任意查询点保持原位。"""
                return np.asarray(point, dtype=np.float32)

            def is_navigable(self, point, max_y_delta):
                """仅当横向坐标位于走廊边界内时报告可行走。"""
                return abs(float(point[2])) <= self.half_width

        route = np.array([[0.0, 0.0], [12.0, 0.0]])
        self.assertTrue(route_has_lateral_corridor(
            CorridorPathfinder(1.05), route, [6.0], 0.0, [0.8, 1.0]))
        self.assertFalse(route_has_lateral_corridor(
            CorridorPathfinder(0.7), route, [6.0], 0.0, [0.8, 1.0]))

    def test_driver_transform_preserves_capsule_and_joint_offsets(self):
        """刚体换道后骨骼、根位移和碰撞胶囊共享同一变换。"""
        driver = {
            "transl": np.array([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]),
            "navmesh_path": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            "global_orient": np.zeros((2, 3)),
            "joint_mats": np.tile(np.eye(4), (2, 55, 1, 1)),
            "proxy_capsules": np.zeros((2, 54, 7), dtype=float),
        }
        driver["joint_mats"][..., :3, 3] = driver["transl"][:, None, :]
        driver["proxy_capsules"][..., :3] = driver["transl"][:, None, :]
        driver["proxy_capsules"][..., 3:6] = driver["transl"][:, None, :]
        driver["proxy_capsules"][..., 6] = 0.2
        result = transform_driver(driver, np.array([5.0, 0.0]), np.array([5.0, 1.0]),
                                  0.0)
        np.testing.assert_allclose(result["transl"][:, [0, 2]], [[5, 0], [5, 1]])
        np.testing.assert_allclose(result["joint_mats"][:, 0, :3, 3], result["transl"])
        np.testing.assert_allclose(result["proxy_capsules"][:, 0, :3], result["transl"])
        np.testing.assert_allclose(result["navmesh_path"][:, 1], 0.0)
        self.assertAlmostEqual(float(result["proxy_capsules"][0, 0, 6]), 0.2)

    def test_shorter_crossing_does_not_shrink_person_geometry(self):
        """行人步行路线缩短时只压缩根轨迹进度，不缩小人体骨架和胶囊半径。"""
        driver = {
            "transl": np.array([[0.0, 1.0, 0.0], [10.0, 1.0, 0.0]]),
            "navmesh_path": np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
            "global_orient": np.zeros((2, 3)),
            "joint_mats": np.tile(np.eye(4), (2, 55, 1, 1)),
            "proxy_capsules": np.zeros((2, 54, 7), dtype=float),
        }
        driver["joint_mats"][..., :3, 3] = driver["transl"][:, None, :]
        driver["proxy_capsules"][..., :3] = driver["transl"][:, None, :]
        driver["proxy_capsules"][..., 3:6] = driver["transl"][:, None, :]
        driver["proxy_capsules"][..., 6] = 0.25
        result = transform_driver(driver, np.array([0.0, 0.0]), np.array([2.0, 0.0]),
                                  1.0)
        np.testing.assert_allclose(result["transl"][:, [0, 2]], [[0, 0], [2, 0]])
        np.testing.assert_allclose(result["proxy_capsules"][..., 6], 0.25)
        self.assertTrue(np.allclose(result["joint_mats"][..., :3, :3], np.eye(3)))
        np.testing.assert_allclose(result["navmesh_path"][:, 1], 1.0)

    def test_multiple_detours_accumulate_without_erasing_prior_crossing(self):
        """多个交会点的横移包络可叠加且每个站位都达到指定绕行侧距。"""
        route = np.column_stack((np.linspace(0.0, 20.0, 401), np.zeros(401)))
        stations, lateral, _ = combine_lateral_detours(
            route, [6.0, 14.0], [1.0, -1.0], 1.2,
            approach_m=3.0, clear_m=2.0, return_m=4.0)
        self.assertGreater(lateral[np.argmin(np.abs(stations - 6.0))], 1.1)
        self.assertLess(lateral[np.argmin(np.abs(stations - 14.0))], -1.1)
        self.assertAlmostEqual(lateral[0], 0.0)
        self.assertAlmostEqual(lateral[-1], 0.0)

    def test_route_station_projection_follows_bent_reference_route(self):
        """弯路线的机器人到达时刻按路线投影而不是实际弧长估算。"""
        route = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
        points = np.array([[0.0, 0.0], [8.0, 0.2], [10.2, 7.0]])
        np.testing.assert_allclose(project_route_stations(points, route), [0.0, 8.0, 17.0])


if __name__ == "__main__":
    unittest.main()
