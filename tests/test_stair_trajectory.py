"""中文文件说明：验证楼梯逐级中心往返路线和顶部转向。"""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from src.navigation.stair_trajectory import build_stair_round_trip
from src.stairs.assets import StairAsset
from src.stairs.scenario import StairPlacement


class _FlatPathfinder:
    """为纯几何轨迹用例提供单一连通且全程可行的导航面。"""

    def is_navigable(self, point, _margin=0.0):
        """允许合成楼梯中心线上的点用于本地行为验证。"""
        return bool(np.isfinite(point).all())

    def snap_point(self, point):
        """合成路径使用输入中心作为精确导航表面位置。"""
        return np.asarray(point, dtype=np.float64)

    def get_island(self, _point):
        """将合成楼梯的所有点归入同一连通岛。"""
        return 0


class StairTrajectoryTest(unittest.TestCase):
    """检查往返方向的踏面覆盖和帧间连续性。"""

    def setUp(self):
        """构造一段六级直梯及其顶部平台。"""
        centers = np.asarray([[0.0, (i + 1) / 6, 2.4 - i * 0.32]
                              for i in range(6)])
        self.asset = StairAsset(
            asset_id="stair_000", asset_path=Path("stair_000.glb"),
            kind="straight", up_axis="Y", width_m=3.0,
            tread_depth_m=0.32, step_rise_m=1 / 6,
            tread_centers=centers,
            tread_normals=np.tile([0.0, 1.0, 0.0], (6, 1)),
            tread_node_names=tuple(f"tread_{i}" for i in range(6)),
            top_landing_center=np.asarray([0.0, 1.0, -0.5]),
            vertical_scale=1.0,
            source_bounds=np.asarray([[-1.5, 0.0, -1.0], [1.5, 1.0, 2.6]]))
        self.placement = StairPlacement(
            self.asset, np.zeros(3), 0.0,
            {"translation": [0.0, 0.0, 0.0], "yaw_rad": 0.0},
            Path("stair.navmesh"), "cache", Path("stair.obj"),
            Path("stair.stage_config.json"), np.asarray([0.0, 0.0, 2.56]))
        self.motion = {"fps": 10, "linear_speed_mps": 0.5,
                       "angular_speed_radps": 1.0}

    def test_round_trip_visits_every_tread_center_in_both_directions(self):
        """每级踏面中心严格按升序上行、逆序下行并原地掉头。"""
        trajectory = build_stair_round_trip(
            _FlatPathfinder(), self.placement, self.motion)
        positions = np.asarray([frame[0] for frame in trajectory.frames])
        for center in self.asset.tread_centers:
            distances = np.linalg.norm(positions - center, axis=1)
            self.assertGreaterEqual(np.count_nonzero(distances < 1e-6), 2)
        self.assertTrue(np.all(np.diff(trajectory.tread_centers_up[:, 1]) > 0))
        self.assertTrue(np.all(np.diff(trajectory.tread_centers_down[:, 1]) < 0))
        self.assertGreater(trajectory.turnaround_index, 0)
        np.testing.assert_allclose(
            trajectory.frames[trajectory.turnaround_index][0],
            self.asset.top_landing_center, atol=1e-6)
        self.assertGreater(
            np.linalg.norm(trajectory.frames[-1][0]
                           - self.asset.top_landing_center), 0.5)
        self.assertGreater(abs(trajectory.frames[-1][1]
                               - trajectory.frames[trajectory.turnaround_index][1]),
                           3.0)
        self.assertTrue(np.all(np.diff([frame[2] for frame in trajectory.frames]) > 0))
        self.assertLessEqual(float(np.max(np.abs(np.diff(
            [frame[1] for frame in trajectory.frames])))),
            self.motion["angular_speed_radps"] / self.motion["fps"] + 1e-8)

    def test_every_interpolated_position_stays_on_stair_centerline(self):
        """逐帧轨迹保持楼梯宽度方向中心，且每帧均通过 NavMesh 检查。"""
        trajectory = build_stair_round_trip(
            _FlatPathfinder(), self.placement, self.motion)
        positions = np.asarray([frame[0] for frame in trajectory.frames])
        self.assertLess(float(np.max(np.abs(positions[:, 0]))), 1e-8)
        self.assertEqual(trajectory.centerline_max_error_m, 0.0)

    def test_turning_flight_route_visits_intermediate_landing(self):
        """L/U 形梯段之间先经过转角平台，再沿第二段踏面上行。"""
        asset = StairAsset(
            **{**self.asset.__dict__,
               "tread_centers": np.asarray([
                   [0.0, 0.25, 1.0], [0.0, 0.5, 0.5],
                   [0.5, 0.75, 0.0], [1.0, 1.0, 0.0]]),
               "tread_node_names": (
                   "flight_0_tread_00", "flight_0_tread_01",
                   "flight_1_tread_00", "flight_1_tread_01"),
               "turn_landing_center": np.asarray([0.0, 0.5, 0.0]),
               "top_landing_center": np.asarray([1.0, 1.0, -0.5])})
        placement = StairPlacement(
            asset, self.placement.translation, self.placement.yaw_rad,
            self.placement.transform, self.placement.navmesh_path,
            self.placement.cache_key, self.placement.collision_mesh_path,
            self.placement.stage_config_path, self.placement.entry_point)

        trajectory = build_stair_round_trip(
            _FlatPathfinder(), placement, self.motion)

        self.assertEqual(len(trajectory.tread_centers_up), 4)
        self.assertTrue(np.any(np.all(np.isclose(
            trajectory.route_points, asset.turn_landing_center), axis=1)))
        turn_frames = [frame for frame in trajectory.frames
                       if np.allclose(frame[0], asset.turn_landing_center)]
        self.assertTrue(turn_frames)

    def test_wide_treads_follow_navmesh_without_forcing_tread_centers(self):
        """进深达到阈值时使用 NavMesh 路径，路线节点不逐级锁定踏面中心。"""
        wide_asset = StairAsset(
            **{**self.asset.__dict__, "tread_depth_m": 0.6})
        placement = StairPlacement(
            wide_asset, self.placement.translation, self.placement.yaw_rad,
            self.placement.transform, self.placement.navmesh_path,
            self.placement.cache_key, self.placement.collision_mesh_path,
            self.placement.stage_config_path, self.placement.entry_point)

        class _Pathfinder(_FlatPathfinder):
            """为宽踏面测试提供带中间折点的 NavMesh 最短路。"""

            def find_path(self, path):
                """返回入口到平台之间的一条合成可行路径。"""
                path.points = [path.requested_start,
                               np.asarray([0.02, 0.5, 0.8]),
                               path.requested_end]
                return True

        class _ShortestPath:
            """模拟 Habitat ShortestPath 的请求与结果字段。"""

            def __init__(self):
                """初始化短路径请求字段。"""
                self.points = []
                self.requested_start = None
                self.requested_end = None

        habitat_mock = SimpleNamespace(ShortestPath=_ShortestPath)
        with mock.patch.dict(sys.modules, {"habitat_sim": habitat_mock}):
            trajectory = build_stair_round_trip(
                _Pathfinder(), placement, self.motion)

        self.assertEqual(trajectory.forced_tread_center_count, 0)
        self.assertEqual(len(trajectory.tread_centers_up), 0)
        for center in wide_asset.tread_centers:
            self.assertFalse(np.any(np.linalg.norm(
                trajectory.route_points - center, axis=1) < 1e-8))


if __name__ == "__main__":
    unittest.main()
