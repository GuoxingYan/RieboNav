"""中文文件说明：验证楼梯逐级中心往返路线和顶部转向。"""

from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from src.navigation.motion_primitives import motion_smoothness
from src.navigation.stair_trajectory import build_stair_round_trip
from src.simulation.sensors import stair_camera_pitches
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

    def test_open_landings_turn_in_motion_and_keep_both_flights_centered(self):
        """L 和 U 平台应连续通过，只有顶端允许停下掉头，回程同样逐级踩点。"""
        for kind in ("l_turn", "u_turn"):
            with self.subTest(kind=kind):
                centers = np.array([[0., (i + 1) * 0.16, 1.48 - i * 0.32] for i in range(6)])
                if kind == "l_turn":
                    landing = [0., 0.48, 0.]
                    centers[3:, 0] = [0.84, 1.16, 1.48]
                    centers[3:, 2] = 0.
                else:
                    landing = [0.8, 0.48, 0.]
                    centers[3:, 0] = 1.6
                    centers[3:, 2] = [0.84, 1.16, 1.48]
                asset = replace(
                    self.asset, kind=kind, tread_centers=centers,
                    tread_node_names=tuple(f"flight_{i // 3}_tread_{i % 3}" for i in range(6)),
                    turn_landing_center=np.asarray(landing), top_landing_center=centers[-1])
                trajectory = build_stair_round_trip(
                    _FlatPathfinder(), replace(self.placement, asset=asset), self.motion)
                up, down = trajectory.turnaround_index, trajectory.turnaround_end_index
                xyz = np.asarray([f[0] for f in trajectory.frames])
                stopped = np.flatnonzero(np.linalg.norm(np.diff(xyz, axis=0), axis=1) < 1e-9)
                np.testing.assert_array_equal(stopped, np.arange(up, down))
                for phase in (xyz[:up + 1], xyz[down:][::-1]):
                    errors = np.linalg.norm(phase[:, None, :] - centers[None, :, :], axis=2)
                    self.assertTrue((np.diff(errors.argmin(axis=0)) > 0).all())
                    self.assertLess(errors.min(axis=0).max(), 1e-6)
                    self.assertLess(np.linalg.norm(phase - landing, axis=1).min(), 1e-6)
                stats = motion_smoothness(trajectory.frames, self.motion["fps"])
                self.assertLessEqual(stats["peak_speed_mps"], 0.5 + 1e-8)
                self.assertLessEqual(stats["peak_angular_acceleration_radps2"], 2.4 + 1e-8)

    def test_descent_camera_follows_turnaround_and_eases_back_at_exit(self):
        """按掉头实际帧号压低视线，抬头时不能跳变，且不影响上行段或排程前缀。"""
        events = [{"type": "stair_turnaround", "start_frame": 95, "end_frame": 133}]
        begin, target = np.radians([-15., -50.])
        angle = stair_camera_pitches(230, events, 10., begin, target)
        np.testing.assert_allclose(angle[:96], begin)
        np.testing.assert_allclose(angle[133:210], target)
        self.assertTrue(np.all(np.diff(angle[95:134]) <= 0.))
        self.assertTrue(np.all(np.diff(angle[209:]) >= 0.))
        self.assertAlmostEqual(angle[-1], begin)
        self.assertLess(np.max(abs(np.diff(angle))) * 10., 0.6)
        self.assertLess(np.max(abs(np.diff(angle, n=2))) * 100., 1.)
        with self.assertRaisesRegex(ValueError, "掉头"):
            stair_camera_pitches(230, [], 10., begin, target)

    def test_wide_treads_follow_navmesh_without_forcing_tread_centers(self):
        """进深达到阈值时使用 NavMesh 路径，路线节点不逐级锁定踏面中心。"""
        wide_asset = StairAsset(
            **{**self.asset.__dict__, "tread_depth_m": 0.5})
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
