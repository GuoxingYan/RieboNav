"""采集相机轨迹坐标变换和缓冲距离判定测试。"""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from src.navigation.planner import (_SNAPPED_CANDIDATE_CACHE, _snapped_camera_candidates,
                                _load_camera_trajectory_file, classify_camera_trajectory_islands,
                                route_within_camera_buffer,
                                choose_route, choose_weighted_camera_candidate)


class CameraTrajectoryPriorTest(unittest.TestCase):
    def setUp(self):
        positions = np.array([[x, 0.0, 0.0] for x in np.arange(0.0, 10.1, 0.5)])
        self.prior = {"tree": cKDTree(positions[:, [0, 2]])}

    def test_route_inside_buffer_is_accepted(self):
        points = np.array([[0.0, 0.0, 1.0], [10.0, 0.0, 1.0]])
        self.assertTrue(route_within_camera_buffer(points, self.prior, 2.0))

    def test_route_leaving_buffer_is_rejected(self):
        points = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 5.0], [10.0, 0.0, 0.0]])
        self.assertFalse(route_within_camera_buffer(points, self.prior, 2.0))

    def test_disabled_prior_accepts_any_route(self):
        points = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 100.0]])
        self.assertTrue(route_within_camera_buffer(points, None, 1.0))

    def test_route_selection_accepts_explicit_navmesh_path_with_camera_prior(self):
        """显式传入 NavMesh 路径时应进入相机候选分支，而不是抛出名称错误。"""
        class FakePathfinder:
            """提供路线选择前置查询所需的最小 NavMesh 接口。"""

            def __init__(self):
                """初始化一个面积足够但没有相机候选点的连通岛。"""
                self.num_islands = 1

            def island_area(self, island):
                """返回满足最小面积要求的连通岛面积。"""
                return 100.0

        config = {
            "navigation": {
                "seed": 7,
                "use_camera_trajectory_prior": True,
                "prefer_camera_trajectory_endpoints": True,
                "use_camera_trajectory_density_filter": False,
                "camera_trajectory_buffer_m": 5.0,
                "camera_anchor_snap_distance_m": 0.25,
                "island_index": None,
                "min_island_area_m2": 10.0,
                "start": None,
                "goal": None,
                "min_route_length_m": 5.0,
                "max_route_length_m": 20.0,
                "sample_attempts": 2,
            }
        }
        camera_prior = {"source_file": "cameras.json"}
        with patch("src.navigation.planner.load_camera_trajectory",
                   return_value=camera_prior), \
                patch("src.navigation.planner._snapped_camera_candidates",
                      return_value=(np.empty((0, 3)), np.empty((0,), dtype=np.int64))):
            with self.assertRaisesRegex(RuntimeError, "相机轨迹在所选 NavMesh 岛上不足两个候选点"):
                choose_route(FakePathfinder(), config, navmesh_path=Path("wanda.navmesh"))

    def test_dense_capture_points_receive_higher_sampling_probability(self):
        """按采集点密度加权时，高密度点的权重必须更大且归一化。"""
        candidates = np.array([[0., 0., 0.]] * 9 + [[1., 0., 0.]])
        rng = np.random.default_rng(23)
        samples = np.array([choose_weighted_camera_candidate(candidates, rng)[0]
                            for _ in range(1000)])
        self.assertGreater(float(np.mean(samples == 0.0)), 0.85)

    def test_weighted_camera_sampler_prefers_dense_positions(self):
        """按采集点频次抽样时，重复密集位置有更高出现概率。"""
        candidates = np.array([[0., 0., 0.]] * 9 + [[1., 0., 0.]])
        rng = np.random.default_rng(7)
        samples = np.array([choose_weighted_camera_candidate(candidates, rng)[0]
                            for _ in range(1000)])
        self.assertGreater(float(np.mean(samples == 0.0)), 0.85)

    def test_snapped_candidates_are_cached_by_input_files(self):
        import tempfile
        from pathlib import Path

        class FakePathfinder:
            def __init__(self):
                self.calls = 0

            def snap_point(self, position):
                self.calls += 1
                return position

            def get_island(self, position):
                return 0

            def is_navigable(self, position, max_y_delta):
                return True

        with tempfile.TemporaryDirectory() as directory:
            navmesh = Path(directory) / "wanda.navmesh"
            trajectory_file = Path(directory) / "cameras.json"
            navmesh.write_bytes(b"navmesh")
            trajectory_file.write_text("[]", encoding="utf-8")
            prior = {"source_file": str(trajectory_file),
                     "positions": np.array([[0., 0., 0.], [1., 0., 0.]])}
            _SNAPPED_CANDIDATE_CACHE.clear()
            first = FakePathfinder()
            points, islands = _snapped_camera_candidates(first, prior, navmesh, 2.0)
            self.assertEqual(first.calls, 2)

            second = FakePathfinder()
            cached_points, cached_islands = _snapped_camera_candidates(second, prior, navmesh, 2.0)
            self.assertEqual(second.calls, 0)
            np.testing.assert_array_equal(points, cached_points)
            np.testing.assert_array_equal(islands, cached_islands)

    def test_snapped_capture_anchor_keeps_captured_xz_and_ground_height(self):
        """采集轨迹吸附只校准 NavMesh 地面高度，不把端点横向挪离采集点。"""
        import tempfile
        from pathlib import Path

        class FakePathfinder:
            def snap_point(self, position):
                return np.array([position[0] + 0.01, -2.0, position[2]])

            def get_island(self, position):
                return 0

            def is_navigable(self, position, max_y_delta):
                return abs(float(position[1]) + 2.0) <= max_y_delta

        with tempfile.TemporaryDirectory() as directory:
            navmesh = Path(directory) / "wanda.navmesh"
            trajectory_file = Path(directory) / "cameras.json"
            navmesh.write_bytes(b"navmesh")
            trajectory_file.write_text("[]", encoding="utf-8")
            prior = {"source_file": str(trajectory_file),
                     "positions": np.array([[1., 0., 2.]]),
                     "anchor_snap_distance_m": 0.25,
                     "sampling_height_m": 0.45}
            _SNAPPED_CANDIDATE_CACHE.clear()
            points, islands = _snapped_camera_candidates(
                FakePathfinder(), prior, navmesh, 5.0)
        np.testing.assert_allclose(points, [[1., -2., 2.]])
        np.testing.assert_array_equal(islands, [0])

    def test_snapped_capture_anchor_rejects_horizontal_offsets_over_limit(self):
        """采集点吸附超过默认轨迹限制时，不能拿偏离 NavMesh 的点作为端点。"""
        import tempfile
        from pathlib import Path

        class FarPathfinder:
            def snap_point(self, position):
                return np.array([position[0] + 5.1, -2.0, position[2]])

            def get_island(self, position):
                return 0

            def is_navigable(self, position, max_y_delta):
                return True

        with tempfile.TemporaryDirectory() as directory:
            navmesh = Path(directory) / "wanda.navmesh"
            trajectory_file = Path(directory) / "cameras.json"
            navmesh.write_bytes(b"navmesh")
            trajectory_file.write_text("[]", encoding="utf-8")
            prior = {"source_file": str(trajectory_file),
                     "positions": np.array([[1., 0., 2.]]),
                     "anchor_snap_distance_m": 5.0}
            _SNAPPED_CANDIDATE_CACHE.clear()
            with self.assertRaisesRegex(RuntimeError, "无法吸附"):
                _snapped_camera_candidates(FarPathfinder(), prior, navmesh, 5.0)

    def test_density_filter_requires_points_and_area_density(self):
        keep, counts, density = classify_camera_trajectory_islands(
            np.array([100.0, 1000.0, 10.0]),
            np.array([0] * 30 + [1] * 2 + [2] * 1),
            min_points=5, min_points_per_100m2=1.0)
        self.assertTrue(keep[0])
        self.assertFalse(keep[1])
        self.assertFalse(keep[2])
        np.testing.assert_array_equal(counts, [30, 2, 1])
        self.assertAlmostEqual(density[0], 30.0)

    def test_capture_tracks_merge_cameras_per_frame_and_split_video_sequences(self):
        import json
        import tempfile
        from pathlib import Path

        cameras = [
            {"img_name": "VIDEO_A_000001_0", "position": [0.0, 0.0, 1.0]},
            {"img_name": "VIDEO_A_000001_1", "position": [0.0, 0.0, 1.0]},
            {"img_name": "VIDEO_A_000002_0", "position": [1.0, 0.0, 1.0]},
            {"img_name": "VIDEO_B_000001_0", "position": [10.0, 0.0, 1.0]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cameras.json"
            path.write_text(json.dumps(cameras), encoding="utf-8")
            prior = _load_camera_trajectory_file(str(path), path.stat().st_size,
                                                 path.stat().st_mtime_ns)
        self.assertEqual(len(prior["capture_segments"]), 2)
        self.assertEqual([len(segment) for segment in prior["capture_segments"]], [2, 1])
        np.testing.assert_allclose(prior["capture_segments"][0][:, 0], [0.0, 1.0])
        np.testing.assert_allclose(prior["capture_segments"][1][:, 0], [10.0])


if __name__ == "__main__":
    unittest.main()
