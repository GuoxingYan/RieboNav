"""验证动态行人发布入口不依赖实验目录且使用调用者提供的场景。"""
import importlib
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


class DynamicReleaseTest(unittest.TestCase):
    """保护批量、渲染与碰撞检测之间的正式接口。"""

    def test_batch_and_camera_modules_import_without_scratch(self):
        """批量和相机模块必须从正式包导入，无需实验目录。"""
        for name in ("scripts.obstacles.run_pedestrian_crossing_batch",
                     "scripts.rendering.render_dynamic_avoidance_camera",
                     "scripts.obstacles.people.render_occlusion_demo"):
            with self.subTest(module=name):
                self.assertIsNotNone(importlib.import_module(name))

    def test_dataset_writer_uses_supplied_scene_directory(self):
        """生成的场景配置必须引用调用者指定的资源而不是默认场景。"""
        from scripts.obstacles.people.render_gamma_avatars import write_dataset
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            source, output = root / "source", root / "output"
            scene = write_dataset(root / "driver.pkl", None, output, scene_dir=source)
            config = json.loads((scene.parent.parent / "wanda.scene_dataset_config.json").read_text())
            stage = json.loads((scene.parent.parent / "stages/wanda_dynamic.stage_config.json").read_text())
            self.assertEqual(config["navmesh_instances"]["wanda_dynamic"], str(source / "wanda.navmesh"))
            self.assertEqual(stage["render_asset"], str(source / "wanda_crop.gs.ply"))

    def test_dataset_resolves_avatar_paths_and_rejects_wrong_fps(self):
        """相对资源目录转换成绝对路径，非 40 FPS 的 driver 不可用于渲染。"""
        from scripts.obstacles.people.render_gamma_avatars import write_dataset
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            driver = root / "driver.pkl"
            driver.write_bytes(pickle.dumps({"fps": 40.0}))
            relative_avatar = Path(os.path.relpath(root / "avatars"))
            scene = write_dataset(driver, "avatar1", root / "out", avatar_root=relative_avatar)
            avatar = json.loads(scene.read_text())["gaussian_avatars"][0]
            self.assertEqual(avatar["canonical_gaussians"],
                             str(root / "avatars/avatar1/canonical_gs.npz"))
            driver.write_bytes(pickle.dumps({"fps": 30.0}))
            with self.assertRaisesRegex(ValueError, "40 FPS"):
                write_dataset(driver, "avatar1", root / "other")

    def test_collision_clearance_returns_minimum_across_all_frames(self):
        """首帧碰撞不能使检测器忽略后续更深的碰撞。"""
        from src.obstacles.pedestrians.collision import minimum_capsule_clearance
        first = np.array([[[0, 0, 0, 0, 0, 0, .5]], [[0, 0, 0, 0, 0, 0, .5]]])
        second = np.array([[[.75, 0, 0, .75, 0, 0, .5]], [[0, 0, 0, 0, 0, 0, .5]]])
        self.assertAlmostEqual(minimum_capsule_clearance(first, second), -1.0)

    def test_robot_rejects_bent_or_blocked_route(self):
        """弯曲路径或被 NavMesh 裁剪的步进不得伪造到达终点。"""
        from scripts.navigation.generate_point_to_point_collision import build_robot

        class Finder:
            """模拟通畅或被障碍裁剪的 NavMesh 步进。"""
            def __init__(self, blocked=False):
                """记录是否模拟受阻。"""
                self.blocked = blocked

            def try_step(self, start, target):
                """返回请求位置或裁剪后的中点。"""
                return (start + target) / 2 if self.blocked else target

        with self.assertRaises(RuntimeError):
            build_robot(Finder(), [[0, 0, 0], [1, 0, 1], [2, 0, 0]])
        with self.assertRaises(RuntimeError):
            build_robot(Finder(True), [[0, 0, 0], [2, 0, 0]])
        positions, _, _ = build_robot(Finder(), [[0, 0, 0], [2, 0, 0]])
        np.testing.assert_allclose(positions[-1], [2, 0, 0], atol=1e-4)

    def test_collision_metrics_use_pedestrian_start_delay(self):
        """碰撞检查必须按照生成报告的起播偏移定位人体胶囊。"""
        from scripts.navigation.run_point_to_point_avoidance import _collision_metrics
        states = np.zeros((3, 5))
        times = np.array([0., 1., 2.])
        capsules = np.array([[[0., 0., 0., 0., 0., 0., .2]],
                             [[10., 0., 0., 10., 0., 0., .2]]])
        result, _ = _collision_metrics(states, times, capsules, 1., .2, 1.)
        self.assertGreaterEqual(result["first_collision_time_s"], 1.)

    def test_resample_frames_uses_timestamps_and_unwraps_yaw(self):
        """输出帧按目标时间采样，跨越角度边界时不反向旋转。"""
        from scripts.obstacles.run_pedestrian_crossing_batch import _resample_frames
        frames = [(np.array([0., 0., 0.]), 3., 0.),
                  (np.array([2., 0., 0.]), -3., 1.)]
        result = _resample_frames(frames, 2.)
        np.testing.assert_allclose([item[2] for item in result], [0., .5, 1.])
        self.assertAlmostEqual(result[1][0][0], 1.)
        self.assertAlmostEqual(result[1][1], np.pi)

    def test_render_frames_reject_collisions_after_resampling(self):
        """输出轨迹重新碰撞时不得沿用控制轨迹的成功报告。"""
        from scripts.obstacles.run_pedestrian_crossing_batch import _validate_render_frames
        frames = [(np.array([-1., 0., 0.]), 0., 0.),
                  (np.array([1., 0., 0.]), 0., 1.)]
        tracks = [{"capsules": np.array([[[0., 0., 0., 0., 0., 0., .3]],
                                           [[0., 0., 0., 0., 0., 0., .3]]]),
                   "fps": 1., "time_begin_s": 0.}]
        with self.assertRaisesRegex(RuntimeError, "碰撞"):
            _validate_render_frames(frames, tracks, .3)

    def test_camera_states_follow_npz_timestamps(self):
        """视频帧率变化时相机仍按原始轨迹时间运行。"""
        from scripts.rendering.render_dynamic_avoidance_camera import resample_camera_states
        states = np.array([[0., 0., 3.], [2., 0., -3.]])
        result = resample_camera_states(states, [0., 1.], [0., .5, 1., 1.5])
        np.testing.assert_allclose(result[:, 0], [0., 1., 2., 2.])
        self.assertAlmostEqual(result[1, 2], np.pi)

    def test_retry_does_not_overwrite_existing_case(self):
        """重试目录已存在时保留其全部内容。"""
        from scripts.obstacles.run_pedestrian_crossing_batch import run_case
        with tempfile.TemporaryDirectory() as directory:
            existing = Path(directory) / "resample_01/case_0000"
            existing.mkdir(parents=True)
            marker = existing / "marker"
            marker.write_text("original")
            with self.assertRaises(FileExistsError):
                run_case(0, {}, None, Path(directory), None, resample_index=1)
            self.assertEqual(marker.read_text(), "original")

    def test_direct_occlusion_script_help(self):
        """脚本从仓库外启动且未设置 PYTHONPATH 时也能解析参数。"""
        root = Path(__file__).resolve().parents[1]
        environment = dict(os.environ)
        environment.pop("PYTHONPATH", None)
        result = subprocess.run([sys.executable, str(root / "scripts/obstacles/people/render_occlusion_demo.py"),
                                 "--help"], cwd="/tmp", env=environment,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
