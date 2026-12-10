# 中文说明：验证批次先完成无渲染预检，再只渲染预检通过的路线。
"""验证批次预检阶段的调用顺序和失败隔离行为。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src.generation.batch import run_batch
from src.generation.workflow import _minimum_distance_to_trajectory
from src.generation.types import BatchOptions


class GenerationPreflightTest(unittest.TestCase):
    """确认预检失败的路线不会进入耗时渲染阶段。"""

    def test_preflight_failure_is_recorded_without_rendering(self):
        """预检失败应写出阶段信息，并继续让其他路线执行渲染。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "batch"
            config_path = root / "config.yaml"
            config_path.write_text("navigation:\n  seed: 17\n", encoding="utf-8")
            args = BatchOptions(
                config=config_path, scene_dir=root, output=output, count=2,
                single=False, force=True, skip_bake=True, bake_only=False)
            config = {
                "scene": {"directory": str(root)},
                "generation": {"preflight_before_render": True},
                "navigation": {"seed": 17},
                "navmesh": {"cell_size_m": 0.05, "cell_height_m": 0.05,
                             "agent_width_m": 0.75,
                             "agent_radius_m": 0.375, "agent_height_m": 0.45,
                             "max_climb_m": 0.2, "max_slope_deg": 35.0,
                             "edge_max_error_m": 0.0},
                "output": {},
            }
            calls = []

            def fake_run_one(route_args, _config, render_sim=None,
                             render_enabled=True):
                """记录预检/渲染调用，并让第一条路线在预检时失败。"""
                calls.append((route_args.output.name, render_enabled))
                if route_args.output.name == "route_0000" and not render_enabled:
                    error = RuntimeError("NavMesh 逐帧检查失败")
                    error.diagnostics = {"candidate_index": 2, "attempts": [
                        {"seed": 123, "reason": "A* 无路"}]}
                    raise error

            with (
                mock.patch("src.generation.batch.navmesh_cache_matches",
                           return_value=True),
                mock.patch("src.generation.batch.bake_scene_navmesh"),
                mock.patch("src.generation.batch.build_navigation_sensors",
                           return_value=[]),
                mock.patch("src.generation.batch.hs.SimulatorConfiguration"),
                mock.patch("src.generation.batch.hs.agent.AgentConfiguration"),
                mock.patch("src.generation.batch.SimulatorSession"),
                mock.patch("src.generation.batch.load_route_report",
                           return_value=None),
                mock.patch("src.generation.batch.is_route_complete",
                           return_value=False),
                mock.patch("src.generation.batch.run_one", side_effect=fake_run_one),
                mock.patch("src.generation.batch.write_batch_manifest"),
            ):
                with self.assertRaises(RuntimeError):
                    run_batch(args, config)

            self.assertEqual(calls, [
                ("route_0000", False),
                ("route_0001", False),
                ("route_0001", True),
            ])
            failure = json.loads(
                (output / "route_0000" / "failure.json").read_text(
                    encoding="utf-8"))
            self.assertEqual(failure["phase"], "preflight")
            self.assertIn("NavMesh 逐帧检查失败", failure["error"])
            self.assertEqual(failure["diagnostics"]["details"]["candidate_index"], 2)
            self.assertEqual(
                failure["diagnostics"]["details"]["attempts"][0]["seed"], 123)

    def test_clearance_checks_continuous_segments_between_frames(self):
        """最近净距应计算逐帧线段，而不是只比较帧位置采样点。"""
        trajectory = np.asarray([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        self.assertAlmostEqual(
            _minimum_distance_to_trajectory(trajectory, [0.0, 0.0, 0.0]), 0.0)


if __name__ == "__main__":
    unittest.main()
