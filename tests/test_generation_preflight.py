# 中文说明：验证批次先完成无渲染预检，再只渲染预检通过的路线。
"""验证批次预检阶段的调用顺序和失败隔离行为。"""

import json
import tempfile
import time
from types import SimpleNamespace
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
            events = []
            prepared_success = object()

            def fake_run_one(route_args, _config, render_sim=None,
                             render_enabled=True, prepared_route=None,
                             capture_prepared=False, write_preflight=True):
                """记录规划与渲染调用，并让第一条路线在规划时失败。"""
                events.append(("route", route_args.output.name, render_enabled))
                calls.append((route_args.output.name, render_enabled,
                              prepared_route, capture_prepared,
                              write_preflight, render_sim))
                if route_args.output.name == "route_0000" and not render_enabled:
                    error = RuntimeError("NavMesh 逐帧检查失败")
                    error.diagnostics = {"candidate_index": 2, "attempts": [
                        {"seed": 123, "reason": "A* 无路"}]}
                    raise error
                if not render_enabled:
                    return SimpleNamespace(prepared_route=prepared_success,
                                           report={"performance": {}})

            class FakeSession:
                """记录 Simulator 创建时机并提供单个可复用对象。"""

                def __init__(self):
                    """模拟 Simulator 构造时的非零资源加载时间。"""
                    time.sleep(0.02)

                def __enter__(self):
                    """记录进入会话并返回测试仿真对象。"""
                    events.append(("simulator",))
                    return "shared-simulator"

                def __exit__(self, *_args):
                    """模拟批次结束时释放共享仿真对象。"""
                    return False

            with (
                mock.patch("src.generation.batch.prepare_scene",
                           return_value=SimpleNamespace(
                               stage_path=root / "runtime-stage.json")),
                mock.patch("src.generation.batch.navmesh_cache_matches",
                           return_value=True),
                mock.patch("src.generation.batch.bake_scene_navmesh"),
                mock.patch("src.generation.batch.build_navigation_sensors",
                           side_effect=lambda *args, **kwargs:
                           events.append(("sensors",)) or []),
                mock.patch("src.generation.batch.hs.SimulatorConfiguration"),
                mock.patch("src.generation.batch.hs.agent.AgentConfiguration"),
                mock.patch("src.generation.batch.SimulatorSession",
                           side_effect=lambda **_kwargs: FakeSession()),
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
                ("route_0000", False, None, True, True, None),
                ("route_0001", False, None, True, True, None),
                ("route_0001", True, prepared_success, False, True,
                 "shared-simulator"),
            ])
            self.assertLess(events.index(("route", "route_0001", False)),
                            events.index(("simulator",)))
            self.assertLess(events.index(("simulator",)),
                            events.index(("route", "route_0001", True)))
            self.assertEqual(events.count(("simulator",)), 1)
            failure = json.loads(
                (output / "route_0000" / "failure.json").read_text(
                    encoding="utf-8"))
            self.assertEqual(failure["phase"], "preflight")
            self.assertIn("NavMesh 逐帧检查失败", failure["error"])
            self.assertEqual(failure["diagnostics"]["details"]["candidate_index"], 2)
            self.assertEqual(
                failure["diagnostics"]["details"]["attempts"][0]["seed"], 123)
            performance = json.loads(
                (output / "batch_performance.json").read_text(encoding="utf-8"))
            self.assertEqual(performance["planned_route_count"], 1)
            self.assertEqual(performance["rendered_route_count"], 1)
            self.assertGreaterEqual(
                performance["simulator_initialization_seconds"], 0.02)
            for stage in ("navmesh_cache_or_bake_seconds",
                          "route_planning_seconds",
                          "simulator_initialization_seconds",
                          "route_finalization_seconds", "total_seconds"):
                self.assertGreaterEqual(performance[stage], 0.0)

    def test_clearance_checks_continuous_segments_between_frames(self):
        """最近净距应计算逐帧线段，而不是只比较帧位置采样点。"""
        trajectory = np.asarray([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        self.assertAlmostEqual(
            _minimum_distance_to_trajectory(trajectory, [0.0, 0.0, 0.0]), 0.0)

    def test_completed_routes_do_not_initialize_render_simulator(self):
        """续跑已完成批次时不应加载 Gaussian Simulator。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "wanda.navmesh").touch()
            config_path = root / "config.yaml"
            config_path.write_text("navigation:\n  seed: 17\n", encoding="utf-8")
            args = BatchOptions(
                config=config_path, scene_dir=root,
                output=root / "batch", count=1, single=False, force=False,
                skip_bake=True, bake_only=False)
            config = {
                "scene": {"directory": str(root)},
                "generation": {"trajectory_count": 1},
                "navigation": {"seed": 17},
                "navmesh": {"cell_size_m": 0.05, "cell_height_m": 0.05,
                            "agent_width_m": 0.75, "agent_radius_m": 0.375,
                            "agent_height_m": 0.45, "max_climb_m": 0.2,
                            "max_slope_deg": 35.0, "edge_max_error_m": 0.0},
                "output": {},
            }
            with (
                mock.patch("src.generation.batch.navmesh_cache_matches",
                           return_value=True),
                mock.patch("src.generation.batch.load_route_report",
                           return_value={}),
                mock.patch("src.generation.batch.is_route_complete",
                           return_value=True),
                mock.patch("src.generation.batch.SimulatorSession",
                           side_effect=AssertionError("不应创建 Simulator")),
                mock.patch("src.generation.batch.prepare_scene",
                           side_effect=AssertionError("无待渲染路线时不应准备场景")),
                mock.patch("src.generation.batch.build_navigation_sensors",
                           side_effect=AssertionError("不应构造渲染传感器")),
                mock.patch("src.generation.batch.write_batch_manifest"),
            ):
                run_batch(args, config)
            performance = json.loads(
                (args.output / "batch_performance.json").read_text(
                    encoding="utf-8"))
            self.assertEqual(performance["planned_route_count"], 0)
            self.assertEqual(performance["simulator_initialization_seconds"], 0)

    def test_disabled_preflight_and_bake_only_preserve_lazy_simulator_paths(self):
        """关闭预检时不落预检报告，bake-only 不创建渲染 Simulator。"""
        for preflight_enabled, bake_only in ((False, False), (True, True)):
            with self.subTest(preflight_enabled=preflight_enabled,
                              bake_only=bake_only):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    (root / "wanda.navmesh").touch()
                    config_path = root / "config.yaml"
                    config_path.write_text(
                        "navigation:\n  seed: 17\n", encoding="utf-8")
                    args = BatchOptions(
                        config=config_path, scene_dir=root,
                        output=root / "batch", count=1, single=False, force=True,
                        skip_bake=True, bake_only=bake_only)
                    config = {
                        "scene": {"directory": str(root)},
                        "generation": {"trajectory_count": 1,
                                       "preflight_before_render": preflight_enabled},
                        "navigation": {"seed": 17},
                        "navmesh": {"cell_size_m": 0.05, "cell_height_m": 0.05,
                                    "agent_width_m": 0.75,
                                    "agent_radius_m": 0.375,
                                    "agent_height_m": 0.45, "max_climb_m": 0.2,
                                    "max_slope_deg": 35.0,
                                    "edge_max_error_m": 0.0},
                        "output": {},
                    }
                    calls = []
                    prepared_route = object()

                    def fake_run_one(route_args, _config, render_sim=None,
                                     render_enabled=True, prepared_route=None,
                                     capture_prepared=False, write_preflight=True):
                        """记录规划和渲染阶段参数并返回可复用路线对象。"""
                        calls.append((render_enabled, capture_prepared,
                                      write_preflight, prepared_route, render_sim))
                        if not render_enabled:
                            return SimpleNamespace(
                                prepared_route=prepared_route_value,
                                report={"performance": {}})

                    prepared_route_value = prepared_route
                    session = mock.MagicMock()
                    session.__enter__.return_value = "shared-simulator"
                    with (
                        mock.patch("src.generation.batch.prepare_scene",
                                   return_value=SimpleNamespace(
                                       stage_path=root / "runtime-stage.json")),
                        mock.patch("src.generation.batch.navmesh_cache_matches",
                                   return_value=True),
                        mock.patch("src.generation.batch.build_navigation_sensors",
                                   return_value=[]),
                        mock.patch("src.generation.batch.hs.SimulatorConfiguration"),
                        mock.patch("src.generation.batch.hs.agent.AgentConfiguration"),
                        mock.patch("src.generation.batch.SimulatorSession",
                                   return_value=session) as simulator_factory,
                        mock.patch("src.generation.batch.is_route_complete",
                                   return_value=False),
                        mock.patch("src.generation.batch.load_route_report",
                                   return_value={}),
                        mock.patch("src.generation.batch.run_one",
                                   side_effect=fake_run_one),
                        mock.patch("src.generation.batch.write_batch_manifest"),
                    ):
                        run_batch(args, config)

                    self.assertEqual(calls[0][:3],
                                     (False, True, preflight_enabled))
                    self.assertIsNone(calls[0][3])
                    self.assertIs(calls[1][3], prepared_route)
                    if bake_only:
                        simulator_factory.assert_not_called()
                        self.assertIsNone(calls[1][4])
                    else:
                        simulator_factory.assert_called_once()
                        self.assertEqual(calls[1][4], "shared-simulator")
                    performance = json.loads(
                        (args.output / "batch_performance.json").read_text(
                            encoding="utf-8"))
                    self.assertEqual(performance["rendered_route_count"],
                                     0 if bake_only else 1)


if __name__ == "__main__":
    unittest.main()
