"""验证业务包的规范导入入口与根目录兼容模块共享实现。"""

import unittest


class BusinessPackageLayoutTest(unittest.TestCase):
    """检查迁移中的导航能力保持旧导入兼容。"""

    def test_motion_modules_are_available_from_navigation_package(self):
        """运动学与运动原语可从 navigation 业务包直接导入。"""
        from src.navigation.motion import build_linear_segment, yaw_steps
        from src.navigation.motion_primitives import time_parameterize_path

        self.assertTrue(callable(build_linear_segment))
        self.assertTrue(callable(yaw_steps))
        self.assertTrue(callable(time_parameterize_path))

    def test_legacy_motion_imports_share_canonical_modules(self):
        """旧模块名解析到同一规范模块，避免状态和补丁出现双份。"""
        import src.motion as legacy_motion
        import src.motion_primitives as legacy_primitives
        import src.navigation.motion as canonical_motion
        import src.navigation.motion_primitives as canonical_primitives

        self.assertIs(legacy_motion, canonical_motion)
        self.assertIs(legacy_primitives, canonical_primitives)

    def test_navigation_motion_import_does_not_load_habitat(self):
        """纯运动能力的导入不应触发 Habitat 仿真器依赖。"""
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, "-c", (
                "import sys; import src.navigation.motion; "
                "import src.navigation.motion_primitives; "
                "assert 'habitat_sim' not in sys.modules"
            )],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_planner_imports_navigation_dependencies_without_legacy_modules(self):
        """导航规划包不应把根目录兼容模块当作内部实现依赖。"""
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, "-c", (
                "import sys; import src.navigation.planner; "
                "assert 'src.motion' not in sys.modules; "
                "assert 'src.motion_primitives' not in sys.modules"
            )],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_pipeline_imports_canonical_business_packages(self):
        """正式单路线流程不应依赖迁移期根目录兼容模块。"""
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, "-c", (
                "import sys; import src.pipeline; "
                "assert not any(name in sys.modules for name in ("
                "'src.planning', 'src.motion_primitives', "
                "'src.mcap_output', 'src.output_manifest'))"
            )],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_planner_has_navigation_package_as_canonical_module(self):
        """规划实现位于 navigation，旧 planning 路径只保留兼容别名。"""
        import src.navigation.planner as canonical_planner
        import src.planning as legacy_planner

        self.assertIs(legacy_planner, canonical_planner)
        self.assertTrue(callable(canonical_planner.choose_route))
        self.assertIs(canonical_planner._SNAPPED_CANDIDATE_CACHE,
                      legacy_planner._SNAPPED_CANDIDATE_CACHE)

    def test_camera_prior_is_a_separate_navigation_capability(self):
        """相机先验独立成模块且规划旧入口复用该模块缓存。"""
        import src.navigation.camera_prior as camera_prior
        import src.navigation.planner as planner

        self.assertIs(planner._SNAPPED_CANDIDATE_CACHE,
                      camera_prior._SNAPPED_CANDIDATE_CACHE)
        self.assertIs(planner.load_camera_trajectory,
                      camera_prior.load_camera_trajectory)
        self.assertIs(planner._snapped_camera_candidates,
                      camera_prior._snapped_camera_candidates)

    def test_obstacle_capabilities_have_a_canonical_business_package(self):
        """障碍物场景、编排和资产解析从 obstacles 业务包提供。"""
        from src.obstacles.asset_geometry import glb_vertical_bounds
        from src.obstacles.orchestration import build_obstacle_scenario
        from src.obstacles.placement import scenario_obstacles
        from src.obstacles.scenarios import SCENARIO_TAGS
        from src.navigation.avoidance import plan_around_obstacles

        self.assertTrue(callable(glb_vertical_bounds))
        self.assertTrue(callable(build_obstacle_scenario))
        self.assertTrue(callable(plan_around_obstacles))
        self.assertTrue(callable(scenario_obstacles))
        self.assertIn("edge_follow", SCENARIO_TAGS)

    def test_obstacle_compatibility_exports_share_canonical_implementations(self):
        """旧场景与避障模块只提供兼容导出，不形成第二套实现。"""
        import src.avoidance as legacy_avoidance
        import src.navigation.avoidance as navigation_avoidance
        import src.navigation_scenarios as legacy_scenarios
        import src.obstacles.scenarios as obstacle_scenarios

        self.assertIs(legacy_scenarios.scenario_obstacles,
                      obstacle_scenarios.scenario_obstacles)
        self.assertIs(legacy_scenarios.plan_around_obstacles,
                      navigation_avoidance.plan_around_obstacles)
        self.assertIs(legacy_avoidance._astar, navigation_avoidance.astar)

    def test_legacy_astar_patch_is_used_by_obstacle_planner(self):
        """旧入口替换 `_astar` 时，障碍物编排仍应使用被替换的规划器。"""
        from unittest.mock import patch

        import numpy as np

        from src.avoidance import plan_around_obstacles
        from src.obstacles.placement import scenario_obstacles

        class FlatPathfinder:
            """提供有限范围的可行地面，避免测试依赖 Habitat。"""

            def get_bounds(self):
                return np.array([[-5.0, 0.0, -5.0], [5.0, 0.0, 5.0]])

            def snap_point(self, point):
                return np.asarray(point, dtype=np.float32)

            def is_navigable(self, point, *args):
                return True

        points = np.array([[0.0, 0.0, -2.0], [0.0, 0.0, 2.0]])
        config = {
            "navmesh": {"agent_width_m": 0.4},
            "navigation_scenarios": {
                "proxy_radius_m": 0.2,
                "safety_margin_m": 0.1,
                "grid_resolution_m": 0.1,
                "trajectory_smoothing_margin_m": 0.1,
                "corridor_width_m": 2.0,
                "detour_approach_m": 0.7,
                "max_search_cells": 10000,
            },
        }
        obstacles = scenario_obstacles("obstacle_goal_bypass", points, config, 4)
        calls = []

        def patched_astar(*args):
            """返回一条最小替代路线并记录旧补丁是否穿透兼容层。"""
            calls.append(args)
            return np.asarray([args[1], args[2]], dtype=np.float32)

        with patch("src.avoidance._astar", side_effect=patched_astar):
            route, descriptors = plan_around_obstacles(
                FlatPathfinder(), points, obstacles, config)

        self.assertEqual(len(calls), 1)
        np.testing.assert_allclose(route[0], points[0])
        np.testing.assert_allclose(route[-1], points[-1])
        self.assertTrue(descriptors[0]["triggered"])

    def test_obstacle_business_import_does_not_load_legacy_modules(self):
        """规范障碍物包不应反向导入根目录兼容模块。"""
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, "-c", (
                "import sys; import src.obstacles.scenarios; "
                "assert 'src.navigation_scenarios' not in sys.modules; "
                "assert 'src.avoidance' not in sys.modules; "
                "assert 'src.navigation.avoidance' not in sys.modules"
            )],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_simulation_obstacle_rendering_is_separate_from_planning(self):
        """仿真障碍物渲染能力与无 Habitat 的规划实现分离。"""
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, "-c", (
                "import sys; import src.navigation.avoidance; "
                "assert 'habitat_sim' not in sys.modules; "
                "import src.simulation.obstacles; "
                "assert 'src.navigation_scenarios' not in sys.modules"
            )],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_recording_capabilities_have_a_canonical_business_package(self):
        """MCAP 与产物清单应从 recording 业务包提供。"""
        from src.recording.mcap import NavigationMcapWriter
        from src.recording.manifest import build_route_manifest, write_json_atomic

        self.assertTrue(callable(NavigationMcapWriter))
        self.assertTrue(callable(build_route_manifest))
        self.assertTrue(callable(write_json_atomic))

    def test_recording_compatibility_modules_share_canonical_implementations(self):
        """旧记录模块只作兼容转发，不形成第二份实现。"""
        import src.mcap_output as legacy_mcap
        import src.output_manifest as legacy_manifest
        import src.recording.mcap as canonical_mcap
        import src.recording.manifest as canonical_manifest

        self.assertIs(legacy_mcap, canonical_mcap)
        self.assertIs(legacy_manifest, canonical_manifest)

    def test_batch_capabilities_have_a_canonical_business_package(self):
        """批次规划、续跑和失败汇总应从 batch 业务模块提供。"""
        import src.batch as canonical_batch
        import src.cli as cli

        self.assertTrue(callable(canonical_batch.run_batch))
        self.assertIs(cli.run_batch, canonical_batch.run_batch)
        self.assertIs(cli.is_route_complete, canonical_batch.is_route_complete)

    def test_navmesh_bake_belongs_to_simulation_package(self):
        """NavMesh 烘焙应属于仿真适配层而不是 CLI 实现。"""
        import src.cli as cli
        from src.simulation import navmesh

        self.assertTrue(callable(navmesh.bake_scene_navmesh))
        self.assertIs(cli.bake_scene_navmesh, navmesh.bake_scene_navmesh)

    def test_visualization_is_a_business_package_with_legacy_imports(self):
        """可视化应成为包，旧入口仍导出既有绘图接口。"""
        import src.visualization as visualization
        from src.visualization.topdown import topdown_plots

        self.assertTrue(hasattr(visualization, "__path__"))
        self.assertIs(visualization.topdown_plots, topdown_plots)

    def test_visualization_refresh_declares_runtime_dependencies(self):
        """可视化刷新入口应显式声明迁移前由 CLI 提供的运行时依赖。"""
        import json

        import yaml

        from src.config import resolve_path
        import src.visualization.refresh as refresh

        self.assertIs(refresh.json, json)
        self.assertIs(refresh.yaml, yaml)
        self.assertIs(refresh.resolve_path, resolve_path)


if __name__ == "__main__":
    unittest.main()
