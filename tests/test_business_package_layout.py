"""验证源代码按业务能力分包并保持依赖边界。"""

import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class BusinessPackageLayoutTest(unittest.TestCase):
    """检查正式模块的可导入性和运行时依赖边界。"""

    def test_navigation_packages_import_without_habitat(self):
        """纯导航算法不应加载 Habitat 仿真器。"""
        result = subprocess.run(
            [sys.executable, "-c", (
                "import sys; import src.navigation.motion; "
                "import src.navigation.motion_primitives; "
                "assert 'habitat_sim' not in sys.modules"
            )], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_business_workflow_uses_its_domain_package(self):
        """单路线流程通过 generation 业务包导入。"""
        result = subprocess.run(
            [sys.executable, "-c", "import src.generation.workflow"],
            capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((ROOT / "src" / "compat").exists())

    def test_obstacle_and_navigation_capabilities_are_separate(self):
        """障碍物场景与路线避障分别由对应业务包提供。"""
        from src.navigation.avoidance import plan_around_obstacles
        from src.obstacles.asset_geometry import glb_vertical_bounds
        from src.obstacles.orchestration import build_edge_follow_scenario
        from src.obstacles.placement import scenario_obstacles
        from src.obstacles.scenarios import SCENARIO_TAGS

        self.assertTrue(callable(plan_around_obstacles))
        self.assertTrue(callable(glb_vertical_bounds))
        self.assertTrue(callable(build_edge_follow_scenario))
        self.assertTrue(callable(scenario_obstacles))
        self.assertIn("edge_follow", SCENARIO_TAGS)

    def test_recording_and_batch_apis_are_in_their_business_packages(self):
        """记录、续跑和批处理通过正式能力入口提供。"""
        from src.generation.batch import run_batch
        from src.generation.resume import is_route_complete
        from src.recording.manifest import build_route_manifest
        from src.recording.mcap import NavigationMcapWriter

        self.assertTrue(callable(run_batch))
        self.assertTrue(callable(is_route_complete))
        self.assertTrue(callable(build_route_manifest))
        self.assertTrue(callable(NavigationMcapWriter))

    def test_visualization_is_a_package(self):
        """可视化入口由独立业务包导出。"""
        import src.visualization as visualization
        from src.visualization.topdown import topdown_plots

        self.assertTrue(hasattr(visualization, "__path__"))
        self.assertIs(visualization.topdown_plots, topdown_plots)


if __name__ == "__main__":
    unittest.main()
