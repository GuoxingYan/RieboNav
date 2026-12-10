"""验证单路线流程的录制边界和渲染资源清理约定。"""

import ast
from pathlib import Path
import tempfile
import unittest

from src.generation.render import (_remove_render_obstacles,
                                  _render_timing_summary,
                                  _validate_rgb_quality)


ROOT = Path(__file__).resolve().parents[1]


class _FakeRigidObjectManager:
    """记录 Habitat 刚体对象的删除调用。"""

    def __init__(self):
        """初始化删除记录。"""
        self.removed_ids = []

    def remove_object_by_id(self, object_id):
        """记录指定对象已被删除。"""
        self.removed_ids.append(object_id)


class _FakeSimulator:
    """提供渲染资源清理所需的最小仿真器接口。"""

    def __init__(self):
        """初始化假的刚体管理器。"""
        self.manager = _FakeRigidObjectManager()

    def get_rigid_object_manager(self):
        """返回假的刚体对象管理器。"""
        return self.manager


class PipelineLifecycleTest(unittest.TestCase):
    """检查流程不会依赖优化模式断言或手工分散管理 writer。"""

    def test_pipeline_has_no_optimization_dependent_assertions(self):
        """pipeline 不得使用在 python -O 下会消失的 assert。"""
        source = (ROOT / "src/generation/workflow.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        self.assertEqual(
            [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)],
            [],
        )

    def test_pipeline_delegates_recording_to_trajectory_recorder(self):
        """单路线流程应由统一记录器拥有视频和 MCAP writer。"""
        source = (ROOT / "src/generation/render.py").read_text(encoding="utf-8")
        self.assertIn("TrajectoryRecorder", source)
        self.assertNotIn("imageio.get_writer", source)
        self.assertNotIn("NavigationMcapWriter(", source)

    def test_remove_render_obstacles_is_safe_for_missing_temporary_mesh(self):
        """渲染失败后清理对象和临时 mesh 即使文件已不存在也不能失败。"""
        simulator = _FakeSimulator()
        obstacle_object = type("Obstacle", (), {"object_id": 11})()
        scenario_object = type("Obstacle", (), {"object_id": 12})()
        with tempfile.TemporaryDirectory() as directory:
            temporary_mesh = Path(directory) / "obstacle.obj"
            temporary_mesh.write_text("mesh", encoding="ascii")
            _remove_render_obstacles(
                simulator,
                (obstacle_object, str(temporary_mesh)),
                [scenario_object],
            )
            self.assertFalse(temporary_mesh.exists())
            _remove_render_obstacles(
                simulator,
                (obstacle_object, str(temporary_mesh)),
                [scenario_object],
            )
        self.assertEqual(simulator.manager.removed_ids, [11, 12, 11, 12])

    def test_rgb_quality_failure_is_explicit_under_optimized_python(self):
        """RGB 质量不足在优化模式下仍须报告失败。"""
        with self.assertRaisesRegex(RuntimeError, "RGB"):
            _validate_rgb_quality([1.0, 2.0, 3.0])
        code = (
            "from src.generation.workflow import _validate_rgb_quality; "
            "_validate_rgb_quality([1.0, 2.0, 3.0])"
        )
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, "-O", "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("RuntimeError", result.stderr)

    def test_render_timing_summary_separates_sensor_and_recording_cost(self):
        """逐帧传感器耗时与录制循环总耗时应分别报告。"""
        timing = _render_timing_summary([0.1, 0.2], 0.5)
        self.assertAlmostEqual(timing["sensor_render_seconds"], 0.3)
        self.assertAlmostEqual(timing["recording_loop_seconds"], 0.5)
        self.assertAlmostEqual(timing["recording_overhead_seconds"], 0.2)


if __name__ == "__main__":
    unittest.main()
