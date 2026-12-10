"""验证单路线业务入口的请求快照与旧调用返回语义。"""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.generation.types import BatchOptions, RouteRequest
from src.generation.report import build_final_report
from src.generation.workflow import run_one, run_route
from src.navigation.planner import frames_within_navmesh
import numpy as np


class GenerationWorkflowTest(unittest.TestCase):
    """隔离仿真层验证业务接口适配。"""

    def test_interpolated_frames_must_remain_inside_navmesh(self):
        """即使两个帧端点可行，也要拒绝穿过不可行区域的帧间直线。"""
        class StripNavmesh:
            """提供中间有狭窄不可行带的可控区域。"""

            def is_navigable(self, point, radius):
                """检查点是否落入测试禁行带。"""
                return not 0.49 < point[0] < 0.51

            def get_island(self, point):
                """让测试只关注越界检查。"""
                return 0

        frames = [(np.array([0., 0., 0.]), 0., 0.),
                  (np.array([1., 0., 0.]), 0., 0.1)]
        self.assertFalse(frames_within_navmesh(StripNavmesh(), frames))

    def test_request_snapshots_legacy_options(self):
        """旧参数变动不会影响已经创建的路线请求。"""
        args = SimpleNamespace(config=Path("config.yaml"), scene_dir=None,
                               output=Path("route"), skip_bake=True, bake_only=False)
        request = RouteRequest.from_namespace(args)
        args.output = Path("another")
        self.assertEqual(request.output, Path("route"))
        with patch("src.generation.workflow._run_route_impl",
                   return_value={"route": "ok"}) as impl:
            result = run_route(request, {"navigation": {}}, simulator="borrowed")
        self.assertEqual(result.output_dir, Path("route"))
        self.assertEqual(result.report, {"route": "ok"})
        impl.assert_called_once_with(
            request, {"navigation": {}}, render_sim="borrowed",
            render_enabled=True, prepared_route=None,
            capture_prepared=False, write_preflight=True)

    def test_legacy_entry_keeps_none_return(self):
        """旧入口仍返回空值并传递共享仿真对象。"""
        args = SimpleNamespace(config=Path("config.yaml"), scene_dir=None,
                               output=Path("route"), skip_bake=True, bake_only=False)
        with patch("src.generation.workflow._run_route_impl", return_value={}) as impl:
            self.assertIsNone(run_one(args, {}, render_sim="borrowed"))
        self.assertIsInstance(impl.call_args.args[0], RouteRequest)
        self.assertEqual(impl.call_args.kwargs["render_sim"], "borrowed")

    def test_route_api_captures_and_reuses_prepared_route(self):
        """路线 API 可将预检产物传回调用方并交给正式渲染阶段复用。"""
        request = RouteRequest(Path("config.yaml"), None,
                               Path("route"), True, False)
        prepared = object()
        with patch("src.generation.workflow._run_route_impl",
                   return_value=({"route": "ok"}, prepared)) as impl:
            result = run_route(request, {}, render_enabled=False,
                               capture_prepared=True)
        self.assertEqual(result.report, {"route": "ok"})
        self.assertIs(result.prepared_route, prepared)
        impl.assert_called_once_with(
            request, {}, render_sim=None, render_enabled=False,
            prepared_route=None, capture_prepared=True,
            write_preflight=True)

        with patch("src.generation.workflow._run_route_impl",
                   return_value={"route": "rendered"}) as impl:
            rendered = run_route(request, {}, prepared_route=prepared)
        self.assertEqual(rendered.report, {"route": "rendered"})
        self.assertIsNone(rendered.prepared_route)
        self.assertIs(impl.call_args.kwargs["prepared_route"], prepared)

    def test_batch_options_ignore_command_only_fields(self):
        """批次请求只保存生成所需参数，不保留原命令对象。"""
        args = SimpleNamespace(config=Path("config.yaml"), scene_dir=None,
                               output=Path("batch"), count=2, single=False,
                               force=False, skip_bake=True, bake_only=False,
                               visualize_only=False)
        options = BatchOptions.from_namespace(args)
        args.count = 5
        self.assertEqual(options.count, 2)
        self.assertFalse(hasattr(options, "visualize_only"))

    def test_final_report_does_not_mutate_intermediate_fields(self):
        """环境字段的组合不回写规划阶段保存的原报告。"""
        source = {"route_island": 3}
        result = build_final_report(source, {"navigation": {"seed": 7}},
                                    Path("/nonexistent/preparation.json"), "test", False)
        self.assertEqual(source, {"route_island": 3})
        self.assertEqual(result["environment"]["habitat_gs_version"], "test")
        self.assertEqual(result["config"]["navigation"]["seed"], 7)


if __name__ == "__main__":
    unittest.main()
