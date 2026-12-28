"""中文文件说明：验证楼梯 GLB 的坐标转换、踏面提取和批量资产筛选。"""

import csv
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.stairs.assets import (asset_to_habitat, load_stair_assets,
                               stair_route_centers)


ASSET_DIR = Path(
    "/data/projects/agent/simready/sand3d/.scratch/stair_batch/glb")
PARAMETERS_CSV = ASSET_DIR.parent / "parameters.csv"
GENERIC_ASSET_DIR = Path(__file__).resolve().parents[1] / "data/stairs_glb"


class StairCoordinateTest(unittest.TestCase):
    """验证不同输入上轴变换到 Habitat Y-up 的几何约定。"""

    def test_asset_to_habitat_rotates_z_up_and_restores_height(self):
        """Z-up 点先按原竖直比例恢复，再绕 X 轴转为 Y-up。"""
        result = asset_to_habitat(np.asarray([[1.0, 2.0, 3.0]]), "Z", 2.0)
        np.testing.assert_allclose(result, [[1.0, 1.5, -2.0]])


@unittest.skipUnless(ASSET_DIR.is_dir() and PARAMETERS_CSV.is_file(),
                     "楼梯批次资产目录不可用")
class StairAssetsTest(unittest.TestCase):
    """使用楼梯生成器实际产物验证几何解析和尺寸恢复。"""

    def test_stair_000_restores_generator_riser_and_tread_center(self):
        """楼梯踏面中心映射至 Habitat Y-up 后应恢复生成参数阶高。"""
        stair = next(item for item in load_stair_assets(ASSET_DIR)
                     if item.asset_id == "stair_000")

        self.assertEqual(len(stair.tread_centers), 6)
        self.assertAlmostEqual(stair.step_rise_m, 1.0 / 6.0, delta=0.01)
        self.assertAlmostEqual(stair.width_m, 3.0525, delta=0.02)
        self.assertAlmostEqual(stair.tread_depth_m, 0.315, delta=0.015)
        self.assertLess(float(np.max(np.abs(stair.tread_centers[:, 0]))), 0.01)
        self.assertTrue(np.all(np.diff(stair.tread_centers[:, 1]) > 0))

    def test_loader_orders_straight_l_turn_u_turn_and_winder_steps(self):
        """四种布局都按实际踏面高度递增，扇形结构包含转角踏面。"""
        expected = {"stair_000": 6, "stair_025": 12,
                    "stair_050": 18, "stair_075": 22}
        stairs = {item.asset_id: item for item in load_stair_assets(ASSET_DIR)}
        for asset_id, count in expected.items():
            with self.subTest(asset_id=asset_id):
                stair = stairs[asset_id]
                self.assertEqual(len(stair.tread_centers), count)
                self.assertTrue(np.all(np.diff(stair.tread_centers[:, 1]) > 0))
                self.assertTrue(np.allclose(stair.tread_normals[:, 1], 1.0,
                                            atol=1e-4))
        self.assertEqual(stairs["stair_075"].kind, "winder")
        self.assertIsNone(stairs["stair_000"].turn_landing_center)
        for asset_id in ("stair_025", "stair_050"):
            stair = stairs[asset_id]
            route_centers = stair_route_centers(stair)
            self.assertEqual(len(route_centers), len(stair.tread_centers) + 1)
            self.assertTrue(np.any(np.all(np.isclose(
                route_centers, stair.turn_landing_center), axis=1)))

    def test_loader_accepts_all_generated_batch_assets(self):
        """生成批次的 100 个资产均可读取，且稳定按文件名排序。"""
        stairs = load_stair_assets(ASSET_DIR)
        self.assertEqual(len(stairs), 100)
        self.assertEqual(stairs[0].asset_id, "stair_000")
        self.assertEqual(stairs[-1].asset_id, "stair_099")
        for stair in stairs:
            with self.subTest(asset_id=stair.asset_id):
                self.assertTrue(np.allclose(stair.tread_normals[:, 1], 1.0,
                                            atol=1e-4))
                self.assertGreaterEqual(stair.step_rise_m, 0.12)
                self.assertLessEqual(stair.step_rise_m, 0.23)

    def test_loader_skips_corrupt_or_parameter_mismatched_asset(self):
        """损坏网格和阶高比例不合理的 CSV 记录不会进入候选资产。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shutil.copyfile(ASSET_DIR / "stair_000.glb", root / "stair_000.glb")
            shutil.copyfile(ASSET_DIR / "stair_001.glb", root / "stair_001.glb")
            (root / "stair_002.glb").write_bytes(b"not a GLB")
            shutil.copyfile(PARAMETERS_CSV, root / "parameters.csv")
            with PARAMETERS_CSV.open(encoding="utf-8-sig", newline="") as source:
                rows = list(csv.DictReader(source))
            selected = [row for row in rows if row["id"] in {
                "stair_000", "stair_001", "stair_002"}]
            selected[0]["height_scale"] = "1000"
            with (root / "parameters.csv").open("w", encoding="utf-8",
                                                 newline="") as output:
                writer = csv.DictWriter(output, fieldnames=selected[0].keys())
                writer.writeheader()
                writer.writerows(selected)

            stairs = load_stair_assets(root)

        self.assertEqual([item.asset_id for item in stairs], ["stair_001"])


@unittest.skipUnless(GENERIC_ASSET_DIR.is_dir(), "通用楼梯 GLB 目录不可用")
class GenericStairAssetsTest(unittest.TestCase):
    """验证无参数清单的六种通用楼梯模型几何恢复。"""

    def test_all_six_models_have_centered_treads_and_correct_turns(self):
        """六个模型均提取规则踏面，L/U 转角方向按实际梯段区分。"""
        stairs = {item.asset_id: item for item in
                  load_stair_assets(GENERIC_ASSET_DIR)}
        self.assertEqual(len(stairs), 6)
        self.assertEqual(stairs["stair-l-turn-housed-walnut"].kind, "l_turn")
        self.assertEqual(stairs["stair-u-turn-switchback"].kind, "u_turn")
        for stair in stairs.values():
            with self.subTest(asset_id=stair.asset_id):
                self.assertGreaterEqual(len(stair.tread_centers), 10)
                self.assertGreaterEqual(stair.step_rise_m, 0.12)
                self.assertLessEqual(stair.step_rise_m, 0.23)
                self.assertGreater(stair.tread_depth_m, 0.2)
                self.assertLess(stair.tread_depth_m, 0.5)
                self.assertTrue(np.all(np.diff(stair.tread_centers[:, 1]) > 0))
        u_turn = stairs["stair-u-turn-switchback"]
        differences = np.diff(u_turn.tread_centers[:, [0, 2]], axis=0)
        split = next(index for index, delta in enumerate(differences)
                     if np.linalg.norm(delta) > 0.5)
        first = differences[:split]
        second = differences[split + 1:]
        first /= np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-9)
        second /= np.maximum(np.linalg.norm(second, axis=1, keepdims=True), 1e-9)
        self.assertLess(float(np.dot(first.mean(axis=0), second.mean(axis=0))), -0.7)


if __name__ == "__main__":
    unittest.main()
