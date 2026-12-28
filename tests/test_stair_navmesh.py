"""中文文件说明：验证楼梯布局 NavMesh 缓存和静态几何烘焙开关。"""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from src.simulation.navmesh import build_navmesh_settings
from src.stairs.assets import StairAsset
from src.stairs.scenario import (stair_navmesh_cache_key,
                                 _stair_translation_height)
from src.stairs.scenario import _append_triangles_to_collision_ply
from src.simulation.obstacles import add_render_stair
from plyfile import PlyData, PlyElement


class _NavMeshSettings:
    """模拟 Habitat NavMeshSettings 的可赋值字段。"""

    def set_defaults(self):
        """提供 Habitat 设置构造器所需的默认值入口。"""


class _HabitatApi:
    """提供隔离测试使用的 NavMeshSettings 工厂。"""

    NavMeshSettings = _NavMeshSettings


class StairNavmeshTest(unittest.TestCase):
    """检查楼梯布局烘焙缓存与基础烘焙设置互不混用。"""

    def setUp(self):
        """准备一份最小有效的 NavMesh 参数。"""
        self.nav_config = {
            "cell_size_m": 0.05, "cell_height_m": 0.05,
            "agent_width_m": 0.75, "agent_height_m": 0.45,
            "obstacle_clearance_m": 0.0, "max_climb_m": 0.2,
            "max_slope_deg": 35.0, "edge_max_error_m": 0.0,
        }

    def _asset(self, path):
        """构造缓存键测试所需的楼梯资产记录。"""
        return StairAsset(
            asset_id="stair_000", asset_path=path, kind="straight",
            up_axis="Y", width_m=3.0, tread_depth_m=0.3,
            step_rise_m=1.0 / 6.0,
            tread_centers=np.zeros((6, 3), dtype=np.float64),
            tread_normals=np.tile([0.0, 1.0, 0.0], (6, 1)),
            tread_node_names=tuple(f"flight_0_tread_{i:02d}" for i in range(6)),
            top_landing_center=np.asarray([0.0, 1.0, 0.0]),
            vertical_scale=2.4, source_bounds=np.zeros((2, 3)),
        )

    def test_cache_key_changes_with_geometry_pose_asset_and_nav_settings(self):
        """缓存键区分资产内容、摆放变换和全部导航烘焙参数。"""
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "stair_000.glb"
            path.write_bytes(b"geometry-a")
            asset = self._asset(path)
            transform = {"translation": [1.0, 0.0, 2.0], "yaw_rad": 0.0}
            baseline = stair_navmesh_cache_key("scene-a", asset, transform,
                                               self.nav_config)
            moved = stair_navmesh_cache_key(
                "scene-a", asset, {**transform, "yaw_rad": 0.5}, self.nav_config)
            changed_settings = stair_navmesh_cache_key(
                "scene-a", asset, transform,
                {**self.nav_config, "max_climb_m": 0.19})
            changed_asset_calibration = replace(asset, vertical_scale=2.5)
            changed_calibration = stair_navmesh_cache_key(
                "scene-a", changed_asset_calibration, transform,
                self.nav_config)
            path.write_bytes(b"geometry-b")
            changed_asset = stair_navmesh_cache_key("scene-a", asset, transform,
                                                    self.nav_config)

        self.assertEqual(len(baseline), 64)
        self.assertEqual(len({baseline, moved, changed_settings,
                              changed_calibration, changed_asset}), 5)

    def test_stair_bottom_is_aligned_with_ground_height(self):
        """楼梯资产底部有本地抬高时，平移应扣除该高度。"""
        self.assertAlmostEqual(_stair_translation_height(10.0, 0.184), 9.816)

    def test_static_stair_is_included_without_changing_base_navmesh_defaults(self):
        """只有楼梯布局烘焙将静态对象纳入 NavMesh。"""
        base = build_navmesh_settings(self.nav_config, _HabitatApi)
        stair = build_navmesh_settings(self.nav_config, _HabitatApi,
                                       include_static_objects=True)

        self.assertFalse(base.include_static_objects)
        self.assertTrue(stair.include_static_objects)

    def test_combined_collision_mesh_keeps_scene_and_adds_walkable_triangles(self):
        """合并碰撞网格保留场景面并追加作为静态几何的楼梯面。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "scene.ply"
            destination = root / "combined.ply"
            vertices = np.asarray([(0, 0, 0, 1, 2, 3), (1, 0, 0, 1, 2, 3),
                                   (0, 0, 1, 1, 2, 3)], dtype=[
                ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                ("red", "u1"), ("green", "u1"), ("blue", "u1")])
            faces = np.asarray([([0, 1, 2],)], dtype=[
                ("vertex_indices", "<i4", (3,))])
            PlyData([PlyElement.describe(vertices, "vertex"),
                     PlyElement.describe(faces, "face")],
                    text=False, byte_order="<").write(source)
            stair = np.asarray([[0, 0.2, 0], [1, 0.2, 0], [0, 0.2, 1]])
            _append_triangles_to_collision_ply(source, stair, destination)
            result = PlyData.read(destination)

        self.assertEqual(len(result["vertex"].data), 6)
        self.assertEqual(len(result["face"].data), 2)
        np.testing.assert_array_equal(
            result["face"].data[1]["vertex_indices"], [3, 4, 5])

    def test_combined_collision_mesh_rejects_reordered_vertex_properties(self):
        """二进制属性顺序与拼接格式不一致时应明确失败。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "scene.ply"
            destination = root / "combined.ply"
            vertices = np.asarray([(0, 1, 0, 0, 2, 3)], dtype=[
                ("x", "<f4"), ("red", "u1"), ("y", "<f4"), ("z", "<f4"),
                ("green", "u1"), ("blue", "u1")])
            faces = np.asarray([([0, 0, 0],)], dtype=[
                ("vertex_indices", "<i4", (3,))])
            PlyData([PlyElement.describe(vertices, "vertex"),
                     PlyElement.describe(faces, "face")],
                    text=False, byte_order="<").write(source)
            with self.assertRaisesRegex(ValueError, "格式不受支持"):
                _append_triangles_to_collision_ply(
                    source, np.asarray([[0, 0, 0]] * 3), destination)

    def test_render_stair_loads_glb_and_applies_calibrated_transform(self):
        """渲染应使用原始 GLB，并设置校准后的尺度、位置与偏航。"""
        class _ObjectAttributes:
            """记录楼梯渲染模板的坐标原点设置。"""

            def __init__(self):
                """提供模板字段，模拟 Habitat 默认开启质心重算。"""
                self.compute_COM_from_shape = True
                self.com = np.ones(3)

        class _RigidObject:
            """保存渲染对象设置的简化刚体。"""

            pass

        template = _ObjectAttributes()
        rigid_object = _RigidObject()
        manager = SimpleNamespace(
            register_template=lambda _template: 7)
        rigid_manager = SimpleNamespace(
            add_object_by_template_id=lambda _template_id: rigid_object)
        sim = SimpleNamespace(
            get_object_template_manager=lambda: manager,
            get_rigid_object_manager=lambda: rigid_manager)
        habitat_mock = SimpleNamespace(
            attributes=SimpleNamespace(ObjectAttributes=lambda: template),
            physics=SimpleNamespace(MotionType=SimpleNamespace(KINEMATIC=1)))
        with tempfile.TemporaryDirectory() as temporary:
            mesh_path = Path(temporary) / "stair.glb"
            mesh_path.write_bytes(b"glb")
            placement = SimpleNamespace(
                asset=SimpleNamespace(asset_path=mesh_path, vertical_scale=2.0),
                transform={"translation": [1.0, 2.0, 3.0], "yaw_rad": 0.5})
            magnum_mock = SimpleNamespace(
                Quaternion=lambda vector, scalar: (tuple(vector), scalar),
                Vector3=lambda x, y, z: (x, y, z))
            with mock.patch.dict("sys.modules", {
                    "habitat_sim": habitat_mock,
                    "magnum": magnum_mock}):
                result = add_render_stair(sim, placement)

        self.assertIs(result, rigid_object)
        self.assertEqual(template.render_asset_handle, str(mesh_path))
        self.assertFalse(template.compute_COM_from_shape)
        np.testing.assert_array_equal(template.com, np.zeros(3))
        np.testing.assert_array_equal(template.scale, [1.0, 0.5, 1.0])
        np.testing.assert_array_equal(rigid_object.translation, [1.0, 2.0, 3.0])
        self.assertEqual(rigid_object.rotation,
                         ((0.0, np.sin(0.25), 0.0), np.cos(0.25)))


if __name__ == "__main__":
    unittest.main()
