"""验证楼梯的可见表面、遮蔽、独立外观缓存与 RGB/深度像素对齐。"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from src.simulation.sensors import build_navigation_sensors, resolve_navigation_rgb
from src.stairs.appearance import (_inset_soffit, _rounded_box, _supports_finish,
                                   prepare_stair_visual)
from src.stairs.assets import _accessor, _read_glb


WALNUT = (Path(__file__).resolve().parents[1] / "data/stairs_glb"
          / "stair-l-turn-housed-walnut.glb")


class StairAppearanceTest(unittest.TestCase):
    """覆盖原始模型保护、重面退让和光照缓存复用。"""

    def test_soffit_recess_keeps_the_corners_closed(self):
        """底壳转角处的两个法线拆点必须退到同一位置，不能沿两面分别退开留下亮缝。"""
        pos = np.array([[0., .17, .26], [0., .17, .26], [1., 0., .26]])
        n = np.array([[0., 0., -1.], [0., 1., 0.], [0., 0., -1.]])
        shifted = _inset_soffit(pos, n)
        np.testing.assert_allclose(shifted[0], shifted[1])
        self.assertGreater(shifted[0, 2], .262)
        self.assertLess(shifted[0, 1], .17)
        np.testing.assert_allclose(pos[0], [0., .17, .26])

    def test_tread_edges_keep_extents_and_normals(self):
        """踏面顶高和水平边界不动，新增圆角三角形朝外且法向单位化。"""
        bounds = np.array([[-.5, .14, 0.], [.5, .18, .3]])
        v, n, f = _rounded_box(bounds, .002, .02)
        np.testing.assert_allclose([v.min(0), v.max(0)], bounds, atol=1e-8)
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.)
        a, b, c = v[f].transpose(1, 0, 2)
        faces = np.cross(b - a, c - a)
        self.assertTrue(np.all(np.sum(faces * n[f[:, 0]], axis=1) > 0))
        self.assertTrue(np.any((n[:, 1] > .4) & (n[:, 1] < .9)))

    def test_baked_shade_is_local_and_deterministic(self):
        """朝上的同一块板在遮挡物下应更暗，重复采样不随随机种子抖动。"""
        from src.stairs.occlusion import bake_stair_occlusion
        q = np.array([[-.8, .15, -.8], [.8, .15, -.8], [.8, .15, .8], [-.8, .15, .8]])
        tri = q[[[0, 1, 2], [2, 3, 0]]]
        points = np.array([[0., 0., 0.], [2., 0., 0.]])
        normals = np.array([[0., 1., 0.], [0., 1., 0.]])
        values = [bake_stair_occlusion(tri, points, normals) for _ in range(2)]
        np.testing.assert_array_equal(*values)
        self.assertLess(values[0][0], values[0][1] - .25)
        self.assertTrue(np.all((values[0] > 0) & (values[0] <= 1)))

    def test_authored_materials_are_not_replaced(self):
        """带贴图、顶点颜色、动画或自定义材质的原生 GLB 不走素模处理流程。"""
        doc = {"materials": [{"name": "stairs-tread-walnut", "pbrMetallicRoughness": {}}],
               "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1},
                                           "material": 0}]}]}
        self.assertTrue(_supports_finish(doc))
        for field in ("textures", "images", "animations", "skins", "extensionsUsed"):
            self.assertFalse(_supports_finish({**doc, field: [{}]}))
        doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"] = 3
        self.assertFalse(_supports_finish(doc))
        self.assertFalse(_supports_finish({"materials": [{"name": "custom"}]}))

    @unittest.skipUnless(WALNUT.is_file(), "胡桃木楼梯资产未安装")
    def test_cached_visual_leaves_source_and_original_mode_intact(self):
        """真实资产只生成独立、可重读的带材质渲染副本，第二次可跳过计算。"""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            original = WALNUT.read_bytes()
            source = path / "stairs.glb"
            source.write_bytes(original)
            placement = SimpleNamespace(asset=SimpleNamespace(asset_path=source),
                                        navmesh_path=path / "layout.navmesh")
            self.assertIsNone(prepare_stair_visual(placement, {"stair_render_mode": "original"}))
            target = prepare_stair_visual(placement, {})
            self.assertNotEqual(target, source)
            self.assertEqual(source.read_bytes(), original)
            self.assertFalse(placement.navmesh_path.exists())
            doc, binary = _read_glb(target)
            self.assertEqual(len(doc["images"]), 1)
            self.assertIn("baseColorTexture", doc["materials"][1]["pbrMetallicRoughness"])
            for node in doc["meshes"]:
                attrib = node["primitives"][0]["attributes"]
                self.assertIn("COLOR_0", attrib)
                self.assertIn("TEXCOORD_0", attrib)
            first = doc["meshes"][0]["primitives"][0]
            soffit = _accessor(doc, binary, first["attributes"]["POSITION"])
            self.assertGreater(soffit[:, 2].min(), .002)
            with mock.patch("src.stairs.appearance._build_visual",
                            side_effect=AssertionError("不应重新烘焙")):
                self.assertEqual(prepare_stair_visual(placement, {}), target)
            # 模拟拷贝被打断，带完整头的半成品不能当作有效渲染文件复用。
            cached = target.read_bytes()
            target.write_bytes(cached[:96])
            with mock.patch("src.stairs.appearance._build_visual",
                            side_effect=lambda stream, *_: stream.write(cached)) as rebuild:
                self.assertEqual(prepare_stair_visual(placement, {}), target)
                rebuild.assert_called_once()
                self.assertEqual(target.read_bytes(), cached)


class StairImageTest(unittest.TestCase):
    """验证超采样不改变输出相机和深度分辨率。"""

    def test_supersampling_only_affects_internal_rgb(self):
        """高分辨率颜色在编码前还原，深度、视场和外参保持原值。"""
        camera = {"width": 64, "height": 36, "hfov_deg": 69., "near_m": .05, "far_m": 100.}
        api = SimpleNamespace(CameraSensorSpec=SimpleNamespace,
                              SensorType=SimpleNamespace(COLOR=0, DEPTH=1))
        sensors = build_navigation_sensors(
            {"camera": camera, "motion": {"camera_height_m": 1.5}}, api,
            SimpleNamespace(Vector3=tuple_vector), include_depth=True,
            anchor_height=.45, rgb_scale=2)
        self.assertEqual([s.resolution for s in sensors], [[72, 128], [36, 64]])
        self.assertEqual(sensors[0].position, sensors[1].position)
        self.assertEqual(sensors[0].hfov, sensors[1].hfov)
        image = np.full((72, 128, 3), 111, dtype=np.uint8)
        result = resolve_navigation_rgb(image, camera, 2)
        self.assertEqual(result.shape, (36, 64, 3))
        self.assertTrue(np.all(result == 111))
        self.assertIs(resolve_navigation_rgb(result, camera, 1), result)
        with self.assertRaises(ValueError):
            resolve_navigation_rgb(image[:50], camera, 2)


def tuple_vector(x, y, z):
    """在无 Habitat 的单测中记录传感器平移。"""
    return x, y, z
