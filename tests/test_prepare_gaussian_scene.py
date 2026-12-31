"""检查不同精度的真实场景网格、顶点属性及无效文件的坐标转换。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from plyfile import PlyData, PlyElement

from scripts.scene.prepare_gaussian_scene import R, basis, gaussian, mesh


def raw_mesh(path, precision, color=True, face=(0, 2, 1)):
    """构造带有非整数高程和非顺序索引的三角面，检查读取步长。"""
    fields = [(axis, precision) for axis in "xyz"]
    if color:
        fields.extend((key, "u1") for key in ("red", "green", "blue"))
    vertices = np.zeros(3, dtype=fields)
    vertices["x"], vertices["y"], vertices["z"] = [1., 2., 3.], [4., 1., 7.], [2.5, -1., 6.]
    if color:
        vertices["red"] = [77, 88, 99]
    faces = np.empty(1, dtype=[("vertex_indices", "i4", (len(face),))])
    faces[0]["vertex_indices"] = face
    PlyData([PlyElement.describe(vertices, "vertex"), PlyElement.describe(faces, "face")],
            byte_order="<").write(str(path))


class SceneConversionTests(unittest.TestCase):
    """确保坐标转换与场景名称和二进制字段宽度无关。"""

    def test_coordinate_precision_and_vertex_color(self):
        """双精度和单精度输入都必须正确转轴，面索引与颜色保持不变。"""
        with TemporaryDirectory() as folder:
            source, target = Path(folder) / "in.ply", Path(folder) / "out.ply"
            for precision, color in [("f8", True), ("f4", True), ("f4", False)]:
                with self.subTest(precision=precision, color=color):
                    raw_mesh(source, precision, color)
                    mesh(source, target)
                    data = PlyData.read(str(target), known_list_len={"face": {"vertex_indices": 3}})
                    vertices = data["vertex"].data
                    self.assertEqual(vertices["x"].dtype.itemsize, 4)
                    np.testing.assert_allclose(vertices["x"], [1, 2, 3])
                    np.testing.assert_allclose(vertices["y"], [2.5, -1., 6.])
                    np.testing.assert_allclose(vertices["z"], [-4, -1, -7])
                    np.testing.assert_array_equal(data["face"]["vertex_indices"], [[0, 2, 1]])
                    if color:
                        np.testing.assert_array_equal(vertices["red"], [77, 88, 99])

    def test_invalid_faces_not_published(self):
        """异常索引与非三角面不能直接交给导航烘焙。"""
        with TemporaryDirectory() as folder:
            source, target = Path(folder) / "in.ply", Path(folder) / "out.ply"
            for indices in [(0, 2, 3), (0, 1, 2, 1)]:
                raw_mesh(source, "f4", face=indices)
                with self.assertRaises(ValueError):
                    mesh(source, target)
                self.assertFalse(target.exists())

    def test_gaussian_layout_is_checked(self):
        """将普通网格作为高斯文件时，应在按球谐列写入前报错。"""
        with TemporaryDirectory() as folder:
            source, target = Path(folder) / "in.ply", Path(folder) / "out.ply"
            raw_mesh(source, "f4")
            with self.assertRaisesRegex(ValueError, "高斯"):
                gaussian(source, target)
            self.assertFalse(target.exists())

    def test_gaussian_view_is_preserved_after_rotation(self):
        """同一观察方向转轴后，颜色、球谐响应和高斯姿态应与原场景一致。"""
        fields = list("xyz") + ["nx", "ny", "nz"]
        fields += [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(45)]
        fields += ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
        rng = np.random.default_rng(42)
        values = rng.normal(size=(2, len(fields))).astype("<f4")
        values[:, -4:] = [1., 0., 0., 0.]
        vertices = values.view([(name, "<f4") for name in fields]).reshape(-1)
        with TemporaryDirectory() as folder:
            source, target = Path(folder) / "in.ply", Path(folder) / "out.ply"
            PlyData([PlyElement.describe(vertices, "vertex")], byte_order="<").write(str(source))
            gaussian(source, target)
            out = PlyData.read(str(target))["vertex"].data.view("<f4").reshape(2, -1)
            np.testing.assert_allclose(out[:, :3], values[:, :3] @ R.T)
            np.testing.assert_allclose(out[:, 3:6], values[:, 3:6] @ R.T)
            np.testing.assert_array_equal(out[:, 6:9], values[:, 6:9])
            np.testing.assert_array_equal(out[:, 54:58], values[:, 54:58])
            np.testing.assert_allclose(out[:, -4:], np.tile([2**-.5, -2**-.5, 0, 0], (2, 1)))
            views = rng.normal(size=(32, 3))
            views /= np.linalg.norm(views, axis=1, keepdims=True)
            original = basis(views) @ values[:, 9:54].reshape(-1, 15).T
            rotated = basis(views @ R.T) @ out[:, 9:54].reshape(-1, 15).T
            np.testing.assert_allclose(rotated, original, atol=1e-6)
