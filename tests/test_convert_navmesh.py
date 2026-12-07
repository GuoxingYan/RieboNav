# 中文说明：验证 NavMesh 网格 OBJ 导出保留连通岛分组、顶点共享及 Habitat 坐标。
"""NavMesh 到 OBJ 网格转换的轻量回归测试。"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.scene.convert_navmesh import write_obj


class ObjExportTests(unittest.TestCase):
    """检查 OBJ 导出不改坐标并在岛内复用相邻三角形顶点。"""

    def test_writes_shared_vertices_and_island_objects(self):
        """共享边只写一次顶点，且两个连通岛分别生成 OBJ 对象。"""
        first = np.array([
            [[0, 0, 0], [1, 0, 0], [0, 0, 1]],
            [[1, 0, 0], [1, 0, 1], [0, 0, 1]],
        ])
        second = np.array([[[4, 2, 5], [5, 2, 5], [4, 2, 6]]])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "navmesh.obj"
            write_obj(output, [(0, first), (1, second)])
            lines = output.read_text(encoding="utf-8").splitlines()
        self.assertEqual(sum(line.startswith("v ") for line in lines), 7)
        self.assertEqual(sum(line.startswith("f ") for line in lines), 3)
        self.assertIn("o navmesh_island_0", lines)
        self.assertIn("o navmesh_island_1", lines)
        self.assertIn("v 4 2 5", lines)


if __name__ == "__main__":
    unittest.main()
