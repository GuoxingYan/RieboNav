"""验证场景资源解析不会因模块移动而改变相对路径基准。"""

import json
import tempfile
import unittest
from pathlib import Path

from src.simulation.scene import prepare_scene


class SceneResourcesTest(unittest.TestCase):
    """隔离磁盘输入验证 stage 资产定位。"""

    def test_relative_collision_mesh_uses_scene_directory(self):
        """相对碰撞资源以场景目录而非当前工作目录解析。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "wanda.stage_config.json").write_text(
                json.dumps({"collision_asset": "mesh/collision.ply"}), encoding="utf-8")
            scene = prepare_scene(root, {"scene": {"directory": "unused"}})
            self.assertEqual(scene.collision_mesh, root / "mesh/collision.ply")
            self.assertEqual(scene.navmesh, root / "wanda.navmesh")


if __name__ == "__main__":
    unittest.main()
