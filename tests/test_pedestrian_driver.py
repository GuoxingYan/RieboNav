"""验证行人 driver 的兼容数据格式与基础约束。"""

import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.obstacles.pedestrians.driver import load_driver


class PedestrianDriverTest(unittest.TestCase):
    """使用本地构造的可信 pickle 验证 driver 的读取契约。"""

    def test_driver_preserves_mapping_and_rejects_bad_shapes(self):
        """读取后保留原始字段，并拒绝帧数或数组形状不匹配。"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "driver.pkl"
            matrices = np.broadcast_to(np.eye(4), (2, 55, 4, 4)).copy()
            data = {"transl": np.zeros((2, 3)), "fps": 40.0,
                    "joint_mats": matrices, "proxy_capsules": np.zeros((2, 54, 7)),
                    "label": "行人"}
            with path.open("wb") as stream:
                pickle.dump(data, stream)
            self.assertEqual(load_driver(path)["label"], "行人")

            data["proxy_capsules"] = np.zeros((1, 54, 7))
            with path.open("wb") as stream:
                pickle.dump(data, stream)
            with self.assertRaises(ValueError):
                load_driver(path)

    def test_driver_rejects_missing_or_invalid_frame_fields(self):
        """缺失轨迹、非有限帧率和负胶囊半径都在加载边界拒绝。"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "driver.pkl"
            base = {
                "transl": np.zeros((2, 3)),
                "joint_mats": np.broadcast_to(np.eye(4), (2, 55, 4, 4)).copy(),
                "proxy_capsules": np.zeros((2, 54, 7)),
                "fps": 40.0,
            }
            for change in ({"transl": None}, {"fps": float("nan")},
                           {"proxy_capsules": np.full((2, 54, 7), -1.0)}):
                data = {**base, **change}
                if data["transl"] is None:
                    del data["transl"]
                path.write_bytes(pickle.dumps(data))
                with self.subTest(change=list(change)):
                    with self.assertRaises(ValueError):
                        load_driver(path)


if __name__ == "__main__":
    unittest.main()
