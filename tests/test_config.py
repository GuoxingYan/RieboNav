"""验证配置加载、路径约定和外部输入的显式校验。"""

import copy
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]


class ConfigTest(unittest.TestCase):
    """配置层应独立于仿真器，并保留有效 YAML 的原始内容。"""

    def setUp(self):
        """读取项目默认配置，作为单项边界测试的有效输入。"""
        with (ROOT / "configs/default.yaml").open(encoding="utf-8") as stream:
            self.config = yaml.safe_load(stream)

    def _write_config(self, directory, config):
        """将测试配置写入独立临时目录。"""
        path = Path(directory) / "config.yaml"
        path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        return path

    def test_config_import_does_not_load_habitat(self):
        """加载配置模块不应要求导入 Habitat 或 Magnum。"""
        code = (
            "import sys; from src.config.loader import load_config; "
            "assert 'habitat_sim' not in sys.modules; "
            "assert 'magnum' not in sys.modules"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_examples_and_default_preserve_loaded_mapping(self):
        """完整配置及示例加载后不补写默认项，避免改变续跑指纹。"""
        from src.config.loader import load_config

        paths = [ROOT / "configs/default.yaml", *sorted((ROOT / "configs/examples").glob("*.yaml"))]
        for path in paths:
            with self.subTest(path=path):
                with path.open(encoding="utf-8") as stream:
                    expected = yaml.safe_load(stream)
                self.assertEqual(load_config(path), expected)

    def test_resolve_path_uses_project_root(self):
        """相对路径始终以项目根为准，绝对路径保持不变。"""
        from src.config.loader import resolve_path

        self.assertEqual(resolve_path("data/scene"), ROOT / "data/scene")
        self.assertEqual(resolve_path("/tmp/scene"), Path("/tmp/scene"))

    def test_invalid_config_names_field(self):
        """错误配置应报字段名，而不是依赖断言或泄露类型异常。"""
        from src.config.loader import load_config

        cases = [
            ("motion.linear_speed_mps", lambda c: c["motion"].update(linear_speed_mps=0)),
            ("motion.max_angular_acceleration_radps2", lambda c: c["motion"].update(
                max_angular_acceleration_radps2=float("inf"))),
            ("motion.max_angular_acceleration_radps2", lambda c: c["motion"].update(
                max_angular_acceleration_radps2=0)),
            ("camera.width", lambda c: c["camera"].update(width="large")),
            ("navigation.start", lambda c: c["navigation"].update(start=[0, 0, 0], goal=None)),
            ("navigation.sample_attempts", lambda c: c["navigation"].pop("sample_attempts")),
            ("navigation_scenarios.weights", lambda c: c["navigation_scenarios"].update(
                enabled=True, weights={"edge_follow": -1.0})),
            ("navigation_scenarios.stair_descent_pitch_deg", lambda c: c["navigation_scenarios"].update(
                enabled=True, stair_descent_pitch_deg=-100.)),
            ("navigation_scenarios.stair_render_mode", lambda c: c["navigation_scenarios"].update(
                enabled=True, stair_render_mode="typo")),
            ("navigation_scenarios.stair_rgb_supersampling", lambda c: c["navigation_scenarios"].update(
                enabled=True, stair_rgb_supersampling=3)),
            ("navigation_scenarios.stair_rgb_supersampling", lambda c: c["navigation_scenarios"].update(
                enabled=True, stair_rgb_supersampling=True)),
            ("generation.in_place_rotation_angles_deg", lambda c: c["generation"].update(
                in_place_rotation_angles_deg=[10.0])),
            ("motion.model", lambda c: (
                c["motion"].update(model="ackermann"),
                c["generation"].update(in_place_rotation_angles_deg=[120.0]))),
        ]
        for field, mutate in cases:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                config = copy.deepcopy(self.config)
                mutate(config)
                with self.assertRaisesRegex(ValueError, field.replace(".", r"\.")):
                    load_config(self._write_config(directory, config))

    def test_invalid_config_rejected_under_python_optimization(self):
        """优化模式仍须验证非法配置。"""
        with tempfile.TemporaryDirectory() as directory:
            config = copy.deepcopy(self.config)
            config["motion"]["fps"] = 0
            path = self._write_config(directory, config)
            code = (
                "from pathlib import Path; from src.config.loader import load_config; "
                f"load_config(Path({str(path)!r}))"
            )
            result = subprocess.run(
                [sys.executable, "-O", "-c", code], cwd=ROOT,
                env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("motion.fps", result.stderr)
        self.assertIn("ValueError", result.stderr)

    def test_configuration_api_is_owned_by_config_package(self):
        """配置读取和资源路径解析由 config 能力提供。"""
        from src.config.loader import load_config, resolve_path

        self.assertTrue(callable(load_config))
        self.assertTrue(callable(resolve_path))


if __name__ == "__main__":
    unittest.main()
