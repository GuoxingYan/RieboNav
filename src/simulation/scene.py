"""解析导航场景的 stage、碰撞资源和 NavMesh 路径。"""

from dataclasses import dataclass
import json
from pathlib import Path

from src.config import resolve_path


@dataclass(frozen=True)
class SceneResources:
    """单路线只读的场景资源位置与原始 stage 配置。"""

    directory: Path
    stage: dict
    collision_mesh: Path
    navmesh: Path


def prepare_scene(scene_dir, config):
    """从显式目录或配置解析 stage 中的碰撞资产相对路径。"""
    directory = scene_dir or resolve_path(config["scene"]["directory"])
    stage = json.loads((directory / "wanda.stage_config.json").read_text(encoding="utf-8"))
    collision_mesh = Path(stage["collision_asset"])
    if not collision_mesh.is_absolute():
        collision_mesh = directory / collision_mesh
    return SceneResources(directory, stage, collision_mesh, directory / "wanda.navmesh")
