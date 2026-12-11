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
    stage_path: Path


def prepare_scene(scene_dir, config):
    """从显式目录或配置解析 stage 中的碰撞资产相对路径。"""
    directory = scene_dir or resolve_path(config["scene"]["directory"])
    source_stage = directory / "wanda.stage_config.json"
    stage = json.loads(source_stage.read_text(encoding="utf-8"))
    for key in ("collision_asset", "render_asset"):
        if key not in stage:
            continue
        reference = Path(stage[key])
        resolved = reference if reference.is_absolute() else directory / reference
        if not resolved.is_file() and (directory / reference.name).is_file():
            resolved = directory / reference.name
        stage[key] = str(resolved.resolve())
    runtime_stage = directory / ".stair_navmesh_cache" / "wanda.stage_config.json"
    runtime_stage.parent.mkdir(parents=True, exist_ok=True)
    runtime_stage.write_text(json.dumps(stage, indent=2), encoding="utf-8")
    collision_mesh = Path(stage["collision_asset"])
    return SceneResources(directory, stage, collision_mesh,
                          directory / "wanda.navmesh", runtime_stage)
