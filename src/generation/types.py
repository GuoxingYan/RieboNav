"""定义单路线生成业务的输入和结果契约。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RouteRequest:
    """单条路线的调用参数快照，避免流程依赖可变命令对象。"""

    config: Path
    scene_dir: Path | None
    output: Path
    skip_bake: bool
    bake_only: bool

    @classmethod
    def from_namespace(cls, args):
        """复制旧命令中的路线字段，保留原始 Path 值。"""
        return cls(config=args.config, scene_dir=args.scene_dir,
                   output=args.output, skip_bake=args.skip_bake,
                   bake_only=args.bake_only)


@dataclass(frozen=True)
class GenerationResult:
    """携带已写出路线的输出路径与原有诊断报告。"""

    output_dir: Path
    report: dict[str, Any]
    prepared_route: Any | None = None


@dataclass(frozen=True)
class PreparedRoute:
    """保存已完成规划和验收、等待渲染写出的路线运行状态。"""

    args: RouteRequest
    config: dict[str, Any]
    scene_dir: Path
    navmesh_path: Path
    pathfinder: Any
    island: int
    output_dir: Path
    points: Any
    frames: list
    obstacle: Any
    scenario_obstacles_data: list
    trajectory_height: float
    trajectory_tags: list
    path: Any
    motion_diagnostics: Any
    report: dict[str, Any]
    started_at: float
    stair_placement: Any | None = None


@dataclass(frozen=True)
class BatchOptions:
    """批次选项快照，不让生成能力持有 argparse 对象。"""

    config: Path
    scene_dir: Path | None
    output: Path
    count: int | None
    single: bool
    force: bool
    skip_bake: bool
    bake_only: bool

    @classmethod
    def from_namespace(cls, args):
        """复制旧批次参数并丢弃无关的 CLI 选项。"""
        return cls(**{name: getattr(args, name) for name in cls.__dataclass_fields__})
