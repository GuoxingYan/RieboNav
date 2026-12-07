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
