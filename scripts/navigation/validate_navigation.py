#!/usr/bin/env python3
"""解析导航验证参数并交给生成业务执行。"""

import argparse
from pathlib import Path
import sys

# 允许直接从仓库外以脚本路径调用。
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import load_config
from src.config.loader import ROOT
from src.generation.commands import execute_navigation


def main(argv=None):
    """解析参数并分发导航生成、烘焙或可视化命令。"""
    parser = argparse.ArgumentParser(description="解析命令行参数并分发到 NavMesh、可视化或批次业务能力。")
    parser.add_argument('--config', type=Path, default=ROOT / 'configs' / 'default.yaml')
    parser.add_argument('--scene-dir', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs' / 'default')
    parser.add_argument('--skip-bake', action='store_true')
    parser.add_argument('--bake-only', action='store_true')
    parser.add_argument('--force', action='store_true', help='重建已完成的路线目录')
    parser.add_argument('--count', type=int, help='覆盖 YAML 中的轨迹条数')
    parser.add_argument('--single', action='store_true', help='只运行一条路线（用于完整场景预验证）')
    parser.add_argument('--visualize-only', action='store_true',
                        help='只刷新已有路线的俯视图，不重新生成视频或烘焙 NavMesh')
    parser.add_argument('--route', help='配合 --visualize-only 时只刷新指定 route_*/ 目录')
    args = parser.parse_args(argv)
    execute_navigation(args, load_config(args.config))


if __name__ == '__main__':
    main()
