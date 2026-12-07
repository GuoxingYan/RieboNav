"""兼容动态避障批次的旧脚本路径与测试导入。"""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.obstacles.run_pedestrian_crossing_batch import main


def __getattr__(name):
    """按需兼容旧测试与外部调用的行人案例辅助接口。"""
    if name in {"run_case", "_next_retry_args"}:
        from src.generation.cases import pedestrian_crossing
        return getattr(pedestrian_crossing, name)
    if name == "_resample_frames":
        from src.navigation.trajectory import _resample_frames
        return _resample_frames
    if name == "_validate_render_frames":
        from src.obstacles.pedestrians.collision import _validate_render_frames
        return _validate_render_frames
    raise AttributeError(name)


if __name__ == "__main__":
    main()
