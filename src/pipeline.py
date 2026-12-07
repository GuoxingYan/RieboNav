"""兼容单路线生成旧入口，实际流程由 generation 业务包负责。"""

from src.generation.workflow import (
    _copy_route_config, _remove_render_obstacles, _validate_rgb_quality, run_one,
)

__all__ = ["run_one"]
