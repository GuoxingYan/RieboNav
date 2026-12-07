"""兼容批次生成旧入口，实际流程由 generation 业务包负责。"""

from src.config.snapshot import effective_config_text
from src.generation.resume import is_route_complete, required_route_outputs
from src.generation.batch import run_batch

__all__ = ["run_batch", "effective_config_text", "is_route_complete", "required_route_outputs"]
