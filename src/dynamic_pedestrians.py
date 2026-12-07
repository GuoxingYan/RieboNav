"""兼容旧动态行人入口，实际能力位于行人障碍物包。"""

from src.obstacles.pedestrians.collision import minimum_capsule_clearance
from src.obstacles.pedestrians.driver import load_driver

__all__ = ["minimum_capsule_clearance", "load_driver"]
