"""兼容动态批次几何旧路径，新实现按行人和导航能力划分。"""

from src.navigation.route_geometry import _route_metrics, _sample_route, project_route_stations
from src.navigation.avoidance_candidates import (route_has_lateral_corridor, combine_lateral_detours, resample_polyline, apply_lateral_detours)
from src.obstacles.pedestrians.crossing import sample_crossing_stations
from src.obstacles.pedestrians.transform import align_driver_segment, transform_driver, remap_driver_to_crossing
