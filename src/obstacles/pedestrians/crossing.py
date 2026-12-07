"""在路线里程上抽样行人交会点。"""

import numpy as np
from src.navigation.route_geometry import _route_metrics


def sample_crossing_stations(route, count, seed, endpoint_margin_m=2.0,
                             minimum_separation_m=4.0):
    """以固定种子从有效路线区间采样互相分离的行人交会里程。"""
    _, _, cumulative, _ = _route_metrics(route)
    count = int(count)
    low, high = float(endpoint_margin_m), float(cumulative[-1] - endpoint_margin_m)
    if count < 1 or minimum_separation_m < 0 or high <= low:
        raise ValueError("行人数、端点余量或路线长度不满足采样要求")
    rng = np.random.default_rng(int(seed))
    for _ in range(500):
        values = np.sort(rng.uniform(low, high, count))
        if count == 1 or np.diff(values).min() >= minimum_separation_m:
            return values
    raise RuntimeError("无法在路线有效区间内采样出满足间距的行人交会点")
