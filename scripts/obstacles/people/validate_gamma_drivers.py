"""驗證重定向 driver 的矩陣、人體膠囊和同步多人碰撞距離。"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.obstacles.pedestrians.collision import minimum_capsule_clearance
from src.obstacles.pedestrians.driver import load_driver


def main():
    """輸出兩條路線的幀數、路徑間距和全膠囊同步最小淨距。"""
    root = Path(__file__).resolve().parents[3] / "outputs/dynamic-pedestrians/multi"
    first_path = root / "person-a.driver.pkl"
    second_path = root / "person-b.driver.pkl"
    first, second = load_driver(first_path), load_driver(second_path)
    first_caps, second_caps = first["proxy_capsules"], second["proxy_capsules"]
    frames = min(len(first_caps), len(second_caps))
    clearance = minimum_capsule_clearance(first_caps[:frames], second_caps[:frames])
    centers_a = np.asarray(first["transl"][:frames])
    centers_b = np.asarray(second["transl"][:frames])
    root_distance = np.linalg.norm(centers_a[:, [0, 2]] - centers_b[:, [0, 2]], axis=1)
    result = {
        "driver_a": str(first_path),
        "driver_b": str(second_path),
        "frames_checked": frames,
        "joint_mats_shapes": [list(np.shape(first["joint_mats"])), list(np.shape(second["joint_mats"]))],
        "proxy_capsules_shapes": [list(np.shape(first_caps)), list(np.shape(second_caps))],
        "root_planar_distance_min_m": float(root_distance.min()),
        "root_planar_distance_median_m": float(np.median(root_distance)),
        "all_capsule_pairs_min_clearance_m": clearance,
        "collision_free": clearance >= 0.0,
    }
    (root / "validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if not result["collision_free"]:
        raise SystemExit("兩名行人存在代理膠囊碰撞")


if __name__ == "__main__":
    main()
