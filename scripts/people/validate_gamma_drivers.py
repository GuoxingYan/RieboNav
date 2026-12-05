"""驗證重定向 driver 的矩陣、人體膠囊和同步多人碰撞距離。"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.dynamic_pedestrian_collision import minimum_capsule_clearance


def load_driver(path):
    """讀取 driver，並檢查渲染矩陣與碰撞膠囊按相同幀對齊。"""
    with Path(path).open("rb") as stream:
        data = pickle.load(stream)
    mats = np.asarray(data["joint_mats"])
    capsules = np.asarray(data["proxy_capsules"])
    if mats.shape != (len(capsules), 55, 4, 4) or capsules.shape[1:] != (54, 7):
        raise ValueError(f"driver 形狀不符：{mats.shape}, {capsules.shape}")
    if not np.isfinite(mats).all() or not np.isfinite(capsules).all():
        raise ValueError("driver 含非有限值")
    if not np.allclose(mats[..., 3, :], [0, 0, 0, 1], atol=1e-6):
        raise ValueError("joint_mats 齊次矩陣格式異常")
    return data


def main():
    """輸出兩條路線的幀數、路徑間距和全膠囊同步最小淨距。"""
    root = Path(__file__).resolve().parents[2] / "outputs/dynamic-pedestrians/multi"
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
