"""构造行人交会场景的 driver、track 与诊断数据。"""

import json
import pickle
import numpy as np

from src.obstacles.pedestrians.driver import _read_avatar_driver
from src.obstacles.pedestrians.transform import remap_driver_to_crossing


def _driver_specs(output_dir, route_xyz, crossings, offsets, args, pathfinder,
                  root_lift_m):
    """为每个交会点复制并变换 SMPL-X 真值，返回渲染配置及碰撞轨迹。"""
    driver_template = _read_avatar_driver(args.driver)
    specs, tracks, reports = [], [], []
    avatar_names = ["avatar1", "avatar2", "avatar3", "avatar4", "avatar6",
                    "avatar8"]
    if len(crossings) > len(avatar_names):
        raise ValueError(f"可用的不同 SMPL-X Avatar 资产只有 {len(avatar_names)} 个")
    for index, (station, begin) in enumerate(zip(crossings, offsets)):
        half_widths = [float(value) for value in np.linspace(
            args.pedestrian_half_width_m, args.minimum_pedestrian_half_width_m, 6)]
        transformed = None
        selected_width = None
        selected_station = float(station)
        route_station = np.r_[0.0, np.cumsum(np.linalg.norm(
            np.diff(route_xyz[:, [0, 2]], axis=0), axis=1))]
        maximum_station = float(route_station[-1])
        nearby_stations = np.arange(max(2.0, station - 5.0),
                                    min(maximum_station - 2.0, station + 5.0) + 0.01,
                                    0.5)
        nearby_stations = sorted(nearby_stations, key=lambda value: abs(value - station))
        for candidate_station in nearby_stations:
            route_y = float(np.interp(candidate_station, route_station, route_xyz[:, 1]))
            for half_width in half_widths:
                for side_sign in (1.0, -1.0):
                    candidate = remap_driver_to_crossing(
                        driver_template, route_xyz, candidate_station, half_width,
                        begin, side_sign)
                    height_delta = route_y + root_lift_m - float(candidate["transl"][0, 1])
                    candidate["transl"][:, 1] += height_delta
                    candidate["joint_mats"][:, :, 1, 3] += height_delta
                    candidate["proxy_capsules"][..., 1] += height_delta
                    candidate["proxy_capsules"][..., 4] += height_delta
                    sample_indices = np.unique(np.linspace(
                        0, len(candidate["transl"]) - 1,
                        min(65, len(candidate["transl"])), dtype=int))
                    islands = [int(pathfinder.get_island(
                        candidate["navmesh_path"][sample].astype(np.float32)))
                        for sample in sample_indices]
                    if (all(pathfinder.is_navigable(
                            candidate["navmesh_path"][sample].astype(np.float32), 0.08)
                            and np.linalg.norm(np.asarray(pathfinder.snap_point(
                                candidate["navmesh_path"][sample].astype(np.float32)))
                                [[0, 2]] - candidate["navmesh_path"][sample][[0, 2]]) <= 0.1
                            for sample in sample_indices)
                            and len(set(islands)) == 1 and islands[0] >= 0):
                        transformed = candidate
                        selected_width = half_width
                        selected_station = float(candidate_station)
                        break
                if transformed is not None:
                    break
            if transformed is not None:
                break
        if transformed is None:
            raise RuntimeError(f"第 {index} 位行人的候选横穿轨迹不在同一 NavMesh 连通区")
        filename = f"pedestrian_{index:02d}.driver.pkl"
        path = output_dir / filename
        path.write_bytes(pickle.dumps(transformed, protocol=pickle.HIGHEST_PROTOCOL))
        path.with_suffix(".json").write_text(json.dumps({
            "frames": len(transformed["transl"]), "fps": float(transformed["fps"]),
            "time_begin_s": float(begin), "crossing_station_m": selected_station,
            "half_width_m": float(selected_width),
            "start_xz": transformed["transl"][0, [0, 2]].tolist(),
            "end_xz": transformed["transl"][-1, [0, 2]].tolist(),
            "model": "SMPL-X GaussianAvatar", "physics_dynamics_enabled": False,
        }, indent=2), encoding="utf-8")
        specs.append({"name": avatar_names[index], "driver": path})
        tracks.append({"time_begin_s": float(begin), "fps": float(transformed["fps"]),
                       "capsules": np.asarray(transformed["proxy_capsules"], dtype=np.float32),
                       "root_xz": np.asarray(transformed["transl"], dtype=np.float64)[:, [0, 2]]})
        reports.append({"driver": str(path), "time_begin_s": float(begin),
                        "crossing_station_m": selected_station,
                        "half_width_m": float(selected_width),
                        "start_xz": transformed["transl"][0, [0, 2]].tolist(),
                        "end_xz": transformed["transl"][-1, [0, 2]].tolist()})
    return specs, tracks, reports
