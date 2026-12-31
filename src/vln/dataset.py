"""核对实际 MP4、相机与本体时间轴，导出独立的训练窗口和离线复核材料。"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from src.recording.manifest import config_digest, write_json_atomic
from src.vln.labels import frame_motion, instruction_variants, windows
from src.vln.routes import check_task


def _digest(path):
    """按文件内容标识媒体与轨迹，避免依赖开发机路径。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _video_time(path):
    """读取解码后的显示时间，遇到坏帧或缺少时间戳时报错。"""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
         "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(path)],
        capture_output=True, text=True, check=True)
    if result.stderr.strip():
        raise ValueError(f"{path.name} 视频解码失败")
    return np.array([float(r["best_effort_timestamp_time"])
                     for r in json.loads(result.stdout)["frames"]])


def verify_timeline(motion, poses, pts, height):
    """保证帧号、PTS、相机外参与本体全程相符，四元数整体取负不影响校验。"""
    time_s = motion["time_s"]
    if (len(pts) != len(time_s) or len(poses) != len(time_s)
            or [r["frame_index"] for r in poses] != list(range(len(poses)))):
        raise ValueError("录像、本体与相机缺帧或帧号不连续")
    stamps = np.array([r["timestamp_s"] for r in poses])
    error = np.max(np.abs(np.stack((stamps, pts)) - time_s))
    if not np.isfinite(error) or error > 0.001:
        raise ValueError("视频时间或相机时间偏差超过 1 毫秒")
    camera = np.array([r["position"] for r in poses])
    if not np.allclose(camera, motion["body_xyz"] + [0, height, 0], atol=0.001, rtol=0):
        raise ValueError("相机位置与本体不符")
    half = motion["yaw_rad"] / 2
    xyzw = np.array([r["xyzw"] for r in poses])
    reference = np.zeros_like(xyzw, dtype=float)
    reference[:, 1], reference[:, 3] = np.sin(half), np.cos(half)
    difference = np.minimum(np.linalg.norm(xyzw - reference, axis=1),
                            np.linalg.norm(xyzw + reference, axis=1))
    if not np.all(difference < 0.00087):
        raise ValueError("相机朝向与本体不符")
    return float(error)


def _validate_alternatives(demos, radius, fps):
    """复核每组的共同起步段，交换指令后所有其他轨迹都必须失败。"""
    groups = defaultdict(list)
    for demo in demos:
        groups[(demo.task["site_id"], demo.task["approach"])].append(demo)
    mismatches, prefix_error = 0, 0.0
    for group in groups.values():
        for demo in group:
            task = demo.task
            prefix = np.array([f[0] for f in demo.frames[:fps+1]])
            for other in group:
                if other is demo:
                    continue
                positions = np.array([f[0] for f in other.frames])
                distance = np.linalg.norm(positions[:len(prefix)] - prefix, axis=1)
                prefix_error = max(prefix_error, float(distance.max()))
                if distance[0] > 0.001 or distance.max() > 0.08 or abs(
                        demo.frames[0][1] - other.frames[0][1]) > 0.005:
                    raise ValueError("配对路线不具备共同起点和起步方向")
                try:
                    check_task(positions[:, [0, 2]], task, radius)
                except ValueError:
                    mismatches += 1
                else:
                    raise ValueError("错误分支或路侧也通过了任务验收")
    return {"groups": len(groups), "wrong_choices_rejected": mismatches,
            "max_first_second_gap_m": prefix_error}


def _write_lines(path, rows):
    """单文件原子替换，防止读到截断的训练索引。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".jsonl.tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for item in rows:
            stream.write(json.dumps(item, allow_nan=False, ensure_ascii=False,
                                    separators=(",", ":")) + "\n")
    temp.replace(path)


def export_dataset(output, config, version, demos, *, split="train"):
    """按场景确定集合，按共同起点固定措辞风格，避免从句式推测目标选择。"""
    output = Path(output)
    if split not in ("train", "val"):
        raise ValueError("集合必须为 train 或 val")
    fps = config["motion"]["fps"]
    scene = config["road_vln"]["scene_group"]
    anchor = config["navigation"]["camera_anchor_height_m"]
    height = config["motion"]["camera_height_m"] - anchor
    radius = config["navmesh"]["agent_width_m"] / 2
    summary = _validate_alternatives(demos, radius, fps)
    style_base = int(config_digest([scene, config["navigation"]["seed"]])[:8], 16)
    group_styles = {}
    episodes, instructions, rows = [], [], []
    for i, demo in enumerate(demos):
        folder = output / f"route_{i:04d}"
        video, camera = folder / "navigation_rgb.mp4", folder / "navigation_poses.json"
        positions = np.load(folder / "trajectory.npy", allow_pickle=False)
        goal = np.asarray([f[0] for f in demo.frames]) + [0, anchor, 0]
        if positions.shape != goal.shape or not np.allclose(positions, goal, atol=1e-6, rtol=0):
            raise ValueError(f"{folder.name} 录制轨迹与已验收轨迹不一致")
        task = demo.task
        check_task(positions[:, [0, 2]], task, radius)
        motion = frame_motion(positions, [f[1] for f in demo.frames],
                              [f[2] for f in demo.frames], fps)
        poses = json.loads(camera.read_text(encoding="utf-8"))["frames"]
        error = verify_timeline(motion, poses, _video_time(video), height)
        hashes = {"rgb": _digest(video), "poses": _digest(camera),
                  "body": _digest(folder / "trajectory.npy")}
        episode_id = config_digest({"scene": scene, "media": hashes})[:20]
        supervision = output / "supervision" / episode_id
        supervision.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(supervision / "motion.npz", **motion, capture_xz_m=demo.capture)
        write_json_atomic(supervision / "steps.json", task)
        if demo.boundaries:
            write_json_atomic(supervision / "boundaries.json", demo.boundaries)
        family = scene + "_" + task["site_id"]
        entry = {"episode_id": episode_id, "route": folder.name, "scene_group": scene,
                 "route_family_id": family, "group": family + "_" + str(task["approach"]),
                 "split": split, "frames": len(positions), "fps": fps, "sha256": hashes,
                 "video": video.relative_to(output).as_posix(),
                 "poses": camera.relative_to(output).as_posix(),
                 "motion": (supervision / "motion.npz").relative_to(output).as_posix(),
                 "task": (supervision / "steps.json").relative_to(output).as_posix(),
                 "checks": dict(demo.checks, max_pts_error_s=error)}
        if demo.boundaries:
            entry["boundaries"] = (supervision / "boundaries.json").relative_to(output).as_posix()
        episodes.append(entry)
        examples = list(windows(motion, fps))
        style = group_styles.setdefault(entry["group"], (style_base + len(group_styles)) % 12)
        for variant in instruction_variants(task, len(positions), demo.checks["length_m"], style=style):
            instruction_id = config_digest(dict(variant, episode_id=episode_id))[:20]
            ref = {"episode_id": episode_id, "instruction_id": instruction_id}
            instructions.append({**ref, **variant, "source": "navmesh_zh_v2"})
            rows.extend({**ref, **sample} for sample in examples)
    if len({e["episode_id"] for e in episodes}) != len(episodes):
        raise ValueError("重复的物理路线")
    _write_lines(output / "episodes.jsonl", episodes)
    _write_lines(output / "instructions.jsonl", instructions)
    _write_lines(output / "training" / f"{split}.jsonl", rows)
    capture = np.concatenate([d.capture for d in demos])
    summary.update(routes=len(episodes), frames=len(capture), instructions=len(instructions),
                   distinct_texts=len({v["text"] for v in instructions}),
                   negative_instructions=sum(v["explicit_avoid"] for v in instructions),
                   windows=len(rows), stop_windows=sum(r["target"]["stop_now"] for r in rows),
                   max_pts_error_s=max(e["checks"]["max_pts_error_s"] for e in episodes),
                   mean_capture_xz_m=float(capture.mean()), max_capture_xz_m=float(capture.max()),
                   p95_capture_xz_m=float(np.percentile(capture, 95)))
    write_json_atomic(output / "dataset.json", {
        "schema": "road-vln-zh-v1", "scene_group": scene, "source": version,
        "status": "geometry_verified", "split": split, "fps": fps,
        "coordinates": "Habitat Y-up，局部前向为正、左向为正、左转为正",
        "future_local": ["forward_m", "left_m", "yaw_rad"],
        "actions": ["signed_m", "delta_yaw_rad", "dt_s"],
        "history_invalid": -1, "horizon_s": 2, "prediction_hz": 5,
        "constraints": dict(config["road_vln"],
                            max_camera_xz_m=config["navigation"]["camera_trajectory_buffer_m"]),
        "summary": summary})
    print(json.dumps(summary, ensure_ascii=False))
    return episodes
