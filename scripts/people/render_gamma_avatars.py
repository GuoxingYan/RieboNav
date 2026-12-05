"""用 Habitat-GS 原生 GaussianAvatar 和固定机位渲染万达行人视频。"""

import argparse
from contextlib import ExitStack
import json
import os
import pickle
from pathlib import Path

os.environ.setdefault("MAGNUM_LOG", "quiet")

import imageio.v2 as imageio
import magnum as mn
import numpy as np
import habitat_sim
from habitat_sim.utils.common import quat_from_two_vectors
from habitat_sim.utils.settings import default_sim_settings, make_cfg

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCENE_DIR = ROOT / "data/scene_fullres"
AVATARS = Path(os.environ.get("CLOUDROBO_AVATAR_ROOT", ROOT / "data/avatars"))
DEFAULT_DRIVER = ROOT / "outputs/dynamic-pedestrians/single.driver.pkl"
DEFAULT_OUT = ROOT / "outputs/dynamic-pedestrians"
WIDTH, HEIGHT, FPS = 960, 540, 20


def write_dataset(driver, avatar, out_dir, scene_dir=SCENE_DIR, avatar_root=AVATARS):
    """为同一 NavMesh 和全质量高斯写入隔离的 Habitat 场景配置。"""
    source_dir = Path(scene_dir).resolve()
    avatar_root = Path(avatar_root).resolve()
    out_dir = Path(out_dir)
    scene_dir = out_dir / "scene"
    (scene_dir / "stages").mkdir(parents=True, exist_ok=True)
    (scene_dir / "scenes").mkdir(parents=True, exist_ok=True)
    config = {
        "stages": {"paths": {".json": ["stages"]}},
        "scene_instances": {"paths": {".json": ["scenes"]}},
        "navmesh_instances": {"wanda_dynamic": str(source_dir / "wanda.navmesh")},
    }
    (scene_dir / "wanda.scene_dataset_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8",
    )
    stage = {
        "render_asset": str(source_dir / "wanda_crop.gs.ply"),
        "collision_asset": str(source_dir / "wanda_crop_mesh_yup.ply"),
        "render_asset_type": "gaussian_splatting",
        "orient_up": [0, 1, 0], "orient_front": [0, 0, -1],
        "units_to_meters": 1.0, "frustum_culling": False,
    }
    (scene_dir / "stages/wanda_dynamic.stage_config.json").write_text(
        json.dumps(stage, indent=2), encoding="utf-8",
    )
    instance = {
        "stage_instance": {"template_name": "wanda_dynamic"},
        "navmesh_instance": "wanda_dynamic", "time_max": 0,
        "time_loop": False,
    }
    if avatar is not None:
        entries = avatar if isinstance(avatar, list) else [{"name": avatar, "driver": driver}]
        for item in entries:
            with Path(item["driver"]).open("rb") as stream:
                driver_data = pickle.load(stream)
            if not np.isclose(float(driver_data["fps"]), 40.0):
                raise ValueError("当前 Habitat-GS GaussianAvatar 固定按 40 FPS 播放，driver 须为 40 FPS")
        instance["gaussian_avatars"] = [
            {
                "name": item["name"],
                "canonical_gaussians": str(avatar_root / item["name"] / "canonical_gs.npz"),
                "driver": str(Path(item["driver"]).resolve()),
                "smpl_model_path": str(avatar_root / "smplx"),
                "smpl_type": "smplx", "smpl_gender": "female", "scale": 1.0,
                "offset_y": 0.0, "time_begin": 0.0,
            }
            for item in entries
        ]
    scene_instance = scene_dir / "scenes/wanda_dynamic.scene_instance.json"
    scene_instance.write_text(json.dumps(instance, indent=2), encoding="utf-8")
    return scene_instance


def camera_pose(position, target):
    """計算 Habitat -Z 前向座標系下指向觀察目標的相機旋轉。"""
    direction = np.asarray(target, dtype=np.float64) - np.asarray(position, dtype=np.float64)
    rotation = quat_from_two_vectors(np.array([0.0, 0.0, -1.0]), direction)
    return rotation


def make_sim(scene_instance, position, target, width=WIDTH, height=HEIGHT, hfov=40, expected_avatars=1):
    """載入原生高斯場景和 Avatar，註冊固定 RGB/深度相機並初始化單例。"""
    settings = dict(default_sim_settings)
    settings.update({
        "scene_dataset_config_file": str(scene_instance.parent.parent / "wanda.scene_dataset_config.json"),
        "scene": str(scene_instance), "enable_physics": False,
        "gaussian_auto_play": False, "gaussian_time": 0.0,
        "gaussian_time_loop": False, "width": width, "height": height,
        "sensor_height": 0.0, "hfov": hfov, "depth_sensor": True,
        "semantic_sensor": False,
    })
    config = make_cfg(settings)
    agent_cfg = config.agents[0]
    agent_cfg.sensor_specifications = [
        spec for spec in agent_cfg.sensor_specifications
        if spec.uuid in {"color_sensor", "depth_sensor"}
    ]
    sim = habitat_sim.Simulator(config)
    agent = sim.get_agent(0)
    state = agent.get_state()
    state.position = mn.Vector3(*position)
    state.rotation = camera_pose(position, target)
    agent.set_state(state, reset_sensors=True)
    ids = list(sim.get_gaussian_avatar_ids())
    if len(ids) != expected_avatars:
        sim.close()
        raise RuntimeError(f"期望加载 {expected_avatars} 个 GaussianAvatar，实际实例 ID 为 {ids}")
    return sim


def capture(sim, out_file, seconds, fps=FPS, width=WIDTH, height=HEIGHT,
            start_time=0.0, hfov=40, frame_prefix="single"):
    """同步录制有人/无人对照视频，并用 RGB-D 差分检查人体可见性与前后遮挡。"""
    manager = getattr(sim, "_gaussian_avatar_manager", None)
    avatars = manager.avatars if manager and manager.avatars else []
    avatar_ids = list(sim.get_gaussian_avatar_ids())
    frame_count = round(float(seconds) * fps)
    if any(avatar.precomputed_joint_mats.shape[0] < 2 for avatar in avatars):
        raise RuntimeError("Avatar 关节矩阵帧数不足")
    def video_writer(path):
        """以固定 H.264 参数建立 MP4 编码器。"""
        return imageio.get_writer(
            str(path), fps=fps, codec="libx264", quality=None,
            macro_block_size=None, output_params=["-crf", "20", "-preset", "fast"],
        )

    changed_counts, foreground_counts, depth_deltas = [], [], []
    keyframes = {0, *(round(frame_count * fraction) for fraction in (0.2, 0.4, 0.6, 0.8)), frame_count - 1}
    with ExitStack() as writers:
        video = writers.enter_context(video_writer(out_file))
        baseline_writer = (
            writers.enter_context(video_writer(out_file.with_name("control.mp4")))
            if avatar_ids else None
        )
        for index in range(frame_count):
            t = start_time + index / fps
            if avatars:
                sim.gaussian_time = min(t, min(avatar.time_end for avatar in avatars) - 1.0 / fps)
                sim._update_gaussian_avatars()
            if avatar_ids:
                for current_id in avatar_ids:
                    sim.set_gaussian_avatar_visible(current_id, False)
            base_obs = sim.get_sensor_observations()
            base_rgb = np.asarray(base_obs["color_sensor"])[..., :3]
            base_depth = np.asarray(base_obs["depth_sensor"])
            if avatar_ids:
                for current_id in avatar_ids:
                    sim.set_gaussian_avatar_visible(current_id, True)
                sim._update_gaussian_avatars()
            obs = sim.get_sensor_observations() if avatar_ids else base_obs
            rgb = np.asarray(obs["color_sensor"])[..., :3]
            depth = np.asarray(obs["depth_sensor"])
            if rgb.shape[:2] != (height, width) or not np.isfinite(depth).any():
                raise RuntimeError(f"相机输出尺寸/深度异常：{rgb.shape}, {depth.shape}")
            video.append_data(rgb)
            if avatar_ids:
                delta = np.max(np.abs(rgb.astype(np.int16) - base_rgb.astype(np.int16)), axis=-1)
                changed = delta > 12
                depth_delta = base_depth - depth
                foreground = (
                    changed & np.isfinite(depth) & np.isfinite(base_depth)
                    & (depth_delta > 0.03)
                )
                changed_counts.append(int(changed.sum()))
                foreground_counts.append(int(foreground.sum()))
                valid_delta = depth_delta[changed & np.isfinite(depth) & np.isfinite(base_depth)]
                depth_deltas.extend(valid_delta[::max(1, valid_delta.size // 100)].tolist())
                baseline_writer.append_data(base_rgb)
                if index in keyframes:
                    imageio.imwrite(out_file.with_name(f"{frame_prefix}_{index:04d}.png"), rgb)
                    imageio.imwrite(out_file.with_name(f"control_{index:04d}.png"), base_rgb)
                    overlay = base_rgb.copy()
                    overlay[changed] = np.array([255, 35, 25], dtype=np.uint8)
                    imageio.imwrite(out_file.with_name(f"diff_{index:04d}.png"), overlay)
                    np.savez_compressed(
                        out_file.with_name(f"depth_{index:04d}.npz"),
                        with_avatar=depth.astype(np.float32),
                        control=base_depth.astype(np.float32),
                    )
            if index % max(1, fps) == 0:
                print(f"{out_file.name}: {index}/{frame_count} t={t:.2f}s", flush=True)
        if baseline_writer is not None:
            baseline_writer.close()
    metrics = {"frames": frame_count, "fps": fps, "width": width, "height": height}
    if avatar_ids:
        metrics["comparison"] = {
            "changed_pixels_min": min(changed_counts),
            "changed_pixels_max": max(changed_counts),
            "changed_pixels_median": float(np.median(changed_counts)),
            "avatar_foreground_pixels_min": min(foreground_counts),
            "avatar_foreground_pixels_max": max(foreground_counts),
            "avatar_foreground_pixels_median": float(np.median(foreground_counts)),
            "visible_frames": int(sum(count > 100 for count in changed_counts)),
            "changed_pixel_depth_delta_median_m": float(np.median(depth_deltas)) if depth_deltas else None,
        }
    return metrics


def main():
    """生成单人场景配置并用固定相机录制原生 Avatar 动画。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", type=Path, default=DEFAULT_DRIVER)
    parser.add_argument("--scene-dir", type=Path, default=SCENE_DIR)
    parser.add_argument("--avatar-root", type=Path, default=AVATARS)
    parser.add_argument("--avatar", default="avatar1")
    parser.add_argument("--second-driver", type=Path)
    parser.add_argument("--second-avatar", default="avatar2")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seconds", type=float, default=8.05)
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--height", type=int, default=HEIGHT)
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--control-only", action="store_true")
    parser.add_argument("--camera-position", type=float, nargs=3,
                        default=[-37.8559, 12.3419, 19.0860])
    parser.add_argument("--camera-target", type=float, nargs=3,
                        default=[-33.7, 11.95, 1.5])
    parser.add_argument("--camera-hfov", type=float, default=40)
    parser.add_argument("--start-time", type=float, default=0.0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    avatar_name = None if args.control_only else args.avatar
    avatar_specs = (
        None if avatar_name is None else [{"name": avatar_name, "driver": args.driver}]
    )
    if args.second_driver is not None:
        if args.control_only:
            parser.error("--second-driver cannot be combined with --control-only")
        avatar_specs.append({"name": args.second_avatar, "driver": args.second_driver})
    instance = write_dataset(args.driver, avatar_specs, args.output_dir,
                             scene_dir=args.scene_dir, avatar_root=args.avatar_root)
    target = args.camera_target
    position = args.camera_position
    result = {"camera_position": position, "camera_target": target,
              "avatars": [item["name"] for item in avatar_specs or []],
              "source_driver": str(args.driver), "driver_report": str(args.driver.with_suffix('.json'))}
    sim = make_sim(instance, position, target, args.width, args.height,
                   args.camera_hfov, expected_avatars=len(avatar_specs or []))
    try:
        file_name = (
            "control.mp4" if args.control_only else
            "multi.mp4" if args.second_driver is not None else "single.mp4"
        )
        result.update(capture(sim, args.output_dir / file_name, args.seconds,
                              args.fps, args.width, args.height, args.start_time,
                              args.camera_hfov,
                              "multi" if args.second_driver is not None else "single"))
        result["video"] = str(args.output_dir / file_name)
    finally:
        sim.close()
    (args.output_dir / "render.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
