"""创建 GaussianAvatar 仿真并保证初始化失败时释放资源。"""

import json
import os
import pickle
from pathlib import Path

import numpy as np
import habitat_sim as hs
import magnum as mn
from habitat_sim.utils.settings import default_sim_settings, make_cfg
from src.navigation.planner import yaw_quaternion

ROOT = Path(__file__).resolve().parents[2]
SCENE_DIR = ROOT / "data/scene_fullres"
AVATARS = Path(os.environ.get("CLOUDROBO_AVATAR_ROOT", ROOT / "data/avatars"))


def _simulator(scene_instance, first_state, config, expected_avatars):
    """创建纯传感器 GaussianAvatar 仿真，不启用刚体或动力学。"""
    settings = dict(default_sim_settings)
    settings.update({
        "scene_dataset_config_file": str(scene_instance.parent.parent
                                         / "wanda.scene_dataset_config.json"),
        "scene": str(scene_instance), "enable_physics": False,
        "gaussian_auto_play": False, "gaussian_time": 0.0,
        "gaussian_time_loop": False, "width": config["camera"]["width"],
        "height": config["camera"]["height"], "hfov": config["camera"]["hfov_deg"],
        "depth_sensor": True, "semantic_sensor": False,
        "sensor_height": config["motion"]["camera_height_m"],
    })
    sim_config = make_cfg(settings)
    agent_config = sim_config.agents[0]
    sensors = []
    for uuid, sensor_type in (("color_sensor", hs.SensorType.COLOR),
                              ("depth_sensor", hs.SensorType.DEPTH)):
        sensor = hs.CameraSensorSpec()
        sensor.uuid = uuid
        sensor.sensor_type = sensor_type
        sensor.resolution = [config["camera"]["height"], config["camera"]["width"]]
        sensor.hfov = config["camera"]["hfov_deg"]
        sensor.position = mn.Vector3(0.0, config["motion"]["camera_height_m"], 0.0)
        sensor.near = config["camera"]["near_m"]
        sensor.far = config["camera"]["far_m"]
        sensors.append(sensor)
    agent_config.sensor_specifications = sensors
    sim = hs.Simulator(sim_config)
    try:
        agent = sim.get_agent(0)
        state = agent.get_state()
        state.position = mn.Vector3(float(first_state[0]), float(first_state[1]),
                                    float(first_state[2]))
        state.rotation = yaw_quaternion(float(first_state[3]))
        agent.set_state(state, reset_sensors=True)
        ids = list(sim.get_gaussian_avatar_ids())
        if len(ids) != expected_avatars:
            raise RuntimeError(f"期望 {expected_avatars} 个 Avatar，实际加载 {ids}")
        # 某些 Habitat-Sim 场景别名无法反查 scene-instance 文件，显式按本地已知路径加载配置。
        from habitat_sim.gaussian_avatar import GaussianAvatarManager, load_gaussian_avatars
        avatars = load_gaussian_avatars(sim, scene_instance_path=str(scene_instance))
        if len(avatars) != expected_avatars:
            raise RuntimeError(f"Avatar 配置数与实例数不一致：{len(avatars)} != {expected_avatars}")
        sim._gaussian_avatar_manager = GaussianAvatarManager(avatars)
        sim._gaussian_avatar_automanaged = True
        sim._gaussian_avatar_update_failed = False
    except Exception:
        sim.close()
        raise
    return sim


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
