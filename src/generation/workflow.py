# 中文说明：按配置协调单路线 NavMesh、导航、渲染和产物写出。
"""按配置协调单路线 NavMesh、导航、渲染和产物写出。"""
import copy
import json
import time
from pathlib import Path

import habitat_sim as hs
import magnum as mn
import numpy as np
from PIL import Image

from src.simulation.scene import prepare_scene
from src.simulation.navmesh import build_navmesh_settings
from src.navigation.planner import (camera_trajectory_island_stats, choose_route,
                                    load_camera_trajectory, append_capture_goal,
                                    build_motion, build_rich_motion,
                                    max_camera_trajectory_distance,
                                    route_within_camera_buffer, yaw_quaternion,
                                    frames_within_navmesh)
from src.visualization import (topdown_plots, save_gaussian_navmesh_overlay,
                            save_camera_density_comparison,
                            project_navmesh_world_to_topdown_pixels,
                            render_ground_sliced_gaussian_topdown)
from src.navigation.avoidance import plan_around_synthetic_obstacle
from src.obstacles.scenarios import (SCENARIO_TAGS, choose_scenario,
                                      merge_scenario_tag, narrow_passage_result_tag,
                                      scenario_obstacles)
from src.navigation.avoidance import plan_around_obstacles
from src.obstacles.orchestration import build_edge_follow_scenario
from src.recording.manifest import build_route_manifest, write_json_atomic
from src.navigation.motion_primitives import classify_trajectory_tags
from src.generation.types import GenerationResult, RouteRequest
from src.generation.render import (RenderContext, render_and_record,
                                   _remove_render_obstacles, _validate_rgb_quality)
from src.generation.report import build_final_report
from src.core.geometry import minimum_horizontal_distance


def _copy_route_config(config):
    """派生单路线配置并隔离场景参数，避免临时重试状态污染调用方。"""
    route_config = copy.deepcopy(config)
    route_config.setdefault("navigation_scenarios", {})
    return route_config






def _run_route_impl(args, config, render_sim=None):
    """执行单条路线的规划、RGB/Depth 渲染、MCAP 写入和验证。"""
    scene = prepare_scene(args.scene_dir, config)
    scene_dir, stage_config = scene.directory, scene.stage
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    collision_mesh, navmesh_path = scene.collision_mesh, scene.navmesh
    report = {"config_file": str(args.config.resolve()), "scene_dir": str(scene_dir.resolve())}

    nav = config["navmesh"]
    settings = build_navmesh_settings(nav, hs)
    effective_agent_radius = float(settings.agent_radius)
    if config["scene"]["bake_navmesh"] and not args.skip_bake:
        simulator_cfg = hs.SimulatorConfiguration()
        simulator_cfg.scene_id = str(collision_mesh)
        simulator_cfg.create_renderer = False; simulator_cfg.load_semantic_mesh = False
        with hs.Simulator(hs.Configuration(simulator_cfg, [hs.agent.AgentConfiguration()])) as sim:
            start_time = time.time()
            if not sim.recompute_navmesh(sim.pathfinder, settings):
                raise RuntimeError(f"NavMesh 烘焙失败：{collision_mesh}")
            sim.pathfinder.save_nav_mesh(str(navmesh_path))
            report["bake_seconds"] = time.time() - start_time

    pathfinder = hs.PathFinder()
    if not pathfinder.load_nav_mesh(str(navmesh_path)):
        raise RuntimeError(f"NavMesh 加载失败：{navmesh_path}")
    pathfinder.seed(config["navigation"]["seed"])
    if pathfinder.navigable_area <= 10:
        raise RuntimeError(
            f"NavMesh 可导航面积不足：{pathfinder.navigable_area:.3f} m^2，要求大于 10 m^2")
    largest_island = int(np.argmax([pathfinder.island_area(i) for i in range(pathfinder.num_islands)]))
    generation_profile = config["motion"].get("generation_profile", "rich")
    motion_diagnostics = None
    if generation_profile == "rich":
        batch_index = int(config["generation"].get("batch_index", 0))
        batch_size = int(config["generation"].get("batch_size", 1))
        points, island, frames, motion_diagnostics = build_rich_motion(
            pathfinder, config, batch_index, batch_size)
        points, goal_connector = append_capture_goal(
            pathfinder, points, config, config["navigation"]["seed"])
        if len(goal_connector):
            frames = build_motion(pathfinder, points, config)
            motion_diagnostics = dict(motion_diagnostics or {})
            motion_diagnostics["capture_goal_connector_length_m"] = float(
                np.linalg.norm(np.diff(goal_connector, axis=0), axis=1).sum())
        requested = hs.ShortestPath()
        requested.requested_start = points[0]
        requested.requested_end = points[-1]
        if not pathfinder.find_path(requested):
            raise RuntimeError("丰富运动轨迹端点之间无法计算 NavMesh 测地距离")
        path = requested
        original_points = points
        obstacle = None
    else:
        path, island = choose_route(pathfinder, config, navmesh_path=navmesh_path)
        original_points = np.asarray(path.points, dtype=np.float32)
        points, obstacle = plan_around_synthetic_obstacle(pathfinder, original_points, config)
        frames = build_motion(pathfinder, points, config)
    scenario = None
    scenario_obstacles_data = []
    route_config = _copy_route_config(config)
    scenario_config = route_config["navigation_scenarios"]
    if scenario_config.get("enabled", False):
        mode = scenario_config.get("mode", "weighted_random")
        if mode == "fixed":
            scenario = scenario_config.get("fixed_type")
            if scenario not in SCENARIO_TAGS:
                raise ValueError("navigation_scenarios.fixed_type 必须是支持的场景标签")
        elif mode == "weighted_random":
            scenario = choose_scenario(scenario_config.get("weights"),
                                       config["navigation"]["seed"])
        else:
            raise ValueError("navigation_scenarios.mode 必须是 fixed 或 weighted_random")
        scene_seed = int(config["navigation"]["seed"])
        if scenario == "edge_follow":
            points = build_edge_follow_scenario(pathfinder, points, route_config)
            scenario_obstacles_data = []
        else:
            scenario_obstacles_data = scenario_obstacles(
                scenario, points, route_config, scene_seed)
            original_points = np.asarray(points, dtype=np.float32)
            triggered_scenario_obstacles = [item for item in scenario_obstacles_data
                                            if item.get("triggered")]
            clearance_attempts = 0
            while True:
                points, scenario_obstacles_data = plan_around_obstacles(
                    pathfinder, original_points, scenario_obstacles_data, route_config)
                frames = build_motion(pathfinder, points, config)
                insufficient = []
                actual_positions = np.asarray([frame[0] for frame in frames],
                                              dtype=np.float64)
                for item in triggered_scenario_obstacles:
                    obstacle_xz = np.asarray(item["center"], dtype=np.float64)[[0, 2]]
                    minimum_distance = float(np.linalg.norm(
                        actual_positions[:, [0, 2]] - obstacle_xz, axis=1).min())
                    physical_clearance = (float(item["radius_m"])
                        + float(config["navmesh"]["agent_width_m"]) / 2.0
                        + float(scenario_config.get("safety_margin_m", 0.25)))
                    item["actual_min_center_distance_m"] = minimum_distance
                    item["required_physical_clearance_m"] = physical_clearance
                    if minimum_distance < physical_clearance - 0.02:
                        insufficient.append(item)
                if not insufficient:
                    break
                clearance_attempts += 1
                maximum_attempts = int(scenario_config.get(
                    "max_clearance_replans", 5))
                if clearance_attempts >= maximum_attempts:
                    closest = min(insufficient, key=lambda item:
                                  item["actual_min_center_distance_m"]
                                  - item["required_physical_clearance_m"])
                    raise RuntimeError(
                        "rich 轨迹净距闭环重规划达到上限: "
                        f"actual={closest['actual_min_center_distance_m']:.3f}m, "
                        f"required={closest['required_physical_clearance_m']:.3f}m")
                current_margin = float(scenario_config.get(
                    "trajectory_smoothing_margin_m", 0.0))
                scenario_config["trajectory_smoothing_margin_m"] = current_margin + 0.5
            for item in triggered_scenario_obstacles:
                item["clearance_replan_attempts"] = clearance_attempts
            if scenario_obstacles_data and any(item.get("triggered")
                                                for item in scenario_obstacles_data):
                scenario_path = hs.ShortestPath()
                scenario_path.requested_start = points[0]
                scenario_path.requested_end = points[-1]
                if not pathfinder.find_path(scenario_path):
                    raise RuntimeError("新增障碍绕行路线的端点之间无法得到 NavMesh 测地距离")
                path = scenario_path
        if scenario == "edge_follow" or not scenario_config.get("enabled", False):
            frames = build_motion(pathfinder, points, config)
        if any(item.get("triggered") for item in scenario_obstacles_data):
            scenario_camera_prior = load_camera_trajectory(config)
            if not route_within_camera_buffer(
                    points, scenario_camera_prior,
                    config["navigation"].get("camera_trajectory_buffer_m", 0.0)):
                raise RuntimeError("障碍物绕行路径离开 cameras.json 采集轨迹缓冲区")
        if generation_profile == "rich":
            scenario_length = float(np.linalg.norm(
                np.diff(np.asarray(points, dtype=np.float64), axis=0), axis=1).sum())
            minimum = float(config["motion"].get("min_generated_route_length_m", 50.0))
            maximum = float(config["motion"].get("max_generated_route_length_m", 100.0))
            if not minimum <= scenario_length <= maximum:
                raise RuntimeError("障碍场景调整后的 rich 路线长度超出配置范围")
            motion_diagnostics = dict(motion_diagnostics or {})
            motion_diagnostics["navigation_scenario_adjusted"] = True
            motion_diagnostics["scenario_route_length_m"] = scenario_length
        if scenario is not None:
            motion_diagnostics = dict(motion_diagnostics or {})
            motion_diagnostics["motion_events"] = []
    if not frames_within_navmesh(pathfinder, frames):
        raise RuntimeError("最终逐帧轨迹或帧间路径离开 NavMesh，拒绝写出")
    # NavMesh 内部以脚底地面为路径锚点，导出的轨迹位姿使用机器人本体中心高度。
    trajectory_height = float(config["navigation"].get("camera_anchor_height_m", 0.0))
    if trajectory_height:
        height_offset = np.array([0.0, trajectory_height, 0.0], dtype=np.float32)
        frames = [(np.asarray(position, dtype=np.float32) + height_offset,
                   yaw, timestamp) for position, yaw, timestamp in frames]
    trajectory_tags = classify_trajectory_tags(
        frames, (motion_diagnostics or {}).get("motion_events"),
        config["navmesh"].get("elevation_change_threshold_m", 0.15))
    scenario_tag = (narrow_passage_result_tag(scenario_obstacles_data)
                    if scenario == "narrow_passage_detour" and scenario_obstacles_data
                    else scenario)
    scenario_tag_applied = scenario == "edge_follow" or any(
        item.get("triggered") for item in scenario_obstacles_data)
    if scenario == "narrow_passage_detour" and scenario_obstacles_data:
        scenario_tag_applied = True
    trajectory_tags = merge_scenario_tag(trajectory_tags, scenario_tag,
                                         scenario_tag_applied)
    if generation_profile == "rich":
        final_motion_length = float(sum(np.linalg.norm(
            frames[index][0] - frames[index - 1][0])
            for index in range(1, len(frames))))
        minimum = float(config["motion"].get("min_generated_route_length_m", 50.0))
        maximum = float(config["motion"].get("max_generated_route_length_m", 100.0))
        if not minimum <= final_motion_length <= maximum:
            raise RuntimeError("最终场景轨迹重新参数化后不满足 rich 长度约束")
        motion_diagnostics = dict(motion_diagnostics or {})
        motion_diagnostics["cumulative_distance_m"] = final_motion_length
    if scenario is not None:
        scenario_path = hs.ShortestPath()
        scenario_path.requested_start = points[0]
        scenario_path.requested_end = points[-1]
        if not pathfinder.find_path(scenario_path):
            raise RuntimeError("场景调整后的路线端点无法计算 NavMesh 距离")
        path = scenario_path
    if obstacle and obstacle.get("triggered"):
        actual_positions = np.asarray([frame[0] for frame in frames], dtype=np.float64)
        minimum_clearance = minimum_horizontal_distance(
            actual_positions, obstacle["center"])
        required_clearance = float(obstacle["planning_clearance_radius_m"])
        if minimum_clearance < required_clearance - 0.03:
            raise RuntimeError(
                "实际逐帧轨迹未满足临时障碍净距："
                f"{minimum_clearance:.3f}m < {required_clearance:.3f}m")
        obstacle["actual_min_center_distance_m"] = minimum_clearance
        obstacle["actual_clearance_margin_m"] = minimum_clearance - (
            float(obstacle["radius_m"]) + float(nav["agent_width_m"]) / 2.0)
    for scenario_obstacle in scenario_obstacles_data:
        if not scenario_obstacle.get("triggered"):
            continue
        actual_positions = np.asarray([frame[0] for frame in frames], dtype=np.float64)
        minimum_clearance = minimum_horizontal_distance(
            actual_positions, scenario_obstacle["center"])
        # 平滑余量只用于 A* 预留空间；最终验收检查代理、本体和配置安全净距。
        required_clearance = (float(scenario_obstacle["radius_m"])
            + float(nav["agent_width_m"]) / 2.0
            + float(scenario_config.get("safety_margin_m", 0.25)))
        if minimum_clearance < required_clearance - 0.03:
            raise RuntimeError(
                "实际轨迹未满足新增场景障碍物净距: "
                f"actual={minimum_clearance:.3f}m, required={required_clearance:.3f}m, "
                f"obstacle={scenario_obstacle.get('asset_path')}")
        scenario_obstacle["actual_min_center_distance_m"] = minimum_clearance
    camera_prior = load_camera_trajectory(config)
    density_report = None
    if camera_prior is not None:
        stats = camera_trajectory_island_stats(pathfinder, camera_prior, navmesh_path, config)
        filter_enabled = bool(config["navigation"].get("use_camera_trajectory_density_filter", True))
        density_report = {
            "enabled": filter_enabled,
            "source_file": camera_prior["source_file"],
            "candidate_count": int(len(stats["candidate_islands"])),
            "min_points": stats["min_points"],
            "min_points_per_100m2": stats["min_points_per_100m2"],
            "islands": [{"island": int(i), "area_m2": float(stats["areas_m2"][i]),
                         "camera_trajectory_points": int(stats["counts"][i]),
                         "points_per_100m2": float(stats["density_per_100m2"][i]),
                         "retained": bool(stats["keep"][i])}
                        for i in range(len(stats["areas_m2"]))],
        }
        stats["bounds"] = (float(np.asarray(pathfinder.get_bounds())[0, 0]),
                           float(np.asarray(pathfinder.get_bounds())[1, 0]),
                           float(np.asarray(pathfinder.get_bounds())[0, 2]),
                           float(np.asarray(pathfinder.get_bounds())[1, 2]))
        triangles = [(island_id, np.asarray(pathfinder.build_navmesh_vertices(island_id))
                      .reshape(-1, 3, 3)) for island_id in range(pathfinder.num_islands)]
        triangles = [(island_id, tri) for island_id, tri in triangles if len(tri)]
        if config["output"].get("camera_trajectory_density_comparison", True):
            mesh_path = Path(stage_config["collision_asset"])
            if not mesh_path.is_absolute():
                mesh_path = scene_dir / mesh_path
            save_camera_density_comparison(
                triangles, stats, np.asarray([frame[0] for frame in frames]),
                camera_prior["capture_segments"], mesh_path, scene_dir,
                output_dir / "camera_trajectory_density_comparison.png", config)
    elif camera_prior is None:
        density_report = {"enabled": False, "reason": "camera trajectory prior disabled or unavailable"}
    else:
        density_report = {"enabled": False, "reason": "density filter disabled by configuration"}
    camera_buffer_ok = route_within_camera_buffer(
        points, camera_prior, config["navigation"].get("camera_trajectory_buffer_m", 0.0))
    if scenario is not None and camera_prior is not None and not camera_buffer_ok:
        raise RuntimeError("最终导航场景轨迹超出采集轨迹缓冲范围")
    if not route_within_camera_buffer(
            np.asarray([frame[0] for frame in frames]), camera_prior,
            config["navigation"].get("camera_trajectory_buffer_m", 0.0)):
        raise RuntimeError("实际 NavMesh 移动轨迹离开 cameras.json 采集轨迹缓冲区")
    max_capture_distance = max_camera_trajectory_distance(
        np.asarray([frame[0] for frame in frames], dtype=np.float32)
        - np.array([0.0, trajectory_height, 0.0], dtype=np.float32), camera_prior)
    if config["output"].get("numpy_trajectory_files", True):
        np.save(output_dir / "path.npy", points)
        np.save(output_dir / "trajectory.npy", np.asarray([frame[0] for frame in frames]))
    report.update(navmesh=str(navmesh_path.resolve()), navigable_area_m2=float(pathfinder.navigable_area),
                  num_islands=int(pathfinder.num_islands), largest_island=largest_island, route_island=island,
                  largest_island_area_m2=float(pathfinder.island_area(largest_island)),
                  all_island_areas_m2=[float(pathfinder.island_area(i)) for i in range(pathfinder.num_islands)],
                  bounds=[np.asarray(x).tolist() for x in pathfinder.get_bounds()],
                  navmesh_settings={"cell_size_m": nav["cell_size_m"], "cell_height_m": nav["cell_height_m"],
                                    "agent_width_m": nav["agent_width_m"],
                                    "agent_radius_m": effective_agent_radius,
                                    "obstacle_clearance_m": nav.get("obstacle_clearance_m", 0.0),
                                    "agent_height_m": nav["agent_height_m"], "max_climb_m": nav["max_climb_m"],
                                    "max_slope_deg": nav["max_slope_deg"], "edge_max_error_m": nav["edge_max_error_m"]},
                  agent_width_m=nav["agent_width_m"], agent_radius_m=effective_agent_radius,
                  obstacle_clearance_m=nav.get("obstacle_clearance_m", 0.0),
                  agent_height_m=nav["agent_height_m"], geodesic_distance_m=float(path.geodesic_distance),
                  max_camera_trajectory_distance_m=max_capture_distance,
                  planned_path_length_m=float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
                  navigation_steps=len(frames) - 1, goal_error_m=float(np.linalg.norm(
                      frames[-1][0] - np.array([0.0, trajectory_height, 0.0],
                                               dtype=np.float32) - points[-1])),
                  all_steps_navigable=all(pathfinder.is_navigable(
                      (frame[0] - np.array([0.0, trajectory_height, 0.0], dtype=np.float32)),
                      0.15) for frame in frames))
    report["synthetic_obstacle"] = obstacle
    report["navigation_scenario"] = {
        "type": scenario,
        "result_tag": scenario_tag if scenario == "narrow_passage_detour" else scenario,
        "tag_applied": scenario_tag_applied,
        "seed": int(config["navigation"]["seed"]),
        "obstacles": scenario_obstacles_data,
        "edge_distance_m": float(scenario_config.get("edge_distance_m", 0.6))
        if scenario == "edge_follow" else None,
    } if scenario else None
    report["motion_generation"] = motion_diagnostics or {
        "generation_profile": "legacy",
        "cumulative_distance_m": float(sum(
            np.linalg.norm(frames[index][0] - frames[index - 1][0])
            for index in range(1, len(frames)))),
    }
    report["tags"] = trajectory_tags
    (output_dir / "trajectory_tags.json").write_text(
        json.dumps(trajectory_tags, ensure_ascii=False, indent=2), encoding="utf-8")
    report["camera_trajectory_prior"] = {
        "enabled": camera_prior is not None,
        "source_file": camera_prior["source_file"] if camera_prior else None,
        "source_pose_count": camera_prior["source_count"] if camera_prior else 0,
        "unique_position_count": camera_prior["unique_count"] if camera_prior else 0,
        "buffer_m": float(config["navigation"].get("camera_trajectory_buffer_m", 0.0)),
        "max_distance_m": max_capture_distance,
        "endpoints_prefer_camera_trajectory": bool(config["navigation"].get(
            "prefer_camera_trajectory_endpoints", False)),
        "route_within_buffer": bool(camera_buffer_ok),
        "coordinate_conversion": "source Z-up (x,y,z) -> Habitat Y-up (x,z,-y)",
        "endpoints_source": ("camera_trajectory_xyz_snapped_to_navmesh"
                             if camera_prior is not None and config["navigation"].get(
                                 "prefer_camera_trajectory_endpoints", True)
                             and config["navigation"].get("start") is None
                             else "configured_or_navmesh_sample"),
    }
    report["camera_trajectory_density_filter"] = density_report
    if (config["output"].get("trajectory_topdown", True)
            or config["output"].get("mesh_navmesh_overlay", True)):
        topdown_plots(pathfinder, points, frames, scene_dir, output_dir, config, island,
                      obstacle, scenario_obstacles_data)

    if config["output"].get("gaussian_navmesh_overlay", False) and not args.bake_only:
        import matplotlib
        matplotlib.use("Agg")
        world_bounds = np.asarray(pathfinder.get_bounds(), dtype=np.float64)
        islands = []
        for island_id in range(pathfinder.num_islands):
            triangles = np.asarray(pathfinder.build_navmesh_vertices(island_id)).reshape(-1, 3, 3)
            if len(triangles):
                islands.append((island_id, triangles))
        if render_sim is None:
            raise RuntimeError("Gaussian 正交分块俯视需要复用已注册 topdown_rgb 的 Simulator")
        topdown_rgb, topdown_extent = render_ground_sliced_gaussian_topdown(
            render_sim, islands, config, world_bounds)
        restore_state = hs.AgentState()
        restore_state.position = mn.Vector3(*frames[-1][0].tolist())
        restore_state.rotation = yaw_quaternion(frames[-1][1])
        render_sim.initialize_agent(0, restore_state)
        Image.fromarray(topdown_rgb).save(output_dir / "gaussian_topdown_raw.png")
        width = int(config["visualization"]["image_width_px"])
        height = int(config["visualization"]["image_height_px"])
        projected = [(idx, project_navmesh_world_to_topdown_pixels(tri, topdown_extent, width, height))
                     for idx, tri in islands]
        save_gaussian_navmesh_overlay(
            topdown_rgb, projected, (-0.5, width - 0.5, -0.5, height - 0.5),
            output_dir / "gaussian_navmesh_topdown.png", config)

    render_and_record(RenderContext(
        args=args, config=config, scene_dir=scene_dir, navmesh_path=navmesh_path,
        output_dir=output_dir, frames=frames, obstacle=obstacle,
        scenario_obstacles_data=scenario_obstacles_data,
        trajectory_height=trajectory_height, trajectory_tags=trajectory_tags,
        path=path, motion_diagnostics=motion_diagnostics, report=report,
        render_sim=render_sim))

    preparation_file = scene_dir / "preparation.json"
    report = build_final_report(report, config, preparation_file,
                                hs.__version__, hs.cuda_enabled)
    if config["output"].get("validation_json", True):
        (output_dir / "validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_json_atomic(output_dir / "manifest.json",
                      build_route_manifest(output_dir, config, report))
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def run_route(request: RouteRequest, config, simulator=None) -> GenerationResult:
    """用不可变请求执行单路线，并返回写出路径及诊断报告。"""
    report = _run_route_impl(request, config, render_sim=simulator)
    return GenerationResult(output_dir=request.output, report=report)


def run_one(args, config, render_sim=None):
    """适配旧命令对象与原有无返回值的单路线入口。"""
    run_route(RouteRequest.from_namespace(args), config, simulator=render_sim)
