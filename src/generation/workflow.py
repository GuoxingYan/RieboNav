# 中文说明：按配置协调单路线 NavMesh、导航、渲染和产物写出。
"""按配置协调单路线 NavMesh、导航、渲染和产物写出。"""
import copy
import json
import math
import time
from pathlib import Path

import habitat_sim as hs
import magnum as mn
import numpy as np
from PIL import Image

from src.simulation.scene import prepare_scene
from src.simulation.navmesh import build_navmesh_settings
from src.navigation.planner import (camera_trajectory_island_stats, choose_route,
                                    load_camera_trajectory,
                                    build_motion, build_rich_motion, smooth_obstacle_detour,
                                    max_camera_trajectory_distance,
                                    route_within_camera_buffer, yaw_quaternion,
                                    frames_within_navmesh,
                                    prepend_scheduled_in_place_rotation)
from src.visualization import (topdown_plots, save_gaussian_navmesh_overlay,
                            save_camera_density_comparison,
                            project_navmesh_world_to_topdown_pixels,
                            render_ground_sliced_gaussian_topdown)
from src.navigation.avoidance import plan_around_synthetic_obstacle
from src.obstacles.scenarios import (SCENARIO_TAGS, choose_scenario,
                                      merge_scenario_tag, narrow_passage_result_tag,
                                      scenario_obstacles)
from src.navigation.avoidance import plan_around_obstacles
from src.navigation.edge_follow import build_edge_follow_motion
from src.obstacles.placement import vary_scenario_placement_candidate
from src.recording.manifest import build_route_manifest, write_json_atomic
from src.navigation.motion_primitives import (classify_trajectory_tags, motion_smoothness,
                                               remap_motion_events)
from src.generation.types import GenerationResult, PreparedRoute, RouteRequest
from src.generation.render import (RenderContext, render_and_record,
                                   _remove_render_obstacles, _validate_rgb_quality)
from src.generation.report import build_final_report
from src.core.geometry import minimum_horizontal_distance
from src.config import resolve_path
from src.stairs.assets import load_stair_assets
from src.stairs.scenario import prepare_stair_placement
from src.navigation.stair_trajectory import build_stair_round_trip


def _copy_route_config(config):
    """派生单路线配置并隔离场景参数，避免临时重试状态污染调用方。"""
    route_config = copy.deepcopy(config)
    route_config.setdefault("navigation_scenarios", {})
    return route_config


def _minimum_distance_to_trajectory(points, center):
    """按二维线段投影计算障碍中心到完整逐帧轨迹的最小距离。"""
    route = np.asarray(points, dtype=np.float64)[:, [0, 2]]
    obstacle = np.asarray(center, dtype=np.float64)[[0, 2]]
    if len(route) == 1:
        return float(np.linalg.norm(route[0] - obstacle))
    minimum = math.inf
    for first, second in zip(route[:-1], route[1:]):
        delta = second - first
        fraction = float(np.clip(np.dot(obstacle - first, delta)
                                 / max(float(np.dot(delta, delta)), 1e-12),
                                 0.0, 1.0))
        closest = first + fraction * delta
        minimum = min(minimum, float(np.linalg.norm(closest - obstacle)))
    return minimum


def _validate_narrow_passage_motion(frames, obstacles, config):
    """检查窄路轨迹是否按规划分类穿过门洞或从门洞外绕行。"""
    if len(obstacles) != 2:
        return
    classification = obstacles[0].get("passage_classification")
    if classification not in ("passable", "bypass"):
        return
    centers = np.asarray([item["center"] for item in obstacles], dtype=np.float64)
    center_xz = centers[:, [0, 2]]
    lateral = center_xz[1] - center_xz[0]
    lateral_length = float(np.linalg.norm(lateral))
    if lateral_length <= 1e-6:
        raise RuntimeError("窄路两个障碍物中心重合，无法验证门洞轨迹")
    lateral /= lateral_length
    forward = np.asarray([-lateral[1], lateral[0]], dtype=np.float64)
    gate_center = center_xz.mean(axis=0)
    free_width = lateral_length - sum(float(item["radius_m"]) for item in obstacles)
    safe_half_width = (free_width - float(config["navmesh"]["agent_width_m"])
                       - 2.0 * float(config["navigation_scenarios"].get(
                           "safety_margin_m", 0.25))) / 2.0
    positions = np.asarray([frame[0] for frame in frames], dtype=np.float64)[:, [0, 2]]
    gate_depth = max(0.75, max(float(item["radius_m"]) for item in obstacles) * 2.0)
    through_gate = False
    if safe_half_width > 0:
        for position in positions:
            relative = position - gate_center
            if (abs(float(np.dot(relative, forward))) <= gate_depth
                    and abs(float(np.dot(relative, lateral))) <= safe_half_width):
                through_gate = True
                break
    if classification == "passable" and not through_gate:
        raise RuntimeError("窄路通行分类的最终轨迹没有穿过双障碍门洞")
    if classification == "bypass" and through_gate:
        raise RuntimeError("窄路绕行分类的最终轨迹进入双障碍门洞")
    for item in obstacles:
        item["passage_motion_validated"] = True
        item["passage_motion_crossed_gate"] = through_gate


def _reverse_tip(points, frames, events):
    """按实际倒车起止点定位模板折返处，避免把普通掉头误认成倒车。"""
    event = next((e for e in events if e["type"] == "dead_end_reverse"), None)
    if event is None:
        return None
    start = frames[event["start_frame"]][0]
    end = frames[event["end_frame"]][0]
    for tip in np.flatnonzero(np.all(points[2:] == points[:-2], axis=1)) + 1:
        if (np.linalg.norm(points[tip] - start) < 1e-4
                and np.linalg.norm(points[tip + 1] - end) < 1e-4):
            return int(tip)
    raise RuntimeError("倒车事件与原始盲端几何不一致，不能安全重规划")


def _plan_detour_sections(pathfinder, points, tip, obstacles, config, constraints, smooth):
    """在盲端入口切开规划窗口，禁止 A* 和接缝平滑越过真实换向点。"""
    if not constraints:
        return points, None
    pieces = ([points] if tip is None else
              [points[:tip], points[tip - 1:tip + 1], points[tip + 1:]])
    # 两侧相邻的路线可能同时被挡。除最近段外，同样重规划所有净距不足的段。
    margin = float(config["navigation_scenarios"].get("trajectory_smoothing_margin_m", 0.0))
    gaps = [min(_minimum_distance_to_trajectory(part, c[:3]) - c[3]
                for c in constraints) if len(part) > 1 else math.inf for part in pieces]
    closest = int(np.argmin(gaps))
    for index, part in enumerate(pieces):
        if index != closest and gaps[index] > margin:
            continue
        route, _ = plan_around_obstacles(pathfinder, part, obstacles, config)
        if smooth and not np.array_equal(part, route):
            route = smooth_obstacle_detour(pathfinder, part, route, constraints, config)
        pieces[index] = route
    if tip is None:
        return pieces[0], None
    prefix, outbound, suffix = pieces
    # 去程和退行共用同一条经过净距检查的几何路径，但分开加减速。
    joined = np.vstack((prefix[:-1], outbound, outbound[-2::-1], suffix[1:]))
    start = len(prefix) + len(outbound) - 2
    return joined, (start, start + len(outbound) - 1)


def _plan_static_scenario_candidate(pathfinder, scenario, points, config,
                                    route_config, seed, generation_profile,
                                    original_frames=None, original_events=()):
    """为一个障碍物布局完成绕行、逐帧和长度预验收。"""
    candidate_config = vary_scenario_placement_candidate(
        _copy_route_config(route_config), scenario, seed)
    scenario_config = candidate_config["navigation_scenarios"]
    scenario_obstacles_data = scenario_obstacles(
        scenario, points, candidate_config, seed)
    original_points = np.asarray(points, dtype=np.float32)
    triggered_obstacles = [item for item in scenario_obstacles_data
                           if item.get("triggered")]
    tip = _reverse_tip(original_points, original_frames, original_events)
    motion_obstacle_constraints = [
        list(item["center"]) + [float(item["radius_m"])
            + float(config["navmesh"]["agent_width_m"]) / 2.0
            + float(scenario_config.get("safety_margin_m", 0.25))]
        for item in triggered_obstacles]
    clearance_attempts = 0
    while True:
        try:
            candidate_points, reverse_span = _plan_detour_sections(
                pathfinder, original_points, tip, scenario_obstacles_data, candidate_config,
                motion_obstacle_constraints, generation_profile == "rich")
        except RuntimeError as error:
            error.diagnostics = {
                **getattr(error, "diagnostics", {}),
                "scenario": scenario,
                "obstacles": [{key: item.get(key) for key in (
                    "center", "radius_m", "passage_classification",
                    "actual_passage_clear_width_m", "triggered")}
                    for item in scenario_obstacles_data],
            }
            raise
        try:
            reverse_events = []
            if original_frames is not None and np.array_equal(candidate_points, original_points):
                candidate_frames = original_frames
            else:
                candidate_frames = build_motion(
                    pathfinder, candidate_points, config, motion_obstacle_constraints,
                    reverse_span=reverse_span, reverse_events=reverse_events)
                if not frames_within_navmesh(pathfinder, candidate_frames):
                    raise RuntimeError("绕行轨迹的帧间连线离开 NavMesh，重新选择障碍布局")
        except RuntimeError as error:
            error.diagnostics = {
                "stage": "motion_generation",
                "smoothing_margin_m": float(scenario_config.get(
                    "trajectory_smoothing_margin_m", 0.0)),
                "obstacles": [{"center": item.get("center"),
                               "radius_m": item.get("radius_m")}
                              for item in triggered_obstacles],
            }
            raise
        if scenario == "narrow_passage_detour":
            try:
                _validate_narrow_passage_motion(
                    candidate_frames, scenario_obstacles_data, config)
            except RuntimeError as error:
                error.diagnostics = {
                    "stage": "narrow_passage_motion_validation",
                    "passage_classification": scenario_obstacles_data[0].get(
                        "passage_classification"),
                    "obstacles": [{"center": item.get("center"),
                                   "passage_clear_width_m": item.get(
                                       "actual_passage_clear_width_m")}
                                  for item in scenario_obstacles_data],
                }
                raise
        actual_positions = np.asarray([frame[0] for frame in candidate_frames],
                                      dtype=np.float64)
        insufficient = []
        for item in triggered_obstacles:
            minimum_distance = _minimum_distance_to_trajectory(
                actual_positions, item["center"])
            physical_clearance = (float(item["radius_m"])
                + float(config["navmesh"]["agent_width_m"]) / 2.0
                + float(scenario_config.get("safety_margin_m", 0.25)))
            item["actual_min_center_distance_m"] = minimum_distance
            item["required_physical_clearance_m"] = physical_clearance
            # 曲线的帧间弦可能略微切进安全圆。以实际线段为准，净距不足就增加规划余量。
            if minimum_distance < physical_clearance:
                insufficient.append(item)
        if not insufficient:
            break
        clearance_attempts += 1
        maximum_attempts = int(scenario_config.get("max_clearance_replans", 5))
        current_margin = float(scenario_config.get(
            "trajectory_smoothing_margin_m", 0.0))
        if clearance_attempts >= maximum_attempts:
            closest = min(insufficient, key=lambda item:
                          item["actual_min_center_distance_m"]
                          - item["required_physical_clearance_m"])
            error = RuntimeError(
                "rich 轨迹净距闭环重规划达到上限: "
                f"actual={closest['actual_min_center_distance_m']:.3f}m, "
                f"required={closest['required_physical_clearance_m']:.3f}m")
            error.diagnostics = {
                "stage": "trajectory_clearance",
                "clearance_replans": clearance_attempts,
                "smoothing_margin_m": current_margin,
                "obstacles": [{key: item.get(key) for key in (
                    "center", "radius_m", "actual_min_center_distance_m",
                    "required_physical_clearance_m")}
                    for item in insufficient],
            }
            raise error
        scenario_config["trajectory_smoothing_margin_m"] = current_margin + 0.15
    for item in triggered_obstacles:
        item["clearance_replan_attempts"] = clearance_attempts
    scenario_path = None
    if any(item.get("triggered") for item in scenario_obstacles_data):
        scenario_path = hs.ShortestPath()
        scenario_path.requested_start = candidate_points[0]
        scenario_path.requested_end = candidate_points[-1]
        if not pathfinder.find_path(scenario_path):
            raise RuntimeError("新增障碍绕行路线的端点之间无法得到 NavMesh 测地距离")
        scenario_camera_prior = load_camera_trajectory(config)
        if not route_within_camera_buffer(
                candidate_points, scenario_camera_prior,
                config["navigation"].get("camera_trajectory_buffer_m", 0.0)):
            raise RuntimeError("障碍物绕行路径离开 cameras.json 采集轨迹缓冲区")
    if generation_profile == "rich":
        scenario_length = float(np.linalg.norm(
            np.diff(np.asarray(candidate_points, dtype=np.float64), axis=0),
            axis=1).sum())
        minimum = float(config["motion"].get("min_generated_route_length_m", 50.0))
        maximum = float(config["motion"].get("max_generated_route_length_m", 100.0))
        actual_length = float(np.linalg.norm(np.diff(actual_positions, axis=0), axis=1).sum())
        if not (minimum <= scenario_length <= maximum and minimum <= actual_length <= maximum):
            raise RuntimeError("障碍场景调整后的 rich 路线长度超出配置范围")
    return candidate_points, scenario_obstacles_data, candidate_frames, scenario_path, reverse_events






def _render_prepared_visualizations(prepared_route, render_sim=None):
    """根据路线配置输出俯视图和可选的 Gaussian/NavMesh 叠加图。"""
    config = prepared_route.config
    output_dir = prepared_route.output_dir
    if (config["output"].get("trajectory_topdown", True)
            or config["output"].get("mesh_navmesh_overlay", True)):
        topdown_plots(
            prepared_route.pathfinder, prepared_route.points,
            prepared_route.frames, prepared_route.scene_dir, output_dir,
            config, prepared_route.island, prepared_route.obstacle,
            prepared_route.scenario_obstacles_data,
            navmesh_path=prepared_route.navmesh_path)
    if (config["output"].get("gaussian_navmesh_overlay", False)
            and not prepared_route.args.bake_only):
        if render_sim is None:
            raise RuntimeError(
                "Gaussian 正交分块俯视需要复用已注册 topdown_rgb 的 Simulator")
        import matplotlib
        matplotlib.use("Agg")
        world_bounds = np.asarray(prepared_route.pathfinder.get_bounds(),
                                  dtype=np.float64)
        islands = []
        for island_id in range(prepared_route.pathfinder.num_islands):
            triangles = np.asarray(
                prepared_route.pathfinder.build_navmesh_vertices(island_id)
            ).reshape(-1, 3, 3)
            if len(triangles):
                islands.append((island_id, triangles))
        topdown_rgb, topdown_extent = render_ground_sliced_gaussian_topdown(
            render_sim, islands, config, world_bounds)
        restore_state = hs.AgentState()
        restore_state.position = mn.Vector3(
            *prepared_route.frames[-1][0].tolist())
        restore_state.rotation = yaw_quaternion(prepared_route.frames[-1][1])
        render_sim.initialize_agent(0, restore_state)
        Image.fromarray(topdown_rgb).save(
            output_dir / "gaussian_topdown_raw.png")
        width = int(config["visualization"]["image_width_px"])
        height = int(config["visualization"]["image_height_px"])
        projected = [
            (idx, project_navmesh_world_to_topdown_pixels(
                tri, topdown_extent, width, height))
            for idx, tri in islands]
        save_gaussian_navmesh_overlay(
            topdown_rgb, projected,
            (-0.5, width - 0.5, -0.5, height - 0.5),
            output_dir / "gaussian_navmesh_topdown.png", config)


def _finish_prepared_route(prepared_route, render_sim=None):
    """复用已验收路线完成可视化、渲染、记录和最终清单写出。"""
    report = prepared_route.report
    report.pop("generation_phase", None)
    visual_started = time.perf_counter()
    _render_prepared_visualizations(prepared_route, render_sim=render_sim)
    report.setdefault("performance", {})["visualization_seconds"] = (
        time.perf_counter() - visual_started)
    render_started = time.perf_counter()
    render_and_record(RenderContext(
        args=prepared_route.args, config=prepared_route.config,
        scene_dir=prepared_route.scene_dir,
        navmesh_path=prepared_route.navmesh_path,
        output_dir=prepared_route.output_dir, frames=prepared_route.frames,
        obstacle=prepared_route.obstacle,
        scenario_obstacles_data=prepared_route.scenario_obstacles_data,
        stair_placement=prepared_route.stair_placement,
        trajectory_height=prepared_route.trajectory_height,
        trajectory_tags=prepared_route.trajectory_tags,
        path=prepared_route.path,
        motion_diagnostics=prepared_route.motion_diagnostics,
        report=report, render_sim=render_sim))
    performance = report.setdefault("performance", {})
    performance["render_and_record_seconds"] = time.perf_counter() - render_started
    performance["route_total_seconds"] = time.perf_counter() - prepared_route.started_at
    if prepared_route.config["output"].get("validation_json", True):
        (prepared_route.output_dir / "validation.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_json_atomic(
        prepared_route.output_dir / "manifest.json",
        build_route_manifest(prepared_route.output_dir,
                             prepared_route.config, report))
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def _run_route_impl(args, config, render_sim=None, render_enabled=True,
                    prepared_route=None, capture_prepared=False,
                    write_preflight=True):
    """执行单条路线的规划、可选渲染、产物写出和验证。"""
    if prepared_route is not None:
        return _finish_prepared_route(prepared_route, render_sim=render_sim)
    route_started = time.perf_counter()
    scene_started = time.perf_counter()
    scene = prepare_scene(args.scene_dir, config)
    scene_dir, stage_config = scene.directory, scene.stage
    stage_config_path = scene.stage_path
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    collision_mesh, navmesh_path = scene.collision_mesh, scene.navmesh
    report = {"config_file": str(args.config.resolve()), "scene_dir": str(scene_dir.resolve())}
    performance = report.setdefault("performance", {})
    performance["scene_setup_seconds"] = time.perf_counter() - scene_started

    nav = config["navmesh"]
    navmesh_started = time.perf_counter()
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
    performance["navmesh_load_or_bake_seconds"] = (
        time.perf_counter() - navmesh_started)
    planning_started = time.perf_counter()
    largest_island = int(np.argmax([pathfinder.island_area(i) for i in range(pathfinder.num_islands)]))
    generation_profile = config["motion"].get("generation_profile", "rich")
    motion_diagnostics = None
    scenario_config = config.get("navigation_scenarios", {})
    scenario = None
    if scenario_config.get("enabled", False):
        scenario_mode = scenario_config.get("mode", "weighted_random")
        if scenario_mode == "fixed":
            scenario = scenario_config.get("fixed_type")
        elif scenario_mode == "weighted_random":
            scenario = choose_scenario(scenario_config.get("weights"),
                                       config["navigation"]["seed"])
        else:
            raise ValueError("navigation_scenarios.mode 必须是 fixed 或 weighted_random")
    stair_placement = None
    if scenario == "stair_up_down":
        asset_directory = resolve_path(scenario_config.get(
            "stair_asset_directory",
            "/data/projects/agent/simready/sand3d/.scratch/stair_batch/glb"))
        parameters_csv = scenario_config.get("stair_parameters_csv")
        if parameters_csv:
            parameters_csv = resolve_path(parameters_csv)
        stair_assets = load_stair_assets(asset_directory, parameters_csv)
        selected_asset_id = scenario_config.get("stair_asset_id")
        if selected_asset_id:
            stair_assets = [asset for asset in stair_assets
                            if asset.asset_id == selected_asset_id]
        if not stair_assets:
            raise RuntimeError(f"楼梯目录没有可解析资产：{asset_directory}")
        stair_placement = prepare_stair_placement(
            pathfinder, scene_dir, stair_assets, nav, config["navigation"]["seed"], hs,
            scenario_config.get("stair_placement_attempts", 8),
            scenario_config.get("stair_placement_anchor"))
        navmesh_path = stair_placement.navmesh_path
        pathfinder = hs.PathFinder()
        if not pathfinder.load_nav_mesh(str(navmesh_path)):
            raise RuntimeError(f"楼梯 NavMesh 加载失败：{navmesh_path}")
        pathfinder.seed(config["navigation"]["seed"])
        largest_island = int(np.argmax([
            pathfinder.island_area(i) for i in range(pathfinder.num_islands)]))
        stair_route = build_stair_round_trip(
            pathfinder, stair_placement, config["motion"],
            scenario_config.get("stair_tread_center_max_depth_m", 0.5))
        points, frames = stair_route.route_points, stair_route.frames
        island = int(pathfinder.get_island(points[0].astype(np.float32)))
        path = hs.ShortestPath()
        path.requested_start, path.requested_end = points[0], points[-1]
        if not pathfinder.find_path(path):
            raise RuntimeError("楼梯 NavMesh 无法连通路线首尾")
        original_points, obstacle = points, None
        motion_diagnostics = {
            "generation_profile": generation_profile,
            "stair_tread_count": len(stair_placement.asset.tread_centers),
            "stair_tread_center_samples": stair_route.forced_tread_center_count,
            "stair_turnaround_frame": stair_route.turnaround_index,
            "stair_centerline_max_error_m": stair_route.centerline_max_error_m,
            "stair_round_trip_validated": True,
            "motion_events": [
                {"type": "stair_ascent", "start_frame": 0,
                 "end_frame": stair_route.turnaround_index},
                {"type": "stair_turnaround", "start_frame": stair_route.turnaround_index,
                 "end_frame": stair_route.turnaround_end_index},
                {"type": "stair_descent", "start_frame": stair_route.turnaround_end_index,
                 "end_frame": len(frames) - 1},
            ],
        }
    elif generation_profile == "rich":
        batch_index = int(config["generation"].get("batch_index", 0))
        batch_size = int(config["generation"].get("batch_size", 1))
        points, island, frames, motion_diagnostics = build_rich_motion(
            pathfinder, config, batch_index, batch_size, capture_goal=True,
            select_junctions=scenario != "edge_follow")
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
        constraints = None
        if obstacle and obstacle.get("triggered"):
            constraints = [[*obstacle["center"], obstacle["planning_clearance_radius_m"]]]
        frames = build_motion(pathfinder, points, config, constraints)
    scenario_obstacles_data = []
    route_config = _copy_route_config(config)
    scenario_config = route_config["navigation_scenarios"]
    if scenario_config.get("enabled", False):
        original_frames = frames
        mode = scenario_config.get("mode", "weighted_random")
        if scenario is not None:
            pass
        elif mode == "fixed":
            scenario = scenario_config.get("fixed_type")
            if scenario not in SCENARIO_TAGS:
                raise ValueError("navigation_scenarios.fixed_type 必须是支持的场景标签")
        elif mode == "weighted_random":
            scenario = choose_scenario(scenario_config.get("weights"),
                                       config["navigation"]["seed"])
        else:
            raise ValueError("navigation_scenarios.mode 必须是 fixed 或 weighted_random")
        scene_seed = int(config["navigation"]["seed"])
        reverse_events = []
        if scenario == "edge_follow":
            points, frames = build_edge_follow_motion(pathfinder, points, route_config)
            scenario_obstacles_data = []
        elif scenario == "stair_up_down":
            scenario_obstacles_data = [{
                "kind": "stair", "active": True,
                "asset_path": str(stair_placement.collision_mesh_path),
                "asset_id": stair_placement.asset.asset_id,
            }]
        else:
            placement_attempts = int(scenario_config.get("placement_attempts", 6))
            placement_error = None
            placement_diagnostics = []
            for placement_index in range(max(1, placement_attempts)):
                candidate_seed = scene_seed + placement_index * 104729
                try:
                    (points, scenario_obstacles_data, frames, scenario_path,
                     reverse_events) = _plan_static_scenario_candidate(
                        pathfinder, scenario, points, config, route_config,
                        candidate_seed,
                        generation_profile, original_frames,
                        (motion_diagnostics or {}).get("motion_events", []))
                    if scenario_path is not None:
                        path = scenario_path
                    placement_error = None
                    break
                except RuntimeError as error:
                    placement_error = error
                    cause = error.__cause__ or error.__context__
                    placement_diagnostics.append({
                        "candidate_index": placement_index,
                        "seed": candidate_seed,
                        "error": str(error),
                        "cause": ({"type": type(cause).__name__,
                                  "message": str(cause)} if cause else None),
                        "details": getattr(cause or error, "diagnostics", {}),
                    })
            if placement_error is not None:
                failure = RuntimeError(
                    "障碍物位置候选达到上限，仍未找到可行场景布局")
                failure.diagnostics = {
                    "stage": "placement_candidates",
                    "attempt_limit": max(1, placement_attempts),
                    "attempts": placement_diagnostics,
                }
                raise failure from placement_error
        if generation_profile == "rich":
            motion_diagnostics = dict(motion_diagnostics or {})
            motion_diagnostics["navigation_scenario_adjusted"] = frames is not original_frames
            motion_diagnostics["scenario_route_length_m"] = float(np.linalg.norm(
                np.diff(np.asarray(points, dtype=np.float64), axis=0), axis=1).sum())
            if frames is not original_frames:
                events = ([] if scenario == "edge_follow" else remap_motion_events(
                    original_frames, frames, motion_diagnostics.get("motion_events", [])))
                if reverse_events:
                    events = [event for event in events if event["type"] != "dead_end_reverse"]
                    events.extend(reverse_events)
                    events.sort(key=lambda event: event["start_frame"])
                motion_diagnostics["motion_events"] = events
                motion_diagnostics["action_types"] = [event["type"] for event in events]
    if not frames_within_navmesh(pathfinder, frames):
        raise RuntimeError("最终逐帧轨迹或帧间路径离开 NavMesh，拒绝写出")
    original_frame_count = len(frames)
    frames = prepend_scheduled_in_place_rotation(frames, config)
    if config.get("generation", {}).get("in_place_rotation_angles_deg"):
        motion_diagnostics = dict(motion_diagnostics or {})
        shift = len(frames) - original_frame_count
        for event in motion_diagnostics.get("motion_events", []):
            event["start_frame"] += shift
            event["end_frame"] += shift
        motion_diagnostics.setdefault("motion_events", []).insert(0, {
            "type": "in_place_rotation", "start_frame": 0, "end_frame": shift})
        if "stair_turnaround_frame" in motion_diagnostics:
            motion_diagnostics["stair_turnaround_frame"] += shift
        schedule = config["generation"]["in_place_rotation_angles_deg"]
        batch_index = int(config["generation"].get("batch_index", 0))
        motion_diagnostics["in_place_rotation_angle_deg"] = float(
            schedule[batch_index % len(schedule)])
    if motion_diagnostics and "actions" in motion_diagnostics:
        motion_diagnostics["actions"] = list(motion_diagnostics["motion_events"])
    # NavMesh 内部以脚底地面为路径锚点，导出的轨迹位姿使用机器人本体中心高度。
    trajectory_height = float(config["navigation"].get("camera_anchor_height_m", 0.0))
    if trajectory_height:
        height_offset = np.array([0.0, trajectory_height, 0.0], dtype=np.float64)
        frames = [(np.asarray(position, dtype=np.float64) + height_offset,
                   yaw, timestamp) for position, yaw, timestamp in frames]
    trajectory_tags = classify_trajectory_tags(
        frames, (motion_diagnostics or {}).get("motion_events"),
        config["navmesh"].get("elevation_change_threshold_m", 0.15))
    scenario_tag = (narrow_passage_result_tag(scenario_obstacles_data)
                    if scenario == "narrow_passage_detour" and scenario_obstacles_data
                    else scenario)
    scenario_tag_applied = scenario in ("edge_follow", "stair_up_down") or any(
        item.get("triggered") for item in scenario_obstacles_data)
    if scenario == "narrow_passage_detour" and scenario_obstacles_data:
        scenario_tag_applied = True
    trajectory_tags = merge_scenario_tag(trajectory_tags, scenario_tag,
                                         scenario_tag_applied)
    if generation_profile == "rich" and scenario != "stair_up_down":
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
        if scenario == "stair_up_down":
            endpoint_distance = float(path.geodesic_distance)
            traversal_distance = float(np.linalg.norm(
                np.diff(np.asarray([f[0] for f in frames]), axis=0), axis=1).sum())
            path.geodesic_distance = traversal_distance
            motion_diagnostics["endpoint_geodesic_distance_m"] = endpoint_distance
            motion_diagnostics["cumulative_distance_m"] = traversal_distance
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
    if (scenario not in (None, "stair_up_down") and camera_prior is not None
            and not camera_buffer_ok):
        raise RuntimeError("最终导航场景轨迹超出采集轨迹缓冲范围")
    if scenario != "stair_up_down" and not route_within_camera_buffer(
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
        "stair": ({
            "asset_id": stair_placement.asset.asset_id,
            "asset_path": str(stair_placement.asset.asset_path),
            "up_axis": stair_placement.asset.up_axis,
            "step_count": len(stair_placement.asset.tread_centers),
            "step_rise_m": stair_placement.asset.step_rise_m,
            "width_m": stair_placement.asset.width_m,
            "tread_depth_m": stair_placement.asset.tread_depth_m,
            "vertical_scale": stair_placement.asset.vertical_scale,
            "transform": stair_placement.transform,
            "navmesh_path": str(stair_placement.navmesh_path),
            "navmesh_cache_key": stair_placement.cache_key,
        } if stair_placement else None),
    } if scenario else None
    report["motion_generation"] = motion_diagnostics or {}
    report["motion_generation"].setdefault("generation_profile", generation_profile)
    report["motion_generation"]["cumulative_distance_m"] = float(np.linalg.norm(
        np.diff(np.asarray([frame[0] for frame in frames]), axis=0), axis=1).sum())
    report["tags"] = trajectory_tags
    report["motion_generation"]["smoothness"] = motion_smoothness(
        frames, float(config["motion"]["fps"]))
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
    preparation_file = scene_dir / "preparation.json"
    report = build_final_report(report, config, preparation_file,
                                hs.__version__, hs.cuda_enabled)
    performance = report.setdefault("performance", {})
    performance["route_preparation_seconds"] = (
        time.perf_counter() - planning_started)
    performance["route_total_seconds"] = time.perf_counter() - route_started
    prepared = PreparedRoute(
        args=args, config=config, scene_dir=scene_dir,
        navmesh_path=navmesh_path, pathfinder=pathfinder, island=island,
        output_dir=output_dir, points=points, frames=frames,
        obstacle=obstacle, scenario_obstacles_data=scenario_obstacles_data,
        trajectory_height=trajectory_height, trajectory_tags=trajectory_tags,
        path=path, motion_diagnostics=motion_diagnostics, report=report,
        started_at=route_started, stair_placement=stair_placement)
    if not render_enabled:
        if write_preflight:
            report["generation_phase"] = "preflight"
            (output_dir / "preflight.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        if capture_prepared:
            return report, prepared
        return report
    return _finish_prepared_route(prepared, render_sim=render_sim)


def run_route(request: RouteRequest, config, simulator=None,
              render_enabled=True, prepared_route=None,
              capture_prepared=False, write_preflight=True) -> GenerationResult:
    """用不可变请求执行单路线，并返回写出路径及诊断报告。"""
    result = _run_route_impl(
        request, config, render_sim=simulator, render_enabled=render_enabled,
        prepared_route=prepared_route, capture_prepared=capture_prepared,
        write_preflight=write_preflight)
    if capture_prepared:
        report, prepared = result
    else:
        report, prepared = result, None
    return GenerationResult(output_dir=request.output, report=report,
                            prepared_route=prepared)


def run_one(args, config, render_sim=None, render_enabled=True,
            prepared_route=None, capture_prepared=False,
            write_preflight=True):
    """适配旧命令对象与原有无返回值的单路线入口。"""
    result = run_route(
        RouteRequest.from_namespace(args), config, simulator=render_sim,
        render_enabled=render_enabled, prepared_route=prepared_route,
        capture_prepared=capture_prepared, write_preflight=write_preflight)
    return result if capture_prepared else None
