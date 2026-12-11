# 中文说明：管理多路线批次、预检与渲染阶段，以及结构化失败汇总。
"""管理多路线批次、续跑判定和失败汇总。"""

import copy
import json
import time
import traceback
from contextlib import nullcontext

import habitat_sim as hs
import magnum as mn

from src.simulation.sensors import build_navigation_sensors

from src.config import resolve_path
from src.config.snapshot import effective_config_text
from src.generation.types import BatchOptions, RouteRequest
from src.generation.resume import is_route_complete, load_route_report
from src.generation.workflow import run_one
from src.recording.manifest import write_batch_manifest
from src.simulation.navmesh import (bake_scene_navmesh, navmesh_cache_matches,
                                    navmesh_cache_settings)
from src.simulation.session import SimulatorSession
from src.simulation.scene import prepare_scene


def _failure_diagnostics(error):
    """合并异常携带的结构化诊断和因果异常链，便于定位失败阶段。"""
    diagnostics = getattr(error, "diagnostics", None)
    causes = []
    current = error.__cause__ or error.__context__
    while current is not None:
        causes.append({"type": type(current).__name__, "message": str(current)})
        current = current.__cause__ or current.__context__
    result = {"causes": causes}
    if diagnostics is not None:
        result["details"] = diagnostics
    return result


def run_batch(args, config):
    """按种子执行批次，复用可完成路线并汇总失败结果。"""
    batch_started = time.perf_counter()
    if not isinstance(args, BatchOptions):
        args = BatchOptions.from_namespace(args)
    count = args.count if args.count is not None else config['generation']['trajectory_count']
    if args.single:
        count = 1
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError('generation.trajectory_count 必须为正整数')
    failures = []
    preflight_enabled = bool(config.get("generation", {}).get(
        "preflight_before_render", True))
    scene_dir = args.scene_dir or resolve_path(config['scene']['directory'])
    navmesh_started = time.perf_counter()
    navmesh_path = scene_dir / 'wanda.navmesh'
    navmesh_meta = scene_dir / 'wanda.navmesh.settings.json'
    nav = config['navmesh']
    requested_navmesh = navmesh_cache_settings(nav)
    cached_navmesh = {}
    if navmesh_meta.is_file():
        try:
            cached_navmesh = json.loads(navmesh_meta.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            cached_navmesh = {}
    needs_bake = (not navmesh_path.is_file()
                  or not navmesh_cache_matches(cached_navmesh, requested_navmesh))
    if needs_bake:
        bake_scene_navmesh(scene_dir, nav)
    navmesh_seconds = time.perf_counter() - navmesh_started
    pending = []
    route_dirs = []
    for index in range(count):
        current = copy.deepcopy(config)
        current['navigation']['seed'] += index
        current['generation']['batch_seed'] = int(config['navigation']['seed'])
        current['generation']['batch_size'] = int(count)
        current['generation']['batch_index'] = int(index)
        run_args = RouteRequest(
            config=args.config, scene_dir=args.scene_dir,
            output=args.output / f'route_{index:04d}',
            skip_bake=True, bake_only=args.bake_only)
        route_dirs.append(run_args.output)
        # 批次使用同一份已验证 NavMesh；外部预先烘焙可避免反复初始化模拟器。
        run_args.output.mkdir(parents=True, exist_ok=True)
        report = load_route_report(run_args.output)
        if (not args.force and not (run_args.output / 'failure.json').exists()
                and is_route_complete(run_args.output, report, current)):
            print(f'[{index + 1}/{count}] skip completed {run_args.output}', flush=True)
            continue
        (run_args.output / 'manifest.json').unlink(missing_ok=True)
        # 每条结果保存实际生效配置，便于复现实验及查看可视化参数。
        (run_args.output / 'effective_config.yaml').write_text(
            effective_config_text(args.config, current), encoding='utf-8')
        pending.append((index, run_args, current))
    args.output.mkdir(parents=True, exist_ok=True)
    prepared = []
    planning_seconds = 0.0
    for index, run_args, current in pending:
        print(f'[{index + 1}/{count}] plan {run_args.output}', flush=True)
        phase = "preflight" if preflight_enabled else "render"
        planning_started = time.perf_counter()
        try:
            result = run_one(
                run_args, current, render_enabled=False,
                capture_prepared=True, write_preflight=preflight_enabled)
            planning_seconds += time.perf_counter() - planning_started
            prepared.append((index, run_args, current, result))
        except Exception as error:
            planning_seconds += time.perf_counter() - planning_started
            failure = {'trajectory_index': index, 'output': str(run_args.output),
                       'phase': phase, 'error': repr(error),
                       'diagnostics': _failure_diagnostics(error),
                       'traceback': traceback.format_exc()}
            failures.append(failure)
            (run_args.output / 'failure.json').write_text(
                json.dumps(failure, ensure_ascii=False, indent=2), encoding='utf-8')
            print(f'[{index + 1}/{count}] FAILED: {error}', flush=True)

    simulator_seconds = 0.0
    finalization_seconds = 0.0
    rendered_count = 0
    simulator_context = nullcontext(None)
    scenario_config = config.get("navigation_scenarios", {})
    scenario_weights = scenario_config.get("weights", {})
    route_specific_scene = (
        scenario_config.get("enabled", False)
        and (scenario_config.get("fixed_type") == "stair_up_down"
             or (scenario_config.get("mode") == "weighted_random"
                 and float(scenario_weights.get("stair_up_down", 0.0)) > 0)))
    if prepared and not args.bake_only and not route_specific_scene:
        scene_resources = prepare_scene(scene_dir, config)
        sim_config = hs.SimulatorConfiguration()
        sim_config.scene_id = str(scene_resources.stage_path.resolve())
        sim_config.enable_physics = False
        sim_config.load_semantic_mesh = False
        agent = hs.agent.AgentConfiguration()
        agent.sensor_specifications = build_navigation_sensors(
            config, hs, mn, include_depth=config['output'].get('mcap', False),
            anchor_height=float(config['navigation'].get(
                'camera_anchor_height_m', 0.0)),
            include_topdown=(config['output'].get('gaussian_navmesh_overlay', False)
                             and not args.bake_only), scene_dir=scene_dir)
        simulator_started = time.perf_counter()
        simulator_context = SimulatorSession(
            factory=lambda: hs.Simulator(hs.Configuration(sim_config, [agent])))
        simulator_seconds = time.perf_counter() - simulator_started

    with simulator_context as sim:
        for index, run_args, current, result in prepared:
            phase = "render"
            try:
                route_performance = result.report.setdefault("performance", {})
                route_performance.update({
                    "batch_navmesh_cache_or_bake_seconds": navmesh_seconds,
                    "batch_route_planning_seconds": planning_seconds,
                    "batch_simulator_initialization_seconds": simulator_seconds,
                })
                render_started = time.perf_counter()
                run_one(run_args, current, render_sim=sim,
                        render_enabled=True,
                        prepared_route=result.prepared_route)
                finalization_seconds += time.perf_counter() - render_started
                if not args.bake_only:
                    rendered_count += 1
                (run_args.output / 'failure.json').unlink(missing_ok=True)
            except Exception as error:
                finalization_seconds += time.perf_counter() - render_started
                manifest_path = run_args.output / 'manifest.json'
                if manifest_path.exists():
                    manifest_path.unlink()
                failure = {'trajectory_index': index, 'output': str(run_args.output),
                           'phase': phase, 'error': repr(error),
                           'diagnostics': _failure_diagnostics(error),
                           'traceback': traceback.format_exc()}
                failures.append(failure)
                (run_args.output / 'failure.json').write_text(
                    json.dumps(failure, ensure_ascii=False, indent=2), encoding='utf-8')
                print(f'[{index + 1}/{count}] FAILED: {error}', flush=True)
    write_batch_manifest(args.output, route_dirs)
    batch_performance = {
        "navmesh_cache_or_bake_seconds": navmesh_seconds,
        "route_planning_seconds": planning_seconds,
        "simulator_initialization_seconds": simulator_seconds,
        "route_finalization_seconds": finalization_seconds,
        "total_seconds": time.perf_counter() - batch_started,
        "planned_route_count": len(prepared),
        "rendered_route_count": rendered_count,
    }
    (args.output / 'batch_performance.json').write_text(
        json.dumps(batch_performance, ensure_ascii=False, indent=2),
        encoding='utf-8')
    if failures:
        (args.output / 'failures.json').write_text(
            json.dumps(failures, ensure_ascii=False, indent=2), encoding='utf-8')
        raise RuntimeError(f'{len(failures)} / {count} 条路线失败，详见 {args.output / "failures.json"}')
    (args.output / 'failures.json').unlink(missing_ok=True)
