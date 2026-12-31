"""复用既有的场景、差速规划、RGB 录制和清单格式批量生成道路遵从任务。"""
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.config import load_config, resolve_path
from src.navigation.camera_prior import load_camera_trajectory
from src.navigation.motion_primitives import classify_trajectory_tags
from src.recording.manifest import build_route_manifest, config_digest, write_json_atomic
from src.simulation.navmesh import bake_scene_navmesh, navmesh_cache_settings
from src.simulation.scene import prepare_scene
from src.vln.boundaries import obstacle_mask
from src.vln.roads import RoadGrid, find_sites
from src.vln.routes import plan_groups


def read_config(path):
    """复用项目通用校验，额外要求启用采集先验、原始视频与位姿记录。"""
    config = load_config(Path(path))
    settings = config.get("road_vln")
    if not isinstance(settings, dict):
        raise ValueError("请使用包含 road_vln 的道路遵从配置")
    name = settings.get("scene_group")
    if not isinstance(name, str) or not name.strip() or Path(name).name != name or name == "..":
        raise ValueError("请提供有效的场景组名")
    for key, lo, hi in (("junction_reach_m", 5, 12), ("road_length_m", 8, 30)):
        value = settings.get(key)
        if type(value) not in (int, float) or not lo <= value <= hi:
            raise ValueError(f"{key} 需在 {lo} 至 {hi} 米之间")
    for key in ("junction_count", "corridor_count"):
        if type(settings.get(key)) is not int or settings[key] < 0:
            raise ValueError(f"{key} 必须为非负整数")
    if not settings["junction_count"] + settings["corridor_count"]:
        raise ValueError("至少选择一个道路地点")
    nav = config["navigation"]
    if nav["start"] is not None or nav["goal"] is not None:
        raise ValueError("道路遵从从连通岛自动选择成组路线，起终点应留空")
    if type(nav["sample_attempts"]) is not int:
        raise ValueError("道路候选尝试次数必须为整数")
    if not nav.get("use_camera_trajectory_prior") or not nav.get("camera_trajectory_file"):
        raise ValueError("道路遵从需要真实采集轨迹")
    for value in (nav.get("camera_trajectory_buffer_m"), settings.get("max_camera_3d_m")):
        if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
            raise ValueError("采集距离上限必须为有限正数")
    if config["motion"]["model"] != "differential_drive":
        raise ValueError("道路遵从首版仅支持差速底盘")
    if config["motion"]["fps"] not in (10, 30):
        raise ValueError("道路遵从首版支持 10 或 30 帧/秒")
    if not all(config["output"].get(k) for k in ("video", "poses_json")):
        raise ValueError("请同时启用视频和相机位姿输出")
    if config["output"].get("mcap", False):
        raise ValueError("道路遵从首版仅录制 RGB 和位姿，请关闭 MCAP")
    return config


def for_scene(config, source):
    """从场景目录派生配置，分离的 Y-up 资产和相机目录共用一个采集地点。"""
    source = Path(source)
    if not source.name or source.name == "..":
        raise ValueError("请指定具体场景目录")
    current = deepcopy(config)
    current["scene"]["directory"] = str(source)
    camera = "cameras.json"
    coords = resolve_path(source) / "coordinate_system.json"
    if coords.is_file():
        camera = json.loads(coords.read_text(encoding="utf-8")).get("camera_file", camera)
    if not isinstance(camera, str) or not camera.strip():
        raise ValueError("请在坐标说明中提供有效的采集轨迹路径")
    current["navigation"]["camera_trajectory_file"] = str(source / camera)
    current["road_vln"]["scene_group"] = source.name
    return current


def _resolve_asset(source, reference):
    """解析相对路径和迁移前的绝对路径，禁止误用未转换的 Z-up 同类文件。"""
    resource = Path(reference)
    candidates = [source / resource.name, source.with_name(source.name + "_habitat") / resource.name]
    if resource.is_absolute():
        candidates.append(resource)
    else:
        candidates.insert(0, source / resource)
    for asset in candidates:
        if asset.is_file():
            return asset
    raise FileNotFoundError(f"场景 {source.name} 缺少 Y-up 资产 {resource.name}")


def _stage(config, directory):
    """将场景引用解析到隔离目录，按碰撞资产版本与底盘参数缓存烘焙结果。"""
    source = resolve_path(config["scene"]["directory"])
    coords = source / "coordinate_system.json"
    if coords.exists():
        spec = json.loads(coords.read_text(encoding="utf-8"))
        if spec.get("habitat") != "Y-up" or spec.get("source", "Z-up") != "Z-up":
            raise ValueError("需要 Habitat Y-up 网格与原始 Z-up 相机轨迹，请先转换")
    stage_path = source / "wanda.stage_config.json"
    if not stage_path.is_file():
        choices = list(source.glob("*.stage_config.json"))
        if len(choices) != 1:
            raise ValueError(f"{source.name} 缺少唯一的舞台配置文件")
        stage_path = choices[0]
    stage = json.loads(stage_path.read_text(encoding="utf-8"))
    if stage.get("up", [0, 1, 0]) != [0, 1, 0]:
        raise ValueError("请先将场景转为 Habitat Y-up")
    if stage.get("units_to_meters", 1) != 1 or stage.get("front", [0, 0, -1]) != [0, 0, -1]:
        raise ValueError("请将场景转换为以米为单位、前方为负 Z 的 Habitat 坐标")
    if any(not isinstance(stage.get(k), str) or not stage[k] for k in ("collision_asset", "render_asset")):
        raise ValueError("舞台必须同时声明碰撞与高斯资产")
    version = {"navmesh": navmesh_cache_settings(config["navmesh"])}
    for key in ("collision_asset", "render_asset"):
        asset = _resolve_asset(source, stage[key])
        stat = asset.stat()
        stage[key] = str(asset.resolve())
        version[key] = [asset.name, stat.st_size, stat.st_mtime_ns]
    write_json_atomic(directory / "wanda.stage_config.json", stage)
    scene = prepare_scene(directory, config)
    tag = directory / "source.json"
    if not (scene.navmesh.is_file() and tag.is_file()
            and json.loads(tag.read_text()) == version):
        bake_scene_navmesh(directory, config["navmesh"])
        write_json_atomic(tag, version)
    return scene, version


def _summary(output, config, version, groups, candidates, rejected, island):
    """报告真实接受地点数和不足项，没有可复核的成组路线时拒绝录制。"""
    entries = []
    for group in groups:
        for demo in group:
            entries.append({"route": f"route_{len(entries):04d}", "task": demo.task,
                            "checks": demo.checks, "frames": len(demo.frames)})
    plan = {"scene_group": config["road_vln"]["scene_group"], "version": version, "island": island,
            "candidates": {k: len(v) for k, v in candidates.items()}, "routes": entries}
    plan["sites"] = {}
    for kind in ("junction", "corridor"):
        count = len({row["task"]["site_id"] for row in entries if row["task"]["type"] == kind})
        target = config["road_vln"][kind + "_count"]
        plan["sites"][kind] = {"requested": target, "accepted": count}
        if count < target:
            print(f"{kind} 只找到 {count}/{target} 个合格地点，保留已通过的完整对照组")
    write_json_atomic(output / "plan.json", plan)
    with (output / "rejected.jsonl").open("w", encoding="utf-8") as stream:
        for row in rejected:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    if not entries:
        raise RuntimeError("没有合格的道路对照组，详见 plan.json 和 rejected.jsonl")
    print(f"几何检查通过，共 {len(entries)} 条路线、{len(groups)} 组同起点对照")


def _attach_boundaries(config, grid, scene, island):
    """仅为确有道路候选的岛读取离地障碍，避免在每个小岛重复扫描整幅碰撞网格。"""
    cache = scene.directory / f"boundaries-v1-{island}.npy"
    if cache.is_file() and cache.stat().st_mtime_ns >= scene.navmesh.stat().st_mtime_ns:
        mask = np.load(cache, allow_pickle=False)
    else:
        mask = obstacle_mask(grid, scene.collision_mesh)
        temp = cache.with_suffix(".tmp.npy")
        np.save(temp, mask)
        temp.replace(cache)
    grid.attach_obstacles(mask, navmesh_cache_settings(config["navmesh"])["agent_radius_m"])


def _select_sites(config, grid, pathfinder, island, prior, scene):
    """仅补查不足类别的短路段，保留已选长路线、底盘和采集距离上限。"""
    options = config["road_vln"]
    limit = config["navigation"]["camera_trajectory_buffer_m"]
    reach, length = options["junction_reach_m"], options["road_length_m"]
    sites = {"junction": [], "corridor": []}
    groups, rejected = [], []
    budget = config["navigation"]["sample_attempts"]
    for radius, distance in ((reach, length), (max(5., reach-1.), max(8., length-2.))):
        missing = [kind for kind in sites if len(sites[kind]) < budget and
                   len({g[0].task["site_id"] for g in groups if g[0].task["type"] == kind})
                   < options[kind + "_count"]]
        if not missing:
            break
        new = find_sites(grid, prior["tree"], limit, radius, distance, kinds=missing)
        if not any(new.values()):
            continue
        if grid.obstacles is None:
            _attach_boundaries(config, grid, scene, island)
        for kind, candidates in new.items():
            room = max(0, budget - len(sites[kind]))
            sites[kind].extend(candidates)
            new[kind] = candidates[:room]
        groups, invalid = plan_groups(grid, new, pathfinder, island, config, prior, previous=groups)
        rejected.extend(invalid)
    return sites, groups, rejected


def prepare(config, output):
    """复用独立导航面进行纯几何筛选，无需读取 RGB 或启动 GPU 渲染器。"""
    import habitat_sim as hs

    output.mkdir(parents=True, exist_ok=True)
    settings_file = output / "effective_config.json"
    if settings_file.is_file():
        if json.loads(settings_file.read_text(encoding="utf-8")) != config:
            raise ValueError("目标目录已有其他配置，请使用不同输出目录")
    elif any(output.glob("route_*")):
        raise ValueError("目标目录已有未经确认的录制，请使用不同输出目录")
    write_json_atomic(settings_file, config)
    scene, version = _stage(config, output / ".scene")
    prior = load_camera_trajectory(config)
    pathfinder = hs.PathFinder()
    if not pathfinder.load_nav_mesh(str(scene.navmesh)) or not pathfinder.num_islands:
        raise RuntimeError("无法读取有效导航面")
    island, grid, sites, groups, rejected = _choose_island(pathfinder, prior, config, scene)
    _summary(output, config, version, groups, sites, rejected, island)
    return scene, version, grid, prior, [d for group in groups for d in group]


def _choose_island(pathfinder, prior, config, scene):
    """大岛缺少采集覆盖时继续查找，不将不同高度、不同连通岛的分支拼在一起。"""
    best, score = None, -1
    options = config["road_vln"]
    requested = options["junction_count"] + options["corridor_count"]
    for island in sorted(range(pathfinder.num_islands), key=pathfinder.island_area, reverse=True):
        if best is not None and pathfinder.island_area(island) < 16:
            break
        grid = RoadGrid(pathfinder.build_navmesh_vertices(island))
        sites, groups, rejected = _select_sites(config, grid, pathfinder, island, prior, scene)
        count = len({group[0].task["site_id"] for group in groups})
        if count > score:
            score, best = count, (island, grid, sites, groups, rejected)
        if count == requested:
            break
    return best


def _record(demo, folder, config, scene, simulator, signature):
    """本体中心和相机分别沿用项目的两个高度约定，保留完整视频与位姿。"""
    from src.generation.render import RenderContext, render_and_record

    folder.mkdir(parents=True, exist_ok=True)
    height = config["navigation"]["camera_anchor_height_m"]
    frames = [(position + [0, height, 0], yaw, t) for position, yaw, t in demo.frames]
    tags = classify_trajectory_tags(frames) + ["road_follow", "road_" + demo.task["choice"]]
    report = dict(demo.checks, tags=tags, signature=signature)
    render_and_record(RenderContext(
        args=SimpleNamespace(bake_only=False), config=config, scene_dir=scene.directory,
        navmesh_path=scene.navmesh, output_dir=folder, frames=frames,
        obstacle=None, scenario_obstacles_data=[], trajectory_height=height,
        trajectory_tags=tags, path=SimpleNamespace(geodesic_distance=demo.checks["length_m"]),
        motion_diagnostics={}, report=report, render_sim=simulator))
    np.save(folder / "trajectory.npy", np.asarray([f[0] for f in frames]))
    np.save(folder / "path.npy", demo.path)
    write_json_atomic(folder / "trajectory_tags.json", {"tags": tags})
    write_json_atomic(folder / "validation.json", report)
    write_json_atomic(folder / "manifest.json", build_route_manifest(folder, config, report))


def record(config, output, scene, version, demos):
    """共享单个高斯场景实例；只在完整录制与同配置同轨迹同时满足时断点续用。"""
    import habitat_sim as hs
    import magnum as mn
    from src.simulation.sensors import build_navigation_sensors

    expected = {f"route_{i:04d}" for i in range(len(demos))}
    if any(p.name not in expected for p in output.glob("route_*")):
        raise ValueError("目标目录包含本次未选中的旧路线，请使用新目录")
    todo = []
    for i, demo in enumerate(demos):
        folder = output / f"route_{i:04d}"
        motion = np.array([[*xyz, yaw, t] for xyz, yaw, t in demo.frames])
        signature = config_digest({"config": config, "scene": version, "task": demo.task,
                                   "frames": hashlib.sha256(motion.tobytes()).hexdigest()})
        manifest = folder / "manifest.json"
        report = folder / "validation.json"
        if manifest.is_file() and report.is_file():
            existing = json.loads(report.read_text(encoding="utf-8"))
            if existing.get("signature") != signature:
                raise ValueError(f"{folder} 已存在其他路线，请指定新的输出目录")
            artifacts = json.loads(manifest.read_text(encoding="utf-8"))["artifacts"]
            required = {"trajectory.npy", "navigation_poses.json", "navigation_rgb.mp4"}
            if (required <= {f["path"] for f in artifacts} and all((folder / f["path"]).is_file() and
                   (folder / f["path"]).stat().st_size == f["size_bytes"]
                   for f in artifacts)):
                # 录像未变时也要同步本轮以网格复核的指标，保留原有渲染性能记录。
                if any(existing.get(k) != value for k, value in demo.checks.items()):
                    existing.update(demo.checks)
                    write_json_atomic(report, existing)
                    write_json_atomic(manifest, build_route_manifest(folder, config, existing))
                continue
        todo.append((folder, demo, signature))
    if not todo:
        return
    setup = hs.SimulatorConfiguration()
    setup.scene_id = str(scene.stage_path.resolve())
    setup.enable_physics = False
    setup.load_semantic_mesh = False
    agent = hs.agent.AgentConfiguration()
    agent.sensor_specifications = build_navigation_sensors(
        config, hs, mn, include_depth=False,
        anchor_height=config["navigation"]["camera_anchor_height_m"])
    print(f"加载高斯场景，待录制 {len(todo)} 条")
    with hs.Simulator(hs.Configuration(setup, [agent])) as sim:
        for folder, demo, signature in todo:
            print(f"正在录制 {folder.name}，{len(demo.frames)} 帧", flush=True)
            _record(demo, folder, config, scene, sim, signature)
