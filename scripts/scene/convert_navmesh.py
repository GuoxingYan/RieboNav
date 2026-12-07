#!/usr/bin/env python3
# 中文说明：在 Habitat NavMesh 与 Blender 可编辑三角网格之间导出和重新烘焙。
"""导出 Habitat NavMesh 三角面，或将编辑后的碰撞网格重新烘焙为 NavMesh。"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np


def write_obj(path, islands):
    """将各连通岛写为 OBJ 对象，保持 Habitat Y-up 世界坐标。"""
    all_vertices = []
    all_faces = []
    all_island_ids = []
    vertex_lookup = {}
    for island_id, triangles in islands:
        island_faces = []
        for triangle in np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3):
            face = []
            for vertex in triangle:
                key = tuple(vertex.tolist())
                if key not in vertex_lookup:
                    vertex_lookup[key] = len(all_vertices) + 1
                    all_vertices.append(vertex)
                face.append(vertex_lookup[key])
            island_faces.append(face)
        all_faces.append(island_faces)
        all_island_ids.append(island_id)
    with path.open("w", encoding="utf-8") as stream:
        stream.write("# Habitat Y-up coordinates; one object per connected island\n")
        for vertex in all_vertices:
            stream.write("v {:.9g} {:.9g} {:.9g}\n".format(*vertex))
        for island_id, faces in zip(all_island_ids, all_faces):
            stream.write(f"o navmesh_island_{island_id}\n")
            for face in faces:
                stream.write("f {} {} {}\n".format(*face))


def export_navmesh(navmesh_path, output_path, file_format):
    """从 Habitat NavMesh 提取各岛三角面并输出 OBJ 或 PLY。"""
    try:
        import habitat_sim as hs
    except ImportError as error:
        raise RuntimeError("导出需要在安装 habitat_sim 的 cloudrobo-habitat-gs 环境运行") from error
    pathfinder = hs.PathFinder()
    if not pathfinder.load_nav_mesh(str(navmesh_path)):
        raise RuntimeError(f"无法加载 NavMesh: {navmesh_path}")
    islands = [(index, np.asarray(pathfinder.build_navmesh_vertices(index)).reshape(-1, 3, 3))
               for index in range(pathfinder.num_islands)]
    islands = [(index, triangles) for index, triangles in islands if len(triangles)]
    if file_format == "obj":
        write_obj(output_path, islands)
    else:
        try:
            import trimesh
        except ImportError as error:
            raise RuntimeError("PLY 导出需要 trimesh；请改用 --format obj 或安装 trimesh") from error
        meshes = []
        for island_id, triangles in islands:
            mesh = trimesh.Trimesh(vertices=triangles.reshape(-1, 3),
                                   faces=np.arange(len(triangles) * 3).reshape(-1, 3),
                                   process=False)
            mesh.metadata["name"] = f"navmesh_island_{island_id}"
            meshes.append(mesh)
        trimesh.Scene(meshes).export(str(output_path))
    print(f"已导出 {len(islands)} 个连通岛至 {output_path}（Habitat Y-up）")


def _navmesh_settings(config_path):
    """从项目 YAML 配置构造与主流程一致的 Recast 参数。"""
    try:
        import habitat_sim as hs
        import yaml
    except ImportError as error:
        raise RuntimeError("烘焙需要 habitat_sim 与 PyYAML，请使用项目 Habitat-GS 环境") from error
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    nav = config["navmesh"]
    settings = hs.NavMeshSettings()
    settings.set_defaults()
    settings.cell_size, settings.cell_height = nav["cell_size_m"], nav["cell_height_m"]
    settings.agent_height = nav["agent_height_m"]
    settings.agent_radius = nav["agent_width_m"] / 2 + nav.get("obstacle_clearance_m", 0.0)
    settings.agent_max_climb, settings.agent_max_slope = nav["max_climb_m"], nav["max_slope_deg"]
    if nav.get("edge_max_error_m", 0) > 0:
        settings.edge_max_error = nav["edge_max_error_m"]
    return hs, settings


def bake_mesh(mesh_path, stage_config, output_path, config_path):
    """将编辑后的网格作为碰撞资产加载并烘焙到新的 NavMesh 文件。"""
    if output_path.resolve() == mesh_path.resolve():
        raise ValueError("NavMesh 输出路径不能覆盖输入网格")
    hs, settings = _navmesh_settings(config_path)
    stage = json.loads(stage_config.read_text(encoding="utf-8"))
    stage["collision_asset"] = str(mesh_path.resolve())
    stage["render_asset"] = str(mesh_path.resolve())
    simulator_config = hs.SimulatorConfiguration()
    with tempfile.TemporaryDirectory(prefix="cloudrobo-navmesh-") as temporary_directory:
        temporary_stage = Path(temporary_directory) / stage_config.name
        temporary_stage.write_text(json.dumps(stage), encoding="utf-8")
        simulator_config.scene_id = str(temporary_stage)
        simulator_config.create_renderer = False
        simulator_config.load_semantic_mesh = False
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with hs.Simulator(hs.Configuration(simulator_config, [hs.agent.AgentConfiguration()])) as simulator:
            if not simulator.recompute_navmesh(simulator.pathfinder, settings):
                raise RuntimeError("Habitat-Sim 无法从编辑后的网格烘焙 NavMesh")
            simulator.pathfinder.save_nav_mesh(str(output_path))
    print(f"已烘焙 NavMesh: {output_path}")


def main():
    """解析 export/bake 子命令并执行单向转换。"""
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="将 .navmesh 导出为 Blender 可编辑网格")
    export.add_argument("navmesh", type=Path)
    export.add_argument("output", type=Path)
    export.add_argument("--format", choices=("obj", "ply"), default="obj")
    bake = commands.add_parser("bake", help="从编辑后的碰撞网格重新烘焙 .navmesh")
    bake.add_argument("mesh", type=Path, help="OBJ/PLY 碰撞 mesh；Habitat 可读取的资产格式")
    bake.add_argument("output", type=Path, help="新 NavMesh 路径，不会覆盖输入 mesh")
    bake.add_argument("--stage-config", type=Path, required=True,
                      help="Habitat stage config JSON；脚本会将 render/collision asset 指向 mesh")
    bake.add_argument("--config", type=Path, default=root / "configs/default.yaml",
                      help="项目 NavMesh 参数 YAML，默认 configs/default.yaml")
    args = parser.parse_args()
    if args.command == "export":
        export_navmesh(args.navmesh, args.output, args.format)
    else:
        bake_mesh(args.mesh, args.stage_config, args.output, args.config)


if __name__ == "__main__":
    main()
