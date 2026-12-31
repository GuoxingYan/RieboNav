"""生成室外道路遵从样本，支持单场景、多场景、几何预检与断点续录。"""
import argparse
import json
from pathlib import Path

from src.vln.collection import check_split, write_collection
from src.vln.generation import for_scene, prepare, read_config, record


def generate_scene(config, output, plan_only, *, split="train", seen=None):
    """每次只加载一个场景，在录制前检查集合归属和重复的采集素材。"""
    dataset = output / "dataset.json"
    if dataset.is_file() and json.loads(dataset.read_text(encoding="utf-8"))["split"] != split:
        raise ValueError("已有数据的集合归属不同，请指定新输出目录")
    scene, version, grid, prior, demos = prepare(config, output)
    if seen is not None:
        check_split(seen, config["road_vln"]["scene_group"], split, scene.collision_mesh,
                    prior["tree"].data)
    if plan_only:
        return
    record(config, output, scene, version, demos)
    from src.vln.dataset import export_dataset
    from src.vln.review import write_review

    episodes = export_dataset(output, config, version, demos, split=split)
    write_review(output, config, grid, prior, episodes)
    print(f"已生成 {len(episodes)} 条道路遵从样本，打开 {output / 'index.html'}")


def main():
    """单场景读取配置，多场景仅替换目录与采集轨迹，保留统一筛选参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/examples/road-vln.yaml"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scenes", type=Path, nargs="+", help="一到多个包含舞台配置与相机轨迹的场景目录")
    parser.add_argument("--val-scenes", nargs="+", default=[], help="按目录名保留整个验证场景，其余用于训练")
    parser.add_argument("--plan-only", action="store_true", help="仅生成几何选路报告")
    args = parser.parse_args()
    config = read_config(args.config)
    validation = set(args.val_scenes)
    if validation - {s.name for s in args.scenes or []}:
        parser.error("--val-scenes 需要填写 --scenes 中的场景目录名")
    if not args.scenes:
        output = args.output or Path("outputs") / (config["road_vln"]["scene_group"] + "-road-vln")
        generate_scene(config, output, args.plan_only)
        return

    output = args.output or Path("outputs/road-vln")
    if len({s.name for s in args.scenes}) != len(args.scenes):
        parser.error("场景目录名重复，请为不同地点使用唯一名称")
    completed, failures, seen = [], {}, {}
    for source in args.scenes:
        print(f"正在处理场景 {source.name}", flush=True)
        try:
            split = "val" if source.name in validation else "train"
            generate_scene(for_scene(config, source), output / source.name, args.plan_only,
                           split=split, seen=seen)
            completed.append(source.name)
        except (ValueError, RuntimeError, OSError) as error:
            failures[source.name] = str(error)
            print(f"场景 {source.name} 未完成，原因是 {error}", flush=True)
    write_collection(output, completed, failures, args.plan_only, validation=validation)
    if failures:
        raise SystemExit("部分场景未通过检查，请查看批次报告")


if __name__ == "__main__":
    main()
