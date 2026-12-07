"""复用正式路线采样并批量执行真值行人避障、Gaussian传感器渲染及MCAP归档。"""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("MAGNUM_LOG", "quiet")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = ROOT / "outputs/dynamic-avoidance-batch"
sys.path.insert(0, str(ROOT))

from src.config import load_config


def main():
    """批量抽样路线、构造挡路行人、执行避障并写出 MCAP 结果索引。"""
    parser = argparse.ArgumentParser(
        prog="run_dynamic_avoidance_batch.py", description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--output", type=Path, default=EXPERIMENT / "results")
    parser.add_argument("--driver", type=Path,
                        default=ROOT / "data/point-to-point/pedestrian.driver.pkl")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--minimum-pedestrians", type=int, default=1)
    parser.add_argument("--maximum-pedestrians", type=int, default=3)
    parser.add_argument("--crossing-endpoint-margin-m", type=float, default=5.0)
    parser.add_argument("--crossing-minimum-separation-m", type=float, default=7.0)
    parser.add_argument("--pedestrian-half-width-m", type=float, default=2.2)
    parser.add_argument("--minimum-pedestrian-half-width-m", type=float, default=0.8)
    parser.add_argument("--pedestrian-start-delay-s", type=float, default=0.0)
    parser.add_argument("--robot-radius-m", type=float, default=0.27)
    parser.add_argument("--minimum-completion-distance-m", type=float, default=1.0)
    parser.add_argument("--maximum-completion-distance-m", type=float, default=1.5)
    parser.add_argument("--minimum-lateral-offset-m", type=float, default=0.8)
    parser.add_argument("--maximum-lateral-offset-m", type=float, default=1.4)
    parser.add_argument("--maximum-route-deviation-m", type=float, default=2.0)
    parser.add_argument("--control-dt", type=float, default=0.1)
    parser.add_argument("--minimum-route-length-m", type=float, default=12.0)
    parser.add_argument("--maximum-route-resamples", type=int, default=20)
    parser.add_argument("--maximum-case-resamples", type=int, default=5)
    parser.add_argument("--robot-speed-mps", type=float, default=None)
    args = parser.parse_args()
    if args.count < 1 or not 1 <= args.minimum_pedestrians <= args.maximum_pedestrians <= 6:
        parser.error("count 必须为正数，且行人数范围须在 1 到 6")
    if args.robot_speed_mps is not None and args.robot_speed_mps <= 0:
        parser.error("robot-speed-mps 必须大于 0")
    if args.maximum_route_resamples < 0:
        parser.error("maximum-route-resamples 不可为负数")
    if args.maximum_case_resamples < 0:
        parser.error("maximum-case-resamples 不可为负数")
    config = load_config(args.config)
    config["motion"]["model"] = "differential_drive"
    config["scene"]["bake_navmesh"] = False
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "batch_manifest.json").exists():
        raise FileExistsError(f"批次索引已存在，拒绝覆盖：{args.output / 'batch_manifest.json'}")
    from src.generation.cases.pedestrian_crossing import run_case

    results, failures = [], []
    for index in range(args.count):
        case_dir = args.output / f"case_{index:04d}"
        if case_dir.exists():
            raise FileExistsError(f"输出已存在，拒绝覆盖既有结果: {case_dir}")
        try:
            completed = run_case(index, config, args, args.output, None)
            results.append({"case_id": completed.name, "success": True,
                            "mcap": str((completed / f"{completed.name}.mcap").resolve()),
                            "report": str((completed / "report.json").resolve())})
        except Exception as error:
            case_dir.mkdir(parents=True, exist_ok=True)
            failure = {"case_id": case_dir.name, "success": False,
                       "error": repr(error), "traceback": traceback.format_exc()}
            (case_dir / "failure.json").write_text(
                json.dumps(failure, ensure_ascii=False, indent=2), encoding="utf-8")
            failures.append(failure)
            print(f"{case_dir.name}: FAILED {error}", flush=True)
    (args.output / "batch_manifest.json").write_text(json.dumps({
        "seed": args.seed, "requested_count": args.count,
        "completed_count": len(results), "failed_count": len(failures),
        "cases": results, "failures": failures,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    if failures:
        raise RuntimeError(f"{len(failures)} 个批次案例失败，详见 {args.output / 'batch_manifest.json'}")
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
