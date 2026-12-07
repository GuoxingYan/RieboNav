"""解析参数并运行固定轨迹下的动态行人避障对照实验。"""

import argparse

from src.obstacles.pedestrians.experiment import run_experiment


def main(argv=None):
    """读取实验输入并调用行人避障业务流程。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", default="outputs/person-a.driver.pkl")
    parser.add_argument("--navmesh", default="data/scene_fullres/wanda.navmesh")
    parser.add_argument("--output", default="outputs/dynamic-avoidance")
    parser.add_argument("--start", nargs=3, type=float, default=[-36.0, 10.9, 5.0])
    parser.add_argument("--goal", nargs=3, type=float, default=[-30.0, 10.9, 5.0])
    parser.add_argument("--pedestrian-speed", type=float, default=0.85)
    parser.add_argument("--pedestrian-delay", type=float, default=0.0)
    parser.add_argument("--time-offset", type=float, default=8.0)
    parser.add_argument("--crossing-half-length", type=float, default=2.5)
    parser.add_argument("--robot-radius", type=float, default=0.25)
    parser.add_argument("--max-time", type=float, default=30.0)
    parser.add_argument("--episode-seconds", type=float, default=8.2)
    run_experiment(parser.parse_args(argv))


if __name__ == "__main__":
    main()
