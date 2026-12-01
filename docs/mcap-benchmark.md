# MCAP 编码对照实验

本工具用于离线比较 MCAP 编码方案，不属于常规产品运行路径。

- 输入：`outputs/mcap-50/route_0003/trajectory_route_0003.mcap` 中已有的 RGB 与深度帧。
- 比较项：JPEG/H.264 × 32FC1/16UC1；另测 32FC1 叠加可选 D32Z 深度副本。
- 产物：`outputs/mcap-benchmark/` 下六个 MCAP 和 `benchmark.json`。
- 复现：`PYTHONPATH=. /data/anaconda3/envs/cloudrobo-habitat-gs/bin/python scripts/benchmark_mcap.py`。
- H.264 解码检查由 FFmpeg 完成；JPEG 解码由 Pillow 完成。所有结果都带输入路径、帧数、编码耗时、大小和解码状态。
