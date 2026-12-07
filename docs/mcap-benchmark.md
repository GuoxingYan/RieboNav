# MCAP 编码基准工具

`scripts/tools/benchmark_mcap.py` 从一份已有 MCAP 读取同步 RGB 与 32FC1 深度帧，对比六种输出组合：JPEG/H.264 RGB 分别搭配 32FC1/16UC1 深度，并额外测试 32FC1 深度压缩副本。工具写出各组合的 MCAP 和 `benchmark.json`，记录帧数、分辨率、编码耗时、文件大小与解码检查状态。

## 输入要求

- 源 MCAP 包含 `/camera/rgb` 和 `/camera/depth` ROS2 Image topic。
- RGB 编码为 `rgb8`，深度编码为 `32FC1`，并且两者存在相同时间戳的帧。
- H.264 检查需要系统 `ffmpeg`；Python 环境需安装 `mcap`、`mcap-ros2-support`、NumPy、Pillow 及项目运行依赖。

## 运行

默认输入为 `outputs/mcap-50/route_0003/trajectory_route_0003.mcap`，结果写入 Git 忽略的 `outputs/mcap-benchmark/`：

```bash
cd /data/projects/CloudRobo
PYTHONPATH=. /data/anaconda3/envs/cloudrobo-habitat-gs/bin/python \
  scripts/tools/benchmark_mcap.py
```

也可显式指定其他输入和输出路径：

```bash
PYTHONPATH=. /data/anaconda3/envs/cloudrobo-habitat-gs/bin/python \
  scripts/tools/benchmark_mcap.py \
  --source outputs/mcap-50/route_0003/trajectory_route_0003.mcap \
  --output-dir outputs/mcap-benchmark
```

输入缺失、topic/编码不符或没有同步帧时，工具会明确失败；不要把未生成的报告视为基准结果。输入 MCAP 和生成产物不纳入 Git。
