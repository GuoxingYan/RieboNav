# 差速机器人动态行人避障实验

本文是固定输入下的历史算法实验记录，不是当前通用动态行人生成指南；当前数据入口见[动态行人数据生成指南](dynamic-pedestrian-pipeline.md)。本实验用 PythonRobotics 的 DWA 作为控制基础，固定上游提交
`ef64608ceb0012f2a0b3d532fddc80243e807cfa`，本地实现保留 MIT 许可。机器人按差速模型运行；SMPL-X 行人 driver 按原时间戳回放，不参与控制器预测。完整 driver 仅用于生成场景和最终胶囊验收。

## 输入和输出

- 行人 driver：`.scratch/wanda-gamma/results/multi/person-a.driver.pkl`
- NavMesh：`data/scene_fullres/wanda.navmesh`
- 输出：`results/` 下的 `report.json`、每个场景的压缩时序轨迹、CSV、俯视对照图和净距/速度时间曲线
- 必须同时具备 Python 环境、NumPy、Matplotlib、Habitat-Sim，以及上面的本地 driver 和 NavMesh。

## 复现

从项目根目录执行：

```bash
/data/anaconda3/envs/cloudrobo-habitat-gs/bin/python -B -m unittest tests.test_dynamic_avoidance_batch_core tests.test_dynamic_avoidance_batch_planning -v
python3 scripts/obstacles/run_dynamic_avoidance_experiment.py
```

实验先使用 NavMesh 上 `[-36, 10.9, 5]` 到 `[-30, 10.9, 5]` 的简短路线，并自动搜索能产生动态碰撞的行人起播延迟；随后用同一 driver、同一行人空间轨迹和绝对时间轴运行无避障/避障两组。行人不会因机器人减速、绕行或停止而改变播放时间。若默认段不在有效 NavMesh 上或无法标定基线碰撞，可通过 `--start`、`--goal`、`--driver`、`--navmesh` 调整输入。改变输入后，需检查报告中的基线碰撞和 NavMesh 指标。

行人起播延迟只平移 driver 的时间，不改变它的空间路径、帧率或速度。避障控制每 0.1 秒运行，最大线速度 1.2 m/s、最大角速度 1.2 rad/s、最大线加速度 1.0 m/s²、最大制动减速度 1.5 m/s²。控制器只使用当前/近期观测速度和 2.5 秒短期预测；不读未来 driver 帧。事后验收使用完整同步 SMPL-X 胶囊，对帧间机器人线段与当前人体胶囊轴段计算最小净距。

## 限制

该原型用于运动学可行性和固定脚本验证，不是视觉感知闭环或实车安全控制器。首版行人按照提供的预设 driver 原样运动，不做行人间避让。控制器预测 footprint 用圆形近似；最终验收使用机器人扫掠线段与插值 SMPL-X 代理胶囊的连续表面净距。达到无安全控制候选时报告失败，不能把受限制动或超时当作避障成功。`report.json` 的避障成功条件包含：基线发生碰撞、避障全程无碰撞、首次控制动作在基线碰撞前 `1.0–1.5 s`、所有状态在 NavMesh 内、最大路线偏离不超过 `1.0 m`、终点误差不超过 `0.25 m`、最小胶囊净距不小于 `0 m`。

## 当前实测状态

2026-11-26 使用本机 Wanda NavMesh 与 `person-a.driver.pkl` 实测：无避障基线发生碰撞，胶囊最小净距 `-0.054 m`，首次碰撞约 `2.078 s`；避障组无碰撞，胶囊最小净距 `0.452 m`，到达误差 `0.149 m`、NavMesh 检查通过、路线最大偏离 `0.051 m`，避让提前量 `1.578 s`；错时组轨迹与基线一致且无碰撞。

2026-11-27 使用本机 Wanda NavMesh 与 `person-a.driver.pkl` 的最新运动学实验结果：无避障基线首次碰撞 `2.706 s`，胶囊最小净距 `-0.032 m`；避障组动作开始于 `1.500 s`，提前量 `1.206 s`，全程无碰撞，胶囊最小净距 `0.150 m`，到达误差 `0.141 m`，NavMesh 检查通过，最大路线偏离 `0.127 m`，报告 `success: true`。结果位于 `results-final-3/`。

视频渲染已实际加载场景，但两次都被可见性门禁拒绝：交会时间窗内行人可见帧为 `0`，因此没有把视频伪标为通过。需要重新布置相机跟随位姿、行人 Avatar 的场景坐标或检查 GaussianAvatar 可见性后，再生成最终视频；这不影响轨迹/胶囊碰撞实验的通过结论。

每组 CSV 使用相同字段和绝对 episode 时间；`pedestrian_fixed_track.csv` 是行人冻结输入。`comparison.png` 是 X/Z 俯视路线对照和表面净距曲线，`clearance_speed_timeseries.png` 是净距/速度时间曲线；NPZ 另外保存逐帧胶囊净距，方便复核首次碰撞。

## 相机视频校验

视频校验不渲染机器人本体，也不让相机跟随一个机器人模型；脚本直接将两组差速轨迹转换成相机平面位置和朝向，行人继续按同一个固定 driver 时间轴播放。输出包括无避障视频、动态避障视频和左右拼接对照视频：

```bash
/data/anaconda3/envs/cloudrobo-habitat-gs/bin/python -B \
  scripts/rendering/render_dynamic_avoidance_camera.py \
  --width 960 --height 540 \
  --output outputs/dynamic-avoidance/video
```

低分辨率冒烟视频已经验证通过；正式视频应检查 `outputs/dynamic-avoidance/video/camera_validation_comparison.mp4`，左侧是无避障基线，右侧是动态避障相机轨迹。`render_camera_validation.json` 记录了 `camera_only: true` 和 `robot_model_rendered: false`。视频脚本会拒绝 A/B 行人采样不一致或交会时间窗内行人不可见的结果。

## 离线规划边界

本版允许读取固定行人 driver 的未来真值，因此它验证的是“已知行人轨迹下的两条差速轨迹规划/控制对照”，不是不确定环境中的完整在线局部避障器。对固定轨迹，离线规划可以满足本版验收；下一版若加入行人临时变向、感知延迟或多人互相避让，应把同一候选评估改为在线滚动重规划，并单独定义观测和预测误差。
