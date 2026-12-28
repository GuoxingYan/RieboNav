`# 使用与运行说明

项目在 Wanda Plaza 室外场景上构建 NavMesh、筛选并规划路线，使用 Habitat-GS 输出 D435 RGB 视频、位姿 JSON 和诊断可视化。原始数据与大体积产物均保留在本地忽略目录。

## 环境和运行

已验证环境：Conda `cloudrobo-habitat-gs`、Python 3.12、CUDA 12.4、RTX 3090。运行入口会设置 CUDA、动态库和 Python 导入路径：

```bash
conda activate cloudrobo-habitat-gs
bash scripts/environment/run_validation.sh --config configs/default.yaml
bash scripts/environment/run_validation.sh --config configs/default.yaml --skip-bake --single
bash scripts/environment/run_validation.sh --config configs/default.yaml --bake-only
```

默认输出到 `outputs/default/`。批处理可用 `--count N` 覆盖 YAML 中的轨迹数，用 `--force` 重建已有路线。续跑时会校验配置快照和必需产物，跳过已完成路线。全密度批次入口是 `scripts/environment/run_fullres_50.sh`，也可指定配置和输出目录作为前两个参数。

测试命令：

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

## 场景准备

默认原始输入路径是 `data/Wanda Plaza/`，它是指向 `/data/data/Wanda Plaza` 的链接。也可显式传入：

```bash
python scripts/scene/prepare_scene.py --input "data/Wanda Plaza" \
  --crop -50 10 -40 20 --out data/scene_crop
```

mesh 和 Gaussian 使用同一源坐标包围盒；mesh 三角形仅在三个顶点均落入范围时保留。坐标从源 Z-up `(x,y,z)` 转成 Habitat Y-up `(x,z,-y)`，同时变换法线、高斯旋转和球谐颜色系数。默认 Gaussian stride 为 1；只有显式设置 `--gaussian-stride` 才会降低点数。

场景准备报告 `preparation.json` 会记录输入、裁剪范围、保留数量和坐标变换。生成场景目录包含 Gaussian PLY、碰撞 mesh、stage 配置和可选 NavMesh。

## 导航行为

- NavMesh 由 Recast/Habitat 从碰撞 mesh 烘焙；配置包含 cell size/height、代理宽度和高度、最大爬升及最大坡度。
- 起点和终点默认从 `cameras.json` 轨迹位置吸附到可行走面后选取；规划路径可要求保持在采集轨迹缓冲区内。
- 可按 NavMesh 连通岛上的采集轨迹密度过滤稀疏区域。该过滤仅影响候选区域，不会修改 NavMesh 文件。
- `motion.generation_profile: rich` 会在 Habitat PathFinder/NavMesh 上组合弧线掉头、S 型转向、弧线切向运动和盲端倒车等动作，并按批次种子确定动作组合。
- `motion.actions.tangent_connector_probability` 默认是 `1.0`。正向段优先尝试切向衔接，连同相邻动作统一规划速度。候选需通过可行域、转弯半径和采集范围检查。没有可行曲线时，差速底盘可在接缝制动后原地转向。倒车点、楼梯顶部和排程转向保留必要的换向动作。
- 组合动作的候选路线若需要停车转向，会在 `generation.action_attempts_per_scale` 允许的剩余次数内寻找能连续通过的路线。找到后立即停止搜索。窄小区域可能耗时更长，达到上限后按停转时长和启停次数选择可行路线。
- `motion.generation_profile: legacy` 沿最短路行走。默认尝试平滑折角，差速模式配合 `motion.smooth_navmesh_corners: false` 可逐段停车转向。阿克曼底盘不支持原地转向。
- `motion.max_angular_acceleration_radps2` 默认是 2.4 rad/s²。生成器按曲率和曲率变化在入弯前减速，直道允许恢复巡航。位置和朝向共用同一个距离进度，按输出帧率检查线速度、角速度、加减速度和横向加速度。
- 普通路线用 0.7 秒半窗平滑累计里程，逐级过中心的楼梯用 0.5 秒半窗，短段会自动缩短。平滑后沿原曲线重新采样，避免独立处理 XYZ 坐标造成切角。已有配置中显式设置的切向连接概率仍然生效。

### 检查转向与动作衔接

[![同一条智寓路线在第 8.6 秒的转向对照，左侧停车，右侧仍在前进](assets/navigation-turn.png)](assets/navigation-turn.mp4)

[查看首个弯道的 6 秒原速对照](assets/navigation-turn.mp4)。两边使用相同的原始路径点、相机与帧率。片段截取全程的 5.8 至 11.8 秒，左侧先后三次停下转向，右侧减速后连续通过。图中第 8.6 秒，优化前线速度为 0，优化后仍有 0.41 m/s。

画面顶部计数针对整条路线。这个智寓样例的原地转向从 13 次降至 0 次，用时从 86.7 秒缩短至 78.8 秒，峰值角加速度从 11.335 降至 2.306 rad/s²。窄处空间不足、必须换向或需要顶部掉头时仍会保留必要的停车动作。

查看 `validation.json` 或 `preflight.json` 中的 `motion_generation.smoothness`。其中 `in_place_turn_count` 和 `in_place_turn_duration_s` 给出原地转向次数和累计秒数，包含楼梯顶部等有意安排的掉头。其余字段记录最终输出帧的速度与加速度峰值、速率冲击度和角冲击度均方根，首尾按静止计。速率采用三维位移长度除以帧间时间，偏航角先展开再差分。比较冲击度时应保持帧率一致。

`motion_events` 中的 `start_frame` 与 `end_frame` 从 0 开始，包含两个端点。前后动作可以共享一帧。绕障重规划后仅保留位置、方向仍匹配的动作，倒车区间按实际执行帧更新。语言导航标注可以用这些帧号对齐 `navigation_poses.json` 和 RGB，结合实际可见地标补充指令。连接段可能没有事件，不能把所有帧都当作模板动作。

做语言导航标注时，先用 `frame_index` 对齐视频与相机，再用 `timestamp_s` 计算时间区间。相机的世界坐标和 `xyzw` 四元数包含实际高度与俯仰，`trajectory.npy` 则给出本体中心。下楼俯视和倒车时，视线方向与行进方向可能不同。检查“左侧”“面前”等方位词时应以对应帧的相机为准。

几何衔接参考了 [Nav2 路径约束与换向点处理](https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/smoother_plugins/constrained_smoother/configuring_constrained_smoother/) 和 [WPILib 样条轨迹生成](https://docs.wpilib.org/en/stable/docs/software/advanced-controls/trajectories/trajectory-generation.html)。速度规划借鉴了 [WPILib 沿弧长前后传播速度上界的实现](https://github.com/wpilibsuite/allwpilib/blob/v2025.3.2/wpimath/src/main/java/edu/wpi/first/math/trajectory/TrajectoryParameterizer.java) 和 [Nav2 速度平滑](https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/core_servers/configuring_velocity_smoother/)。本项目使用 NumPy、SciPy 和 Habitat NavMesh 做离线规划及检查，无需运行 ROS。

丰富运动参数在 `configs/*.yaml`，并带中文注释。常用项包括 `motion.minimum_turn_radius_m`、`motion.max_lateral_acceleration_mps2`、`motion.actions.curve_radius_m`、`motion.actions.tangent_connector_probability`、动作组合模式及重采样次数，以及 NavMesh 和采集轨迹缓冲设置。

## 输出文件

每条路线通常包含：

- `validation.json`：生效配置摘要、NavMesh/路径统计、逐帧验证结果。
- `navigation_poses.json`：起终点及每帧相机 `position` 和 `xyzw` 四元数，不记录 agent 字段。
- `trajectory_<route_id>.mcap`：按 `camera.mcap` 配置写入 JPEG/H.264 RGB、`32FC1`/`16UC1` Depth、CameraInfo、PoseStamped，以及根据实际轨迹运动分类写入的轨迹标签；深度预览和 D32Z 无损副本可分别通过配置开关控制。Tag 概览见 [README](../README.md#tag-汇总)。
- `depth_0000.tiff`：可选的首帧深度数据预览；保留浮点米制值，不做灰度映射，不替代 MCAP 深度帧。
- `manifest.json`：路线级文件索引，批次根目录也有汇总索引，可直接查询帧数、时长、编码、文件大小和配置指纹，无需打开 MCAP。
- `navigation_rgb.mp4`、`rgb_*.png`：全密度 Gaussian 的相机视角渲染。
- `trajectory_topdown.png`：NavMesh、轨迹、起终点与障碍标记。
- `mesh_navmesh_topdown.png`：彩色 mesh 顶视聚合与 NavMesh 叠图。
- `camera_trajectory_density_comparison.png`：采集轨迹密度过滤前后对照及独立轨迹视图。
- `path.npy`、`trajectory.npy`：内部规划折线和代理轨迹，用于复核及汇总图生成。

批量结果可用 `scripts/tools/summarize_results.py` 汇总成 HTML：

```bash
python scripts/tools/summarize_results.py --results outputs/default \
  --output outputs/default/summary.html
```

汇总页会将路线叠加在同一张 mesh 底图，并链接每条路线的视频。可视化图层和坐标方向见 [visualization.md](visualization.md)。

## 构建 Habitat-GS

源码位于本地忽略目录 `habitat-gs/`，构建脚本为 `scripts/environment/build_habitat_gs.sh`，所需 GLM 头文件位于 `data/system-deps/`。构建依赖仅保留静态场景加载、导航和 CUDA Gaussian 渲染所需组件；设置见 `third_party/` 中补丁与资源配置。

## 本地目录迁移

- `data/scene/`：常规场景；`data/scene_fullres/`：全密度场景。
- `outputs/results_fullres/`：本地全分辨率批次、验证和避障演示。
- `data/logs/`：依赖下载、构建和运行日志。
- `outputs/`：默认运行结果、批次报告和汇总 HTML。

以上目录均被 Git 忽略，不上传原始 Gaussian、mesh、视频或大型 HTML。旧 `deployment/` 下的场景资产、日志和临时验证目录不会在代码迁移时自动移动；盘点后可运行 `bash scripts/environment/migrate_local_data.sh` 将其原位归入 `data/` 或 `outputs/`。如果新旧同名目录都存在，脚本会跳过该项，不覆盖。全密度批次脚本在新场景目录缺失时会回退读取旧的 `deployment/scene_fullres/`。

## 避障原型限制

`avoidance.enabled` 当前提供固定障碍物的离线绕行验证：在原路线中放置圆柱 footprint，以栅格 A* 在 NavMesh 上绕行，并按 D435 参数将圆柱投影到 RGB 关键帧。它不是在线检测后实时重规划；障碍物与原场景几何的空间容纳/碰撞检查尚未完成，RGB 合成也没有深度遮挡融合。使用前应检查障碍坐标及净距报告，不能将该原型当成完整动态避障系统。
