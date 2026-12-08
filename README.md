# Habitat-GS 导航数据生成与验证

## 项目能做什么

本项目面向室外场景生成机器人导航数据，并检查路线和运动是否满足场景通行条件。它可以：

- 根据场景网格构建可通行区域，为差速和阿克曼底盘生成导航路线。
- 生成直行、转弯、倒车等运动轨迹，并支持静态障碍物挑战场景。
- 使用 Habitat-GS 生成相机 RGB/深度数据、位姿、MCAP 和路线诊断结果。
- 通过独立流程生成包含行人交互的动态避障数据。

## 快速生成

运行前需要准备 Habitat-GS 环境和本地场景数据，并确认 `configs/default.yaml` 中的场景目录与采集轨迹文件路径适用于当前机器。场景准备方法见 [部署与运行说明](docs/deployment.md)。

生成并验证一条路线：

```bash
conda activate cloudrobo-habitat-gs
# --config：指定运行配置文件；--single：仅生成一条路线用于快速验证。
bash scripts/environment/run_validation.sh --config configs/default.yaml --single
```

使用高分辨率场景配置批量生成 50 条路线并创建汇总页。这里的“高分辨率”指使用 `data/scene_fullres` 中未降采样的 Gaussian 场景资产，不是另一种路线密度设置：

```bash
# 参数 1：路线生成配置文件。
# 参数 2：批次输出目录。
# 参数 3：场景资产目录，需包含配置所需的网格、Gaussian 和 NavMesh 文件。
bash scripts/environment/run_batch_50.sh \
  configs/fullres-50.yaml outputs/fullres-50 data/scene_fullres
```

结果写入 `outputs/`。批量任务所需的场景文件和运行条件见 [部署与运行说明](docs/deployment.md)。

## 代码架构

实现按业务能力放在 `src/`，命令行入口按任务放在 `scripts/`。脚本调用业务模块；业务模块不依赖脚本。

| 目录 | 职责 |
| --- | --- |
| `src/navigation/` | 路线规划、运动轨迹与避障 |
| `src/obstacles/` | 静态场景和行人障碍 |
| `src/simulation/` | Habitat 场景、传感器与模拟器 |
| `src/generation/` | 单路线和批次生成流程 |
| `src/recording/` | 视频、MCAP、位姿和清单写出 |
| `src/visualization/` | 路线和场景结果可视化 |
| `src/config/`、`src/core/` | 配置管理、共享几何和基础类型 |
| `scripts/` | 场景、导航、障碍、渲染、环境和结果处理入口 |

模块边界、调用关系和数据目录说明见 [代码架构](docs/architecture.md)。

## Tag 汇总

轨迹可同时包含运动类和场景类 Tag。这里列出用途概览；判定规则和数据格式见对应文档。

| 类别 | Tag | 简要含义 | 详细说明 |
| --- | --- | --- | --- |
| 运动 | `straight_forward`、`straight_backward` | 直线前进、直线后退 | [轨迹格式与标签规范](docs/pose-schema.md) |
| 运动 | `curved_trajectory_*` | 按朝向变化幅度分类的弧线运动 | [轨迹格式与标签规范](docs/pose-schema.md) |
| 运动 | `in_place_rotation_*` | 按朝向变化幅度分类的原地转向 | [轨迹格式与标签规范](docs/pose-schema.md) |
| 运动 | `elevation_change` | 轨迹位姿的垂直高度范围达到变化阈值 | [轨迹格式与标签规范](docs/pose-schema.md) |
| 场景 | `obstacle_goal_bypass` | 绕过目标附近的障碍物 | [静态障碍导航场景](docs/navigation-scenarios.md) |
| 场景 | `near_obstacle_avoid` | 绕过路线附近的障碍物 | [静态障碍导航场景](docs/navigation-scenarios.md) |
| 场景 | `narrow_passage_detour` | 双障碍门洞允许机器人通行 | [静态障碍导航场景](docs/navigation-scenarios.md) |
| 场景 | `narrow_passage_bypass` | 双障碍门洞不满足安全通行条件，路线绕行 | [静态障碍导航场景](docs/navigation-scenarios.md) |
| 场景 | `edge_follow` | 沿可通行区域边缘行进 | [静态障碍导航场景](docs/navigation-scenarios.md) |

## 相关文档

- [部署与运行说明](docs/deployment.md)：环境、场景准备、常用运行方式和输出内容。
- [静态障碍导航场景](docs/navigation-scenarios.md)：障碍场景类型、窄路分类与标签。
- [动态行人与避障数据生成](docs/dynamic-pedestrian-pipeline.md)：行人数据输入和生成流程。
- [动态行人验证记录](docs/dynamic-pedestrians.md)与[动态避障实验记录](docs/dynamic-avoidance.md)：历史验证条件、结果和限制。
- [轨迹数据格式与标签规范](docs/pose-schema.md)：位姿、视频和轨迹标签格式。
- [可视化结果判读](docs/visualization.md)：路线图、场景图和坐标显示。
- [MCAP 编码基准](docs/mcap-benchmark.md)：编码格式与存储对比。
- [功能修改记录](docs/changelog.md)：主要功能变更。
