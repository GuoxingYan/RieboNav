# Habitat-GS 导航数据生成与验证

## 项目能做什么

本项目面向室外场景生成机器人导航数据，并检查路线和运动是否满足场景通行条件。它可以：

- 根据场景网格构建可通行区域，为差速和阿克曼底盘生成导航路线。
- 生成直行、转弯、倒车等运动轨迹，并支持静态障碍物挑战场景。
- 使用 Habitat-GS 生成相机 RGB/深度数据、位姿、MCAP 和路线诊断结果。
- 用导航面发现岔路，沿碰撞网格中的障碍边界校准通道方向，生成中文道路遵从指令、第一视角和未来两秒动作标签。
- 通过独立流程生成包含行人交互的动态避障数据。

## 快速生成

### 运行前：确认场景是 Habitat Y-up

<span style="color:#c00"><strong>🔴 场景 mesh、Gaussian 必须采用 Habitat Y-up；Z-up 场景不能直接用于导航。原始 Z-up cameras.json 是例外：轨迹读取器会自动转换，保持原始坐标即可，不要手工再转一次。</strong></span>

若场景已经是 Habitat Y-up，在配置中将 `scene.directory` 指向该场景目录，并确认场景已按项目的场景准备流程生成。若目录有 `coordinate_system.json`，可检查其中是否记录了 `"habitat": "Y-up"`。

若输入场景是 Z-up，使用仓库自带的转换脚本；源文件保持在原目录，转换结果写到新的目录：

```bash
python scripts/scene/prepare_gaussian_scene.py \
  --scene data/my-scene-zup \
  --out data/my-scene-yup
```

源目录必须包含 `mesh.ply`、Gaussian PLY（`point_cloud.ply` 或 `*.gs.ply`）和 `cameras.json`；缺少任一必需文件时脚本会报错。脚本会把 mesh、Gaussian 和 `cameras.json` 一起写入新的输出目录，并生成场景配置及坐标说明。`cameras.json` 保持源坐标，运行时相机轨迹读取器会将其从 Z-up 转为 Y-up。将所用配置中的 `scene.directory` 和 `navigation.camera_trajectory_file` 指向新目录，首次运行时重新烘焙 NavMesh。

### 选择底盘并验证一条路线

差速使用 `configs/default.yaml`，阿克曼使用 `configs/examples/ackermann.yaml`。配置里的 `motion.model` 分别是 `differential_drive` 和 `ackermann`；阿克曼还受 `minimum_turn_radius_m` 最小转弯半径限制。

```bash
conda activate cloudrobo-habitat-gs
# 差速：使用默认配置，单条路线验证场景和路线规划。
bash scripts/environment/run_validation.sh \
  --config configs/default.yaml --single --output outputs/quick-differential

# 阿克曼：切换到底盘示例配置；输出放到独立目录。
bash scripts/environment/run_validation.sh \
  --config configs/examples/ackermann.yaml --single --output outputs/quick-ackermann
```

### 生成直行、转弯和倒车轨迹

[查看转弯优化前后对照](docs/deployment.md#检查转向与动作衔接)，含原速短片、线速度和角速度曲线。

常规运动轨迹使用 `motion.generation_profile: rich`。`generation.composition_mode` 控制每条路线的动作组成：`mixed` 混合单动作和组合动作，`single` 每条路线只用一种动作，`composite` 每条路线组合多个动作。rich 单动作包括掉头弧线、盲端倒车、S 型和切向曲线。想在一个小批次里覆盖四种动作时，先把配置中的 `generation.composition_mode` 改为 `single`，再用 `--count 4`；批次调度会给四条路线各分配一种动作。直行段不单独排程：生成路径中的直行部分会自动标记，连续距离至少 2 m 且朝向变化小于 5°时写入 `straight_forward` 或 `straight_backward`。动作 Tag 依据实际生成的轨迹写入。

通过对应底盘配置运行批次：

```bash
# 差速 rich 轨迹；生成 50 条，输出含视频、位姿、MCAP、验证报告和汇总页。
# 参数依次是：配置文件、结果目录、场景资产目录。
bash scripts/environment/run_batch_50.sh \
  configs/fullres-50.yaml outputs/rich-differential data/scene_fullres

# 阿克曼 rich 轨迹；生成 50 条，底盘最小转弯半径由配置约束。
# 参数依次是：配置文件、结果目录、场景资产目录。
bash scripts/environment/run_batch_50.sh \
  configs/ackermann-50.yaml outputs/rich-ackermann data/scene_fullres

# 快速覆盖四种 rich 单动作：先将所用 YAML 的 generation.composition_mode 设为 single。
# --count 4：只生成四条；--output：将结果写入指定目录。
bash scripts/environment/run_validation.sh \
  --config configs/default.yaml --count 4 --output outputs/rich-single-actions
```

### 生成室外道路遵从 VLN 数据

在项目根目录使用 Habitat-GS 环境，确保系统可调用 `ffprobe`。同一起点可以按要求靠左、居中、靠右，或在路口左转、直行、右转。每条轨迹配两种中文说法，包括“别进右边的岔路”等禁行指令。选路、生成中文与动作对齐都在本地运行，无需大模型。

```bash
conda activate cloudrobo-habitat-gs
export LD_LIBRARY_PATH="/usr/local/cuda-12.4/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# 同一份参数生成东二门、智寓和小吃街，场景目录可替换
python -m scripts.navigation.generate_road_vln \
  --scenes data/dongermen data/zhiyu data/xiaochijie --output outputs/road-vln
```

直接执行 `python -m scripts.navigation.generate_road_vln` 可只生成智寓。加 `--plan-only` 可只看几何筛选结果。多场景运行后打开 `outputs/road-vln/index.html`，选择“路口左转”，点击东二门的“逐帧检查”。右侧地图的粗紫线是校准转向的障碍边界，绿色横线是应通过的出口。点击“停车”可核对车头是否顺着通道。详见[场景准备、选路依据与训练读取](docs/road-vln.md)。

要在新地点验证遵从能力，可以整座场景留作验证集。以原始 Z-up 万达广场为例，首次使用先转换到独立目录，之后只需运行第二条命令。回放会分开统计训练与验证样本，缺少可用出口时保留缺项。

```bash
python scripts/scene/prepare_gaussian_scene.py \
  --scene data/Wanda_Plaza --out outputs/prepared/Wanda_Plaza
python -m scripts.navigation.generate_road_vln \
  --scenes data/dongermen data/zhiyu data/xiaochijie outputs/prepared/Wanda_Plaza \
  --val-scenes Wanda_Plaza --output outputs/road-vln-four
```

### 生成楼梯上行、掉头和下行轨迹

[楼梯示例配置](configs/examples/stairs-glb.yaml) 在智寓场景固定放置 `data/stairs_glb/stair-exterior-concrete-pt.glb`。轨迹从梯脚出发，逐级上行，在顶部平滑掉头 180°，沿原路下楼。输入为已准备好的 Habitat Y-up 场景和 GLB，不需要 `parameters.csv`。

场景与楼梯 GLB 在本地准备。示例使用的六款完整楼梯来自 [Pascal 楼梯资产目录](https://github.com/kruschdev/pascal-plugin-stairs/tree/main/assets/cad)，将所需的 `stair-*.glb` 放入 `data/stairs_glb/`。复现下方固定位置还需要对应的智寓场景。

| 上楼 · 第 66 帧 | 顶部掉头 · 第 119 帧 | 下楼 · 第 198 帧 |
| :---: | :---: | :---: |
| ![逐级上行，两边为金属栏杆](docs/assets/stair-ascent.png) | ![在顶部开始转向，看到前方铺装和竹林](docs/assets/stair-turn.png) | ![沿原梯段中心线下楼](docs/assets/stair-descent.png) |

以上为同一条 10 帧/秒实录。相机在掉头时从俯视 15° 平滑调至 50°，回到梯脚前再抬头。删除示例中的 `stair_descent_pitch_deg` 可保持固定俯角。

默认会为这批无贴图楼梯生成独立的[材质和光照缓存](docs/navigation-scenarios.md#楼梯材质与抗锯齿)，修复立板重叠造成的闪烁。首次录制需要烘焙外观，后续同款模型可以复用。想对比原始 GLB 时，在 `navigation_scenarios` 中设 `stair_render_mode: original`，另选输出目录。

```bash
# 只生成一条 stair_up_down 路线，轨迹会逐级上行、顶部掉头后沿原路下行。
bash scripts/environment/run_validation.sh \
  --config configs/examples/stairs-glb.yaml \
  --single --output outputs/stair-glb-demo
```

在 `outputs/stair-glb-demo/route_0000/` 查看 `navigation_rgb.mp4`、`navigation_poses.json` 和 `validation.json`。路线带有 `stair_up_down` 标签，报告中的 `motion_generation.motion_events` 记录上行、掉头和下行的起止帧。进深小于 0.5 m 的踏面在上下行都必须经过水平中心，进深达到 0.5 m 时允许沿 NavMesh 最短路行走。

- 选择其他楼梯时，将 `navigation_scenarios.stair_placement_anchor` 设为 `null`，并将 `stair_asset_id` 填为目录内 GLB 的文件名（不含扩展名）。两项都为 `null` 时按种子抽取资产和位置。
- 示例按 0.10 m 代理宽度、0.45 m 高度、0.28 m 最大跨阶做中心线采样。批量入口在参数变化时会重新烘焙场景的基础 NavMesh。要复用原有网格，可用独立场景目录。实际底盘请按自身尺寸重新验收。
- 带生成器参数清单的楼梯可用 [stair-up-down.yaml](configs/examples/stair-up-down.yaml)。[楼梯场景说明](docs/navigation-scenarios.md#楼梯逐级往返) 介绍了坐标、碰撞代理和缓存。

### 生成静态双障碍窄路通行或绕行

在所用 YAML 的 `navigation_scenarios` 中启用固定窄路场景。`passage_classification: passable` 生成可安全通行的门洞，轨迹 Tag 为 `narrow_passage_detour`；设为 `bypass` 则生成必须绕行的门洞，Tag 为 `narrow_passage_bypass`。先在 `configs/default.yaml` 中设置：

```yaml
navigation_scenarios:
  enabled: true
  mode: fixed
  fixed_type: narrow_passage_detour
  passage_classification: passable  # 改为 bypass 可生成绕行类
```

然后生成一条窄路路线。`--single` 表示生成一条；`--output` 指定独立结果目录。通行和绕行分别运行一次，并按上面说明切换 `passage_classification`：

```bash
bash scripts/environment/run_validation.sh \
  --config configs/default.yaml --single --output outputs/narrow-passage-pass
```

### 生成动态行人交互

动态交互入口会强制使用差速运动模型，依赖行人 driver、Avatar 资产和已准备好的 Y-up 场景/NavMesh。替换下面的本地资产路径后生成一个行人交互案例：

```bash
conda activate cloudrobo-habitat-gs
export CLOUDROBO_AVATAR_ROOT=/path/to/avatars
PYTHONPATH=. python scripts/obstacles/run_pedestrian_crossing_batch.py \
  --config configs/default.yaml \
  --driver /path/to/pedestrian.driver.pkl \
  --output outputs/dynamic-pedestrian-quick \
  --count 1 --minimum-pedestrians 1 --maximum-pedestrians 1
```

`--count` 设置交互案例数，`--minimum-pedestrians` 和 `--maximum-pedestrians` 设置每个案例的行人数范围；`--config` 选择场景与传感器配置，`--driver` 指向行人动作文件，`--output` 指定结果目录。driver、Avatar 和渲染依赖见[动态行人数据生成指南](docs/dynamic-pedestrian-pipeline.md)。

### 查看结果

所有示例都把结果写入 `outputs/` 下的独立目录。常规批次生成视频、位姿、MCAP、验证报告和汇总页；逐项文件说明、场景准备与环境要求见[部署与运行说明](docs/deployment.md)。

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
| 场景 | `stair_up_down` | 上楼、顶部掉头和下楼，短踏面逐级过中心 | [楼梯逐级往返](docs/navigation-scenarios.md#楼梯逐级往返) |

## 相关文档

- [中文视觉语言导航数据执行计划](docs/vln-data-plan.md)与[开源方案调研](docs/vln-open-source.md)说明拟议的中文路线指令、第一视角对齐、短时轨迹预测和盲走验收方式。
- [部署与运行说明](docs/deployment.md)：环境、场景准备、常用运行方式和输出内容。
- [静态障碍导航场景](docs/navigation-scenarios.md)：障碍场景类型、窄路分类与标签。
- [楼梯逐级往返](docs/navigation-scenarios.md#楼梯逐级往返)：楼梯资产校准、场景 NavMesh 缓存与往返路线配置。
- [动态行人与避障数据生成](docs/dynamic-pedestrian-pipeline.md)：行人数据输入和生成流程。
- [动态行人验证记录](docs/dynamic-pedestrians.md)与[动态避障实验记录](docs/dynamic-avoidance.md)：历史验证条件、结果和限制。
- [轨迹数据格式与标签规范](docs/pose-schema.md)：位姿、视频和轨迹标签格式。
- [可视化结果判读](docs/visualization.md)：路线图、场景图和坐标显示。
- [MCAP 编码基准](docs/mcap-benchmark.md)：编码格式与存储对比。
- [功能修改记录](docs/changelog.md)：主要功能变更。
