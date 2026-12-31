# 室外道路遵从 VLN 数据

本功能实现[中文 VLN 计划](vln-data-plan.md)中的沿路行驶、路侧约束、一次路口决策与停车。自动选路使用导航面、碰撞网格的离地障碍和真实采集坐标。指令由已验证的入口、出口、路侧、禁区与行程生成。高斯画面用于第一视角输入和人工复核。整个生产流程无需视觉模型或语言模型服务。

## 生成与复看

使用项目现有 Habitat-GS 环境、CUDA 和系统 FFmpeg（含 `ffprobe`）。从项目根目录运行。可以先加 `--plan-only` 核对候选，此时不加载高斯渲染器。单场景读取[示例配置](../configs/examples/road-vln.yaml)，批次模式只替换场景与相机目录。

```bash
conda activate cloudrobo-habitat-gs
export LD_LIBRARY_PATH="/usr/local/cuda-12.4/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m scripts.navigation.generate_road_vln \
  --config configs/examples/road-vln.yaml --output outputs/zhiyu-road-vln

# 按统一几何规则批量生成
python -m scripts.navigation.generate_road_vln \
  --scenes data/dongermen data/zhiyu data/xiaochijie --output outputs/road-vln
```

- 打开批次 `index.html` 可按同一种指令并排播放多个地点。进入“逐帧检查”后选择入口，切换不同走法，在相同时间查看第一视角和地图。可以关闭叠加参考路径，点击阶段文字跳到对应帧。
- 地图固定为起步方向朝上。深灰为从碰撞网格提取的离地障碍，紫线是拟合边缘，粗紫线是所选出口的方向参考。虚线表示通道轴线，绿色横线为应穿过的出口，红色斜纹为禁区，蓝点为采集相机，橙线为未来两秒路线。
- “试做选路题”仅显示指令和决策前的画面。选择后展示参考路线。此功能用于看懂指令与发现歧义，尚未评估模型闭环驾驶能力。
- 导出目录中的 `.scene` 是可重建的临时舞台和导航面，保留源场景的原网格。复制结果时可省略 `.scene`，保留所有相对目录。相同配置再次运行会核对路线与文件清单，复用已有完整录像。更换配置、素材或路线时使用新目录。

## 接入新场景

把新地点的目录传入 `--scenes`。目录名作为场景标识，在一个批次中应唯一。目录中需要以下文件。

- `wanda.stage_config.json` 或唯一的 `*.stage_config.json`。舞台使用米制 Habitat Y-up 坐标，前方为负 Z，`collision_asset` 指向已转换的三角网格 PLY，`render_asset` 指向高斯资产。支持相对路径。搬迁后也会在当前场景和同名 `_habitat` 兄弟目录查找同名资产。
- 原始 Z-up 采集相机文件 `cameras.json`，内容为含三维 `position` 的记录数组。可用 `coordinate_system.json` 的 `camera_file` 指定名称。若提供坐标说明，`habitat` 应为 `Y-up`，`source` 为 `Z-up`。

原始 Z-up 场景可先用现有转换脚本准备。在独立空目录运行一次，碰撞网格 `mesh.ply` 支持单精度或双精度三角网格，RGB 可省略。高斯点云为 `point_cloud.ply` 或唯一的 `*.gs.ply`，需满足小端单精度的 62 列三阶球谐布局。转换保持高斯数量，原始相机坐标只在加载时转轴。万达广场示例需额外约 9 GB 磁盘空间。

```bash
python scripts/scene/prepare_gaussian_scene.py \
  --scene data/Wanda_Plaza --out outputs/prepared/Wanda_Plaza
python -m scripts.navigation.generate_road_vln \
  --scenes data/dongermen data/zhiyu data/xiaochijie outputs/prepared/Wanda_Plaza \
  --val-scenes Wanda_Plaza --output outputs/road-vln-four
```

`--val-scenes` 后填一个或多个场景目录名。默认所有场景都分给训练集。指定后，整个地点的所有入口、反向路线、指令改写和窗口都会落在同一集合。程序会检查网格路径、等长网格内容和按毫米取整去重的水平采集点，防止复制或改名造成跨集合重复。重新重建或部分重叠的采集可能躲过这些检查，分组时仍应按真实地点区分。已有数据目录不能直接改换集合。

多场景预检生成 `collection-plan.json`，完整导出生成 `collection.json`。各场景的 `plan.json` 记录候选数、实际地点数、任务与净空，`rejected.jsonl` 记录尝试过的落选原因。地点不足时只保留完整且合格的对照组。没有合格路线的场景会列入批次失败项，程序处理其他场景后返回非零退出码。不会为补齐数量放宽采集距离。

## 怎样确认路口和左右

1. 优先检查最大可通行岛，若合格地点不足再检查其他足够大的连通岛，选取满足地点数最多的一岛。将全岛投影到 10 厘米栅格，用距离变换估计机器人中心的边界余量。真实相机用于筛选采集覆盖，不裁剪道路边界。
2. 每隔 3° 扫描一个方向，寻找三个或四个有净空的扇区，最外层约 1.5 米仍须能区分出口。默认路口探测半径为 6.5 米、直路长 10 米，候选不足时补查 5.5 米半径及 8 米直路。宽空地、短凹口和狭缝不会单凭相机轨迹变成路口。
3. 从原始碰撞网格提取离地 0.17 至 3 米的顶点，降低高处稀疏结构的权重。在路口周围约 10 米内，按四倍角估计墙面主轴，再按二倍角独立估计各支路的方向。各支路都有一致的实测边缘且至少一条偏离主轴超过 10° 时，按各自方向拟合斜交路口。联合搜索交点和各臂角度，沿各臂每隔 25 厘米向左右探测真实边缘。至少一侧要有连续 1.75 米以上的实测边缘、同侧覆盖率达到 43%，并在停车点附近仍能观察到。用这段点独立拟合直线，和道路方向偏差超过 12° 时不采用该边缘。
4. 以入口朝向为基准，偏转不超过 22° 归为直行，53° 至 123° 归为左右转。离开出口后允许横向偏差 20 厘米，停车朝向与通道相差不超过 5°。停车点前方至少再保留 1.5 米同岛可行空间。回放中更长的延伸距离按网格每 5 厘米估计，最多探测 8 米。
5. 直路由双侧截面拟合中线，用平滑曲线从共同起点移到指定路侧并保持。中央三分之一是公共过渡带。靠右时禁止进入左侧区域，反向行驶时左右随车头翻转。路口禁区从其他出口截面向外延伸。按机体半宽保守外扩禁区，逐段检查是否穿越。
6. 复用差速底盘的曲率限速和时间参数化，按最终轨迹每 5 厘米或更密检查 NavMesh，验证各入口的全部走法，并把同组路线互换做反例。将原始 Z-up 相机转换到 Habitat Y-up，逐帧检查最近采集点。示例水平和三维距离上限分别为 1.5 米与 2.1 米。距离约束有利于高斯画质，无法保证视角覆盖或消除漂浮。

### 排除朝向近墙的假出口

只检查停车前方 1.5 米，容易把门口的凹处当成可继续行驶的岔路。程序额外检查停车点前方 3 米、左右各 2 米的横截面。沿行驶方向每 5 厘米采样，横向每 10 厘米采样。要求中心命中真实障碍、前后各 15 厘米范围内的横向障碍覆盖率至少 75%，且能通过底盘净空检查的累计宽度小于 0.5 米，三者同时成立才判为近墙。

这样的短支路可以作为来向，不能作为行驶目标。若某个来向的任一备选出口受阻，整个来向的对照组都不采用。直路同样检查三个目标车道。检查证据保存在 `boundaries.json` 的 `front_barrier` 和 `rejected.jsonl` 中。回放会说明哪些入口背后有横向障碍。

适用于单层、边界清楚的室外通道。角度不明确的岔路、大弯道、宽广场和重叠楼层可能找不到合格路线。网格中的边界可来自墙面、绿篱或护栏，算法不为它们命名。碰撞资产遗漏的细杆、临时车辆等仍需人工复核。当前不推断斑马线、红绿灯或交通规则。

## 训练样本

示例每个场景最多选 2 个路口、2 段直路，入口和反向行驶分别展开。每条路线有两个语言版本。按场景和种子确定句式轮换起点，同一入口的对照路线沿用相同句式。禁令只引用真实存在的其他选项。两条可选路可以说“别进右边的岔路，走另一条路”，三个可选出口则同时指明目标方向。居中路线的第二条指令用同义改写。

四场景示例中，东二门、智寓和小吃街共 54 条训练路线，万达广场保留 16 条验证路线。万达的两个路口都只保留了左右转对照，未生成路口直行。可在 `collection.json` 的 `splits.*.task_counts` 查看各类路线数量，缺少的类型计为零。状态 `geometry_verified` 表示数据通过几何与时间轴复核，尚未进行独立人工盲走或模型训练。

| 文件 | 内容 |
| --- | --- |
| `dataset.json`、`effective_config.json` | 采集约束、数据版本、生成配置、反例核验与统计 |
| `episodes.jsonl` | 相对媒体路径、来源分组、实际帧数、内容摘要与检查结果 |
| `instructions.jsonl` | 中文原文、显式禁令 `explicit_avoid`、提到的禁行方向 `forbidden_mentions`、分句字符区间和观测帧范围 |
| `route_XXXX/` | 无标记的第一视角 MP4、相机位姿、本体位置、几何路径、诊断和清单 |
| `supervision/<episode_id>/` | `motion.npz` 逐帧本体与帧间动作，`steps.json` 任务几何、禁区和出口，路口另附 `boundaries.json` 各臂边缘实测距离、拟合线与夹角 |
| `training/train.jsonl` 或 `training/val.jsonl` | 每个锚点的历史帧索引、局部未来轨迹、距离与转向增量、有效掩码和停止标签 |

字符范围左闭右开。步骤以观测帧号计，帧号从 0 开始，运动区间左闭右开。未来 2 秒按 5 Hz 采 10 个点，最后不足 0.2 秒时保留真实端点，其余空位不参与损失。每个语言版本的最后一帧只有停止监督。

```python
from src.vln.loader import iter_samples

# variant 取 0 或 1 可只加载一种表述。默认加载两种。
# 批次目录和单场景子目录均可直接加载
inputs, target = next(iter_samples("outputs/road-vln"))
print(inputs["instruction_zh"], inputs["rgb"].shape)
print(target["future_local"], target["valid_mask"], target["stop_now"])

# 四场景示例中，默认只读训练场景，显式请求验证集才读万达广场
val_inputs, val_target = next(iter_samples("outputs/road-vln-four", split="val"))
print(val_inputs["instruction_zh"], val_target["stop_now"])
```

加载器只向策略提供中文、13 帧 RGB、历史有效掩码与相对时间。最后一帧是当前画面，最近 2 秒含当前帧取 5 帧，更早每秒取 1 帧，缺失历史用零填充。训练读取不需要 Habitat。训练时把 `target` 留在损失函数侧，禁止输入路线名、世界坐标、剩余帧数、禁区或未来画面。

`future_local` 每行依次为相对于当前车头的前向米数、左向米数、左转为正的相对偏航弧度。`actions` 每行依次为本段有符号水平路程、偏航增量和时长。二者都是 10 × 3，使用同一个 `valid_mask`。行进中可以同时前进和转弯。
