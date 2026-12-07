# CloudRobo 代码架构重构计划

> **For agentic workers:** 执行时按任务逐项验证；本计划只定义方案，不授权开始重构。实施前先使用 `superpowers:executing-plans` 或 `superpowers:subagent-driven-development`。

**目标：** 在保持生成行为、现有命令入口和数据格式兼容的前提下，将 `src/` 收敛为按业务能力组织的包，理清对象所有权和代码坏味道。

**架构：** 不新增 `app/`，CLI 留在仓库外层的 `scripts/` 入口；`src/generation/` 只做业务流程组合，导航、障碍物、仿真、记录、可视化等能力各自归包。行人及其时序、driver、碰撞检查归入 `obstacles/`，机器人控制与避让归入 `navigation/`，Avatar/Habitat 生命周期归入 `simulation/`。不建立 `route_generation.py`、`batch_generation.py`、`dynamic_generation.py` 三个平行流程模块。

**技术栈：** Python、NumPy、PyYAML、Habitat-GS、MCAP 和现有 unittest；默认不引入新依赖。

**依据：** 用户在当前对话中明确要求 `src/` 按业务能力分包、不设 `app/`，并指出 `dynamic` 应按障碍物编排职责归类。本计划还结合当前工作树已经完成的部分迁移进行校正；目录与接口仍待用户复核，不代表已授权实现。

**Spec：** 当前对话及本计划中的架构目标；没有独立设计规格文件。

## 全局约束

- 保持现有 YAML 字段和默认值、命令行选项、对外路径和续跑规则；内部源码目录按本计划迁移，错误类型调整单独注明并测试。
- 固定环境、输入和随机种子时保持路径采样及随机调用顺序；数值差异按基线确定容差，不承诺跨平台位级一致。
- 保持 JSON 字段、坐标系、四元数顺序、时间单位、MCAP 话题、消息类型和编码语义；时间戳等非确定值按语义比较。
- 避免改变底盘约束、运动规划、避障和图像合成算法；行为修复单独记录、评估和验证。
- 当前正式动态批处理已不依赖 `.scratch`，胶囊碰撞函数已有兼容导出；不要重复处理已经完成的工作。
- 保留用户现有改动和数据；禁止默认覆盖输出、重烘焙或删除实验目录。
- 新增和修改的源文件及函数遵循项目中文文件头、中文说明和现有测试惯例。
- 每个任务记录其适用检查和结果，再进入依赖它的任务；环境不可用时明确阻塞的验收，不以未执行的检查代替通过。提交由执行阶段另行决定。

## 主要回归风险

1. 种子消费顺序改变：固定批次比较采样结果、路线及标签。
2. 相机、机器人、地面坐标混淆：检查起终点、相机高度、Y-up 和 xyzw。
3. 录制失败或复用 simulator：验证 writer 完成/中止与临时障碍释放。
4. 旧配置或旧产物续跑：覆盖 MCAP 和非 MCAP 模式、配置不一致与损坏文件。
5. 场景和环境缺失：CPU 测试与 Habitat-GS/GPU/资产测试分开报告，不把跳过视为通过。

## Review Focus

1. 场景资产或 NavMesh 缺失、`--bake-only`、`--skip-bake` 和 bake 失败：命令只写入明确允许的路径，不覆盖输入资产，错误能定位到具体资源。任务 0、任务 6 覆盖；同时记录现状：`run_batch()` 在 NavMesh 缺失/过期时仍会 bake，`--skip-bake` 目前只传给每条 `run_one()`，不阻止批次预烘焙。重构先用测试冻结此行为，若要纠正 flag 语义须作为独立行为变更审查，不混入纯结构迁移。
2. 相机先验关闭、先验存在但密度过滤关闭、先验存在且密度过滤开启：无先验时不筛选并报告“先验关闭”；配置启用了先验但文件缺失或损坏时失败，不能伪装成无先验。有先验时保留现有密度统计 report 字段；密度过滤开关只控制路线岛筛选，`camera_trajectory_density_comparison` 只控制图像产物，二者相互独立。任务 3、任务 5、任务 9 覆盖。
3. 外部传入 Simulator 与流程自建 Simulator：前者不由路线流程关闭，后者无论成功还是异常都关闭，临时障碍两者都清理。任务 5 覆盖。
4. 视频关闭失败、MCAP 完成失败、帧循环中断和部分产物残留：不能发布可续跑的成功 manifest；清理失败不得遮蔽原始错误。任务 5、任务 7 覆盖。
5. 动态候选“不可行”与程序错误：行人没有碰撞、绕行通道不足可以进入有界重采样；数据损坏、形状错误和资源错误必须尽快抛出。任务 3、任务 4、任务 7 覆盖。

## 现状复核结论

- 当前工作树已经有一部分规范业务包和旧路径兼容转发；后续任务必须先确认 canonical module，再移动剩余实现，不能再次复制 `planning`、`motion`、`mcap` 或 `visualization`。
- `src/recording/mcap.py::NavigationMcapWriter.finish()` 当前底层 `writer.finish()` 只调用一次；不把“重复 finish”列为缺陷。真正需要设计的是 MCAP 与视频的联合提交语义。
- `src/pipeline.py` 中合成障碍和场景障碍的两段净距检查输入不同；保留两段验证，但抽取公共的“轨迹点到障碍中心的最小水平距离”纯函数，避免未来复制公式。
- `src/pipeline.py` 的密度报告逻辑有不可达 `else`；相机先验存在时，即使过滤关闭也会无条件计算统计。先固定“过滤”和“比较图”两个独立开关的语义，再修改。
- 批次 sensor 构造目前在 `src/batch.py` 内，`pipeline.py` 又单独构造路线 render sensor；二者参数同源但 sensor 集合和创建时机不同，不能未经需求核查就强行统一成同一个 sensor list。由 `simulation.sensors` 共享 camera/depth/topdown 规格构造，调用方按用途明确选择 sensor 组合。
- `pipeline.py` 计算 camera `fy` 时使用 `camera["width"]`，当前看起来与常见针孔内参公式不一致；这是潜在行为问题而不是结构重构的自动修复项。先补当前值的兼容测试并记录现有产物，再由用户/独立缺陷任务决定是否修复，不能悄悄改动。
- `src/cli.py` 已不再承载原批次实现，但仍在模块顶层导入 `src.batch`；`src/batch.py` 仍是真实批次实现并在模块导入时加载 Habitat、构造 sensor。两者都不是最终兼容 facade。
- `src/obstacles/orchestration.py` 仍是单文件，目标 `orchestration/` 包会发生文件/目录冲突；必须按迁移顺序处理，不能直接 mkdir。
- `src/avoidance.py` 和 `src/navigation_scenarios.py` 通过修改 canonical 模块再设置 `sys.modules` 暴露旧符号，兼容层有跨包污染；后续应改成显式 facade，并保留旧 monkeypatch 的已验证语义。
- `src/pipeline.py::_copy_route_config` 只复制顶层及 `navigation_scenarios`，是“调用方配置不会被修改”的脆弱实现；应由不可变生效快照或明确的深复制边界替代。
- `src/dynamic_avoidance_batch_core.py` 有重复文件头说明；当前 `src/dynamic_avoidance.py` 只发现一处 matplotlib 延迟导入，不再把“重复 matplotlib 导入”作为既定缺陷，迁移后重新扫描即可。

## 全项目目标结构与边界

继续使用 `src` 作为导入包，不新增 `src/wanda_nav/` 或 `app/`。CLI 属于仓库入口，不是业务包；最终参数解析与命令分发由 `scripts/` 中的入口承担。`src/` 根目录最终只保留 `__init__.py` 和迁移期兼容转发（且兼容转发有明确移除条件），业务实现统一进入按能力命名的包。

```text
src/
  config/                  配置加载、校验和生效快照
  core/                    跨包数据契约、坐标约定和纯几何
  generation/              生成流程、批次与续跑、用例级编排
  navigation/              路线、运动学、运动原语、机器人控制/避让
  obstacles/               障碍资产、放置、行人、碰撞与场景编排
    pedestrians/           driver、变换、交会时序、胶囊净距
    orchestration/         静态障碍/行人场景组合；不建 dynamic 包
  simulation/              Habitat-GS 场景、NavMesh、传感器、会话、Avatar
  recording/               MCAP、视频、轨迹记录和产物索引
  visualization/           俯视图、叠加图和结果刷新
scripts/                   命令入口、场景准备、诊断、渲染、工具、环境维护
configs/                   YAML 路径和 examples 保持稳定
 tests/                    按 unit/integration/system 依赖层级渐进整理
docs/                      使用、部署、架构、诊断和历史计划
third_party/               外部代码来源、补丁和构建说明
data/ outputs/ .scratch/    本地输入、结果与隔离实验；不随源码迁移
```

`generation/` 是业务能力（生成数据集/用例），不是通用 `app/` 层。它只协调其他能力，不实现导航算法、障碍几何、Habitat 对象管理或 MCAP 编码。单路线和批次是同一生成能力的执行范围，不建立平行的 `route_generation.py`、`batch_generation.py`；行人动态不是顶层流程包，driver/运动/碰撞归 `obstacles/pedestrians/`，跨能力行人场景组装归 `obstacles/orchestration/`，案例流程组合归 `generation/cases/`。

### `src/` 目标文件地图

下表是建议的稳定职责边界。先就地审计已有规范模块，按职责迁移实现；不得为建立目录而复制同一实现或预建无行为的空文件。

```text
src/
├── config/
│   ├── loader.py                 # YAML 加载、字段校验、项目相对路径解析（已有）
│   └── snapshot.py               # 带原注释的逐路线生效配置快照；从 generation/batch 拆出
├── core/
│   ├── types.py                  # 小而稳定的跨能力 DTO：轨迹帧/轨迹/行人轨迹/结果引用
│   ├── errors.py                 # navigation 与 obstacles 共用的 CandidateRejected
│   ├── coordinates.py            # Z-up/Y-up、单位和 heading/quaternion 纯转换
│   └── geometry.py               # 被两个以上能力使用的纯几何（已有基础能力）
├── generation/
│   ├── workflow.py               # 单路线阶段组合；run_route 是业务 API
│   ├── batch.py                  # 批次、seed、输出目录与失败汇总（从 src/batch.py 迁入）
│   ├── resume.py                 # 完成判断及必需产物策略（从 src/batch.py 拆出）
│   ├── report.py                 # validation/report 字段组合；不负责 MCAP/JSON 编码器
│   ├── errors.py                 # 案例级重采样异常；不被低层能力导入
│   ├── types.py                  # NavigationCommand、CaseContext、BatchResult 等业务 DTO
│   └── cases/
│       └── pedestrian_crossing.py # 行人交会案例端到端协调、案例级重试
├── navigation/
│   ├── planner.py                # NavMesh 路线选择和规划协调（已有）
│   ├── camera_prior.py           # cameras.json、吸附缓存、缓冲区和密度统计（已有）
│   ├── route_sampling.py          # NavMesh 候选采样、站位投影和路线重采样
│   ├── trajectory.py              # 轨迹时间参数化入口及运动诊断
│   ├── motion.py                  # 基础速度规划/运动学（已有）
│   ├── motion_primitives.py       # 曲线、掉头、复合动作（已有）
│   ├── avoidance.py               # A* 静态障碍绕行（已有）
│   ├── avoidance_candidates.py    # 动态障碍下的机器人路线候选与验收
│   └── controllers/
│       └── dwa.py                 # 动态窗口机器人控制；不读取行人 driver 文件
├── obstacles/
│   ├── asset_geometry.py          # OBJ/GLB 尺寸与落地变换（已有）
│   ├── placement.py               # 障碍采样及放置（已有）
│   ├── scenarios.py               # 场景类型、随机权重和标签规则（已有）
│   ├── pedestrians/
│   │   ├── driver.py              # driver 结构读取/验证，明确仅接受可信 pickle
│   │   ├── transform.py           # 根轨迹、关节矩阵和胶囊一致变换
│   │   ├── crossing.py            # 交会里程、起播时间与多人 track 构造
│   │   └── collision.py           # 胶囊净距、时序插值和首次碰撞时刻
│   └── orchestration/
│       ├── static_scenarios.py    # 多静态障碍局部绕行和障碍场景组合
│       └── pedestrian_crossing.py # 多行人场景的障碍描述组合，不创建 Avatar
├── simulation/
│   ├── scene.py                   # stage/场景资源路径与只读输入上下文
│   ├── navmesh.py                 # NavMesh 设置、缓存和烘焙（已有）
│   ├── sensors.py                 # RGB/Depth/topdown sensor 规格构造
│   ├── session.py                 # Simulator 创建、借用/自建所有权及关闭
│   ├── obstacles.py               # Habitat 刚体/网格创建和清理（已有）
│   ├── avatars.py                 # GaussianAvatar 加载、时间更新和释放
│   └── capture.py                 # 仿真观测采集适配；不完成视频或 MCAP
├── recording/
│   ├── mcap.py                    # MCAP Writer、topic/schema 与逐帧写入（已有）
│   ├── cdr.py                     # ROS CDR/Protobuf 字节编码（确认边界后从 mcap.py 拆）
│   ├── video.py                   # 视频 writer/FFmpeg 生命周期
│   ├── manifest.py                # JSON 原子写入、路线/批次产物索引（已有）
│   └── trajectory_recorder.py    # MCAP+视频的事务语义与成功/中止（已有）
└── visualization/
    ├── topdown.py                 # 底图、投影、NavMesh 与轨迹叠加（已有）
    └── refresh.py                 # 从已生成结果刷新可视化（已有）
```

### 关键长流程拆分边界

| 当前代码 | 目标文件/职责 | 精确输入、输出与所有权 |
| --- | --- | --- |
| `src/cli.py::main`、`scripts/validate_navigation.py` | `scripts/navigation/validate_navigation.py`：参数解析、配置加载、NavMesh/批次/可视化分发；`scripts/validate_navigation.py` 仅保留薄包装 | 保持已有选项、默认路径、帮助文本和退出码；脚本入口可从仓库外运行；项目根目录从 `src.config.loader.ROOT` 取得，不依赖移动后变化的 `__file__.parents`；`src.cli` 仅在兼容期委托 canonical script，不保留第二份 parser 或批次导入 |
| `src/pipeline.py::run_one` | `generation/workflow.py::run_route(request: RouteRequest, config, simulator: Simulator | None = None) -> GenerationResult`；旧 facade 保留 `run_one(args, config, render_sim=None)` | 输入 RouteRequest/config/可选借用 Simulator；输出路径及原有 report/artifact；不直接维护传感器 spec、writer 编码细节或重复算法 |
| `pipeline.py` 的 stage、collision asset、NavMesh 创建/缓存 | `simulation/scene.py`、`simulation/navmesh.py` | 输入 scene directory/config，返回解析后的场景资源和 navmesh path；由单一 `ensure_navmesh` 决定缓存复用或烘焙；只写配置确定的目标，不移动/删除输入资产 |
| `pipeline.py` 的路线、运动轨迹、相机先验 | `navigation/planner.py`、`camera_prior.py`、`route_sampling.py`、`trajectory.py` | 输入 pathfinder/config/seed；返回路线、frames、诊断；保持相同随机对象、消费顺序、时间戳、坐标和旧阈值 |
| `pipeline.py` 的静态/场景障碍采样与路径调整 | `obstacles/placement.py`、`obstacles/orchestration/static_scenarios.py`、`navigation/avoidance.py` | 障碍描述由 obstacles 持有；机器人路线规划由 navigation 持有；最后用独立验收结果拒绝净距不合格轨迹 |
| `pipeline.py` 的相机密度、图形输出 | `navigation/camera_prior.py` 统计 + `visualization/` 绘制 | 先固定“先验关闭/先验文件错误/过滤开关关闭/比较图开关关闭”语义；绘图不能改变采样和随机状态 |
| `pipeline.py` 的 sensor 构造、Simulator 和临时对象 | `simulation/sensors.py`、`simulation/session.py`、`simulation/obstacles.py` | sensors 返回可测试规格；session 区分创建者和借用者；临时对象通过 cleanup 注册或明确的 try/finally 拥有并确保一次清理 |
| `pipeline.py` 的帧循环、图像合成与 writer 调用 | `simulation/capture.py` 采集 + `recording/trajectory_recorder.py` 写出 | 帧循环只将同步的时间、RGB、Depth、位姿交给 Recorder；采集不调用底层 Writer 的内部实现 |
| `pipeline.py` 的 tags、JSON、validation、manifest | `generation/report.py` 组合领域字段 + `recording/manifest.py` 编码落盘 | 输出字段/文件名/单位/坐标/标签保持；成功 manifest 在必需输出全部关闭成功之后生成 |
| `src/batch.py::run_batch` | `generation/batch.py` + `generation/resume.py` + `simulation/sensors.py/session.py` | batch 只做批次 seed/续跑/失败汇总；resume 决定文件完整性；传感器与 Simulator 生命周期归 simulation |
| `scripts/run_dynamic_avoidance_batch.py::run_case` | `generation/cases/pedestrian_crossing.py` | 输入路线配置和 case 选项；输出 case 产物与报告；只组织能力调用，不重写几何/控制/渲染/MCAP |

`run_one` 的阶段顺序必须明确为：解析输入与配置 → scene/NavMesh 准备 → 路线及运动轨迹 → 障碍场景编排及机器人绕行 → 运动学/净距/相机缓冲验收 → 纯文件可视化及数值产物 → 配置 RGB/Depth/topdown sensor 并取得或创建渲染 session → Gaussian topdown 与同步帧采集/录制 → 关闭 writer 和本地资源 → validation/manifest 最终发布。Gaussian topdown 属渲染，不归纯文件可视化；如果需要 topdown sensor，应在创建或复用 session 前配置。`--bake-only` 由命令层直接调用 NavMesh 能力；烘焙可创建无渲染器的专用 Habitat Simulator，但不得创建 RGB/Depth/topdown sensor 或渲染 session。传入共享 simulator 时不得由单路线流程关闭它。

### 动态行人能力迁移映射

| 当前位置 | 目标位置 | 公开能力/边界 |
| --- | --- | --- |
| `src/dynamic_pedestrians.py::load_driver` | `obstacles/pedestrians/driver.py` | `load_driver(path) -> PedestrianDriver`；验证帧数、矩阵和 capsules；只反序列化可信本地产物 |
| `dynamic_avoidance_batch_core.py::sample_crossing_stations` | `obstacles/pedestrians/crossing.py` | 固定 seed 的交会里程抽样；保持端点余量、间距与 500 次搜索行为 |
| `dynamic_avoidance_batch_core.py::resample_polyline` | `navigation/avoidance_candidates.py::resample_route_xyz` | 当前动态候选路线重采样要求保留等距 station 网格语义；与 `navigation.motion_primitives.resample_polyline`（按 `ceil(total/spacing)` 均分并过滤重复点）规则不同，不能简单合并或复用同名函数 |
| `align_driver_segment`、`remap_driver_to_crossing`、`_transform_driver_to_crossing` | `obstacles/pedestrians/transform.py` | 根节点、joint_mats、proxy_capsules、navmesh_path 同步变换；不负责读取/写入路径 |
| `_write_crossing_driver`、`_driver_specs` | `obstacles/orchestration/pedestrian_crossing.py` | 从源 driver 和路线构造 track/spec/诊断数据；文件 IO 由明确调用边界负责，不创建 simulator |
| `minimum_capsule_clearance`、`_capsule_clearance_series`、`_evaluate` | `obstacles/pedestrians/collision.py` | 帧/时间插值、碰撞首时刻、最小净距；明确无重叠时间窗和首末帧语义 |
| `dynamic_avoidance.py::_step/_predict/_controller/run_controller` | `navigation/controllers/dwa.py` | 输入机器人状态、参考路线和抽象碰撞查询；返回状态与控制诊断，不做报告/CSV/CLI |
| `dynamic_avoidance_batch_planning.py::_make_lateral_detour/_candidate_states/plan_avoidance` | `navigation/avoidance_candidates.py` | 输入 baseline 和 `PedestrianTrack`，返回候选与拒绝指标；不拥有写文件/仿真资源 |
| `dynamic_avoidance.py::_trajectory_metrics` | `generation/cases/pedestrian_crossing.py` 或 `generation/report.py` | 用导航/碰撞返回结果汇总验收指标，不重复执行规划或直接绘图 |
| `dynamic_avoidance.py::run_experiment/main` | 固定起终点对照实验与报告逻辑保留在旧模块供兼容 CLI 使用，DWA 控制/碰撞实现迁入 `navigation/controllers/dwa.py`、`obstacles/pedestrians/collision.py` | 不等同于 `scripts/run_point_to_point_avoidance.py`，不强行合并两种不同实验；`python -m src.dynamic_avoidance` 在兼容期仍能运行，后续另行决定 CLI 移出 `src/` 的版本 |
| `src/dynamic_avoidance_helpers.py` | 当前仓库没有引用；相机状态插值由 `scripts/render_dynamic_avoidance_camera.py` 继续持有其渲染命令所需逻辑，retry args 归 `generation/cases/` | 先确认仓库外调用；无调用且无兼容承诺才可删除，否则留 facade；不能保留混合 helper 垃圾抽屉 |
| `scripts/run_dynamic_avoidance_batch.py::_simulator`、Avatar manager/update | `simulation/avatars.py` + `simulation/session.py` | 持有 Avatar/SIM 生命周期，验证 Avatar 数量失败时仍关闭已创建 Simulator |
| `scripts/run_dynamic_avoidance_batch.py::_write_mcap` | `simulation/capture.py` + `recording/trajectory_recorder.py` | 同一帧时间戳/位姿喂给 RGB、Depth、video、MCAP；不得双重维护 finish/abort |
| `scripts/run_dynamic_avoidance_batch.py::main` | 新的薄命令入口 + 旧路径兼容 wrapper | help、参数默认值、环境变量和退出码有快照测试；不从业务脚本导入私有函数 |

**脚本职责切分补充：** 任务 7 的 `PedestrianCrossingCase` 只协调单案例业务；`scripts/obstacles/run_pedestrian_crossing_batch.py` 拥有命令 parser、批次遍历、输出目录冲突处理和 CLI 退出映射。头像场景配置 JSON 的构建仍由既有 `scripts/people/render_gamma_avatars.py::write_dataset` 提供；单案例能力可调用它作为命令工具，但不得让 `src/generation` 反向导入 `scripts`。应先把该配置构建逻辑移至 `simulation.avatars`（保留脚本薄 wrapper）或让 generation 注入一个 `write_dataset` port，并用 CPU 测试验证二者之一，不能留下 generation→scripts 依赖。Gamma driver 的 retarget/render 独立命令仍属于 scripts。不得把一行命令包装也当业务能力强行移入 `src/`。

### 其他仓库目录边界

| 范围 | 目标 | 兼容/安全约束 |
| --- | --- | --- |
| `scripts/` | 按 `scene/`、`navigation/`、`obstacles/`、`rendering/`、`tools/`、`environment/` 分类命令；可保留命令专属编排和单次数据转换，供多个入口复用的业务算法必须进入 `src/` | 旧路径保留薄包装；脚本子目录显式成为 package；验证参数转发、cwd 在仓库外启动、help、退出码、环境变量和文件副作用 |
| `tests/` | 默认保留现有根级测试；先按依赖类别标注，只有目录/发现机制能明显降低维护成本时才移动 | 任何移动前后比较完整 unittest test id 集合和数量；保持 `PYTHONPATH=. python -m unittest discover -s tests -v` 能收集，避免重复收集 |
| `configs/` | 只盘点 YAML 重复、差异和有效配置 | 保持字段、默认值、中文注释、相对路径、config digest；不强加 YAML 继承依赖 |
| `docs/` | 更新源码路径、正式入口、能力边界、动态行人流程和验证说明 | 历史计划保持历史记录；逐项核实 Markdown 链接 |
| `third_party/` | 记录外部代码来源、补丁及构建条件 | 不自动 clone、安装、升级或改写外部源码 |
| `data/`、`outputs/` | 定义场景、缓存、输入和生成结果边界 | 只读核查；不移动/覆盖/删除/重烘焙已有数据 |
| `.scratch/` | 分 feature 保存基线/实验/复现材料 | 正式源码不得 import `.scratch`；不得复制敏感输入 |
| 依赖与环境 | 记录 Python/Habitat-GS/CUDA/FFmpeg/lock 对应关系 | 架构迁移不顺手升级依赖，GPU 验收缺资源则标未执行 |

### 依赖规则

- `scripts → generation/navigation/obstacles/simulation/recording/visualization`；`src/` 业务模块不得反向导入 `scripts/`。脚本可有命令专属适配和编排，但可复用算法不留在脚本。迁移期只有 `src.cli` 兼容入口可延迟委托 canonical script parser；业务包和新脚本均不得依赖 `src.cli`。
- `navigation` 的动态候选只依赖 `core.types.PedestrianTrack` 数据契约和注入的 NavMesh 查询接口；`obstacles` 不依赖 navigation planner；二者组合由 generation orchestrator 完成。
- `simulation` 是 Habitat-GS 适配和生命周期边界，不依赖 generation；`recording` 不创建 Simulator；`visualization` 不决定路线与随机采样。
- `core` 不依赖 Habitat、脚本、配置文件格式或输出格式；只有被跨能力共享的数据才进入 core，局部 DTO 留在各自包内。
- 可选依赖采用函数内导入或小接口注入；在隔离子进程验证纯 `core/config/obstacles` 导入不加载 Habitat。PathFinder 行为须通过 query adapter 或注入对象使用，不把具体 Habitat 类型塞进核心几何。

### 兼容迁移原则

- `src.planning`、`src.motion`、`src.motion_primitives`、`src.avoidance`、`src.navigation_scenarios`、`src.mcap_output`、`src.output_manifest` 及旧 `src.dynamic_*` 模块先保留为兼容转发层；`src.pipeline`、`src.batch` 迁入后只保留调用转发。覆盖仓库现有公开导入及生产代码实际使用的私有接口，移除兼容层另行决定。
- 简单地从新模块重新导出函数，不会让函数内部的全局变量和测试补丁自动指向旧模块。迁移前清点旧路径上的 `patch` 和可变全局状态，例如 `tests/test_motion_primitives.py` 中的 `src.planning._shortest_path`，以及 `tests/test_camera_trajectory_prior.py` 中的 `_SNAPPED_CANDIDATE_CACHE`。对外承诺的旧调用行为须保留；测试补丁在迁移时改为作用于实际使用该依赖的模块，并验证兼容层和新入口共享正确的缓存实例。
- `src.visualization` 已是 canonical 包，旧 `src/visualization.py` 已删除；它不属于旧根模块 facade 清单，也不再描述或执行“旧模块转换成包”。只审计包级公开/私有兼容导出、缓存对象身份和调用方 patch 位置，覆盖现有 `from src.visualization import ...` 用法。
- 当前脚本对旧入口的实际引用须按清单逐个切换至规范 API：`scripts/run_dynamic_avoidance_batch.py` 的 `dynamic_pedestrians`→`obstacles.pedestrians.driver`、`mcap_output`→`recording.mcap`/`trajectory_recorder`、`motion_primitives`→`navigation.motion_primitives`、`planning`→`navigation.planner`/`config`、`dynamic_avoidance_batch_core`→`obstacles.pedestrians` 与 `navigation.avoidance_candidates`、`dynamic_avoidance_batch_planning`→`navigation.avoidance_candidates`、`dynamic_avoidance` 碰撞私有函数→`obstacles.pedestrians.collision`；`scripts/render_dynamic_avoidance_camera.py`、`scripts/generate_rich_motion_preview.py`、`scripts/render_rich_motion_preview.py`、`scripts/generate_point_to_point_collision.py`、`scripts/run_point_to_point_avoidance.py` 按相同能力边界迁移。维护 `architecture-inventory.md` 中的完整 import 矩阵；每次迁移都须清零对应旧引用或注明仍保留的兼容 wrapper。`scripts/people/validate_gamma_drivers.py` 和 `scripts/people/render_occlusion_demo.py` 也分别迁移碰撞/MCAP 引用。
- 新脚本逐步分组时保留旧路径包装；先清点 README、Shell、配置及测试中的调用，再验证参数、退出码及结果。
- 文档与配置路径变更先扫描所有引用；不因此自动迁移历史数据、用户资产或实验目录。
- 迁移 `resolve_path` 前明确项目根目录的计算方式：移动 `__file__` 会改变 `parents` 层数；同一相对路径必须继续解析到原项目根目录，覆盖仓库外工作目录和符号链接等实际支持的调用方式。
- 对外导入兼容包括函数签名、异常与副作用；`pickle` 或其他持久化数据是否包含旧 Python 模块路径需先调查，发现此类数据时记录兼容措施。

### 对象化设计与职责

对象只用于承载稳定的数据契约、需要复用的状态或必须释放的资源。下列名称和签名是执行时的设计目标，先核对现有调用再确定，避免创建只包装一个函数的类：

| 对象 | 主要职责与建议接口 | 所有权和边界 |
| --- | --- | --- |
| `TrajectoryFrame` | 数据类：`ground_position`、`yaw`、`timestamp_s` | `ground_position` 始终是 Habitat Y-up 导航地面锚点；不混入 AgentState 抬高位置或相机世界位置 |
| `Trajectory` | 保存有序帧及必要的运动事件 | 帧内容和时间顺序有明确约束；不承担文件写入 |
| `PedestrianDriver` | 数据类：`transl[T,3]`、`joint_mats[T,55,4,4]`、`proxy_capsules[T,54,7]`、`navmesh_path[N,3]`、`fps`、可选 `global_orient` / 元数据 | 仅作为内存 DTO；读取/写出层仍处理原键名 mapping，可信 pickle 数据继续读成旧字典格式，Avatar 写回也转回旧键名 mapping，绝不把 DTO 类实例 pickle 为新格式 |
| `PedestrianTrack` | `capsules[T,C,7]`、`root_xz[T,2]`、`fps`、`time_begin_s`、`identifier` | `time_begin_s` 是 episode 绝对起播时刻；数组以只读借用或显式 copy 传递，跨边界不允许不声明地改写 |
| `AvoidanceCandidate` | `states[T,5]`、`timestamps[T]`、验收指标和拒绝原因 | 由 navigation 产生；仅表示机器人候选，不依赖 Avatar/driver 文件或 MCAP |
| `CapturedFrame` | `timestamp_s`、RGB、可选 depth、`camera_position`、`xyzw` | 帧缓冲区为单帧借用；Recorder 写完不保留仿真端可变缓冲区引用 |
| `GenerationResult` | 保存路线、轨迹、诊断及输出引用 | 只包含阶段之间实际共享的数据，不复制整份配置或完整图像 |
| `SceneContext` | 保存场景配置、NavMesh 路径和相关上下文 | 路径查找和资源加载规则集中；不把所有业务逻辑放进对象 |
| `CaseContext` | `case_id`、seed、不可变案例配置、case output 路径和 resample index | 每次重采样从原始 args/config 派生；不修改调用方 `Namespace` 或配置字典 |
| `BatchResult` | `completed`、`failed` 路线/案例引用及 manifest 路径 | 只表示结构化执行结果；CLI 再映射成当前退出码、控制台输出与 failure 文件 |
| `RouteRequest` | 单路线输出目录、路线 seed/index、场景路径及渲染选项 | canonical 单路线 API 输入；配置内容仍由配置能力读取并校验 |
| `NavigationCommand` | 配置路径、场景/输出路径、路线数量、续跑/烘焙/可视化 flags | 由脚本 parser 转换；canonical generation API 不接收 `argparse.Namespace`，兼容 facade 负责旧 Namespace 转换 |
| `BatchOptions` | 路线数、起始 seed、force/resume、输出路径、single 等已解析选项 | generation.batch 的核心输入，不依赖 argparse |
| `SimulatorSession` | `__enter__`/`__exit__` 管理仿真器和临时场景对象 | 区分内部创建与外部传入；外部资源不由本对象关闭 |
| `TrajectoryRecorder` | 提供帧写入、成功结束和异常中止 | 组合现有 `NavigationMcapWriter` 与视频输出，不重复实现 MCAP 编码 |
| `GenerationPipeline` | 接收明确依赖并编排单路线生成 | 在确有多种调用或资源复用需求时引入；否则保留分阶段函数 |

对象与旧表示之间的迁移边界：现有 `build_motion()`、`build_rich_motion()` 和动态批处理公开调用继续返回 `(position, yaw, timestamp)` tuple/list，不能在迁移 DTO 时隐式改变其类型、解包方式或帧顺序。现有 `build_motion()` 输出 position 是 NavMesh 地面锚点；`pipeline.run_one()` 在应用 `camera_anchor_height_m` 后才将其变成 Habitat AgentState 原点；相机世界位置还需叠加 `camera_height_m - camera_anchor_height_m`。`navigation/trajectory.py` 提供显式适配函数 `trajectory_from_legacy_frames(frames) -> Trajectory` 与 `legacy_frames_from_trajectory(trajectory) -> list[tuple[np.ndarray, float, float]]`，以及 `agent_position_from_ground(ground_position, anchor_height_m) -> np.ndarray`、`camera_position_from_agent(agent_position, camera_offset_m) -> np.ndarray`。适配函数默认接收/产生地面锚点；AgentState/camera 转换只能由命名明确的转换完成。先在 `generation.workflow` 等新跨能力边界使用 DTO；旧 `build_motion` 的参数和返回值在兼容周期内不变；适配器不得复制或改写 NumPy 位置数组，除非调用方明确要求复制。

DTO 校验约束：时间戳单位均为秒，导航 `TrajectoryFrame.timestamp_s` 是相对路线时间，`PedestrianTrack.time_begin_s` 使用 episode 绝对时钟；MCAP 由 recorder 加上 UTC generation start 转成 Unix 纳秒；禁止把相对时间误当 UTC。地面导航锚点、Habitat AgentState 原点和相机世界位置分开命名：frame tuple 在 `build_motion` 输出时是地面锚点，单路线流程抬高后才是 AgentState 原点；`navigation_poses.json` 和 MCAP `/trajectory/pose` 的 `position` 实际写相机世界位置，迁移时通过显式 camera transform 转换，不能直接把 DTO 的 `ground_position` 写入既有 pose 字段。四元数外部格式保持 `xyzw`，Habitat 内部旋转适配放在 `coordinates.py`。

数据类是否不可变要按 NumPy 数组的实际复制成本和调用方式评估；不能因为 `frozen=True` 就假定数组内容不可修改。异常关闭、重复关闭、factory 初始化失败、外部 simulator 所有权和写入中断均需由任务 3、5、7 的测试覆盖。

`SimulatorSession` 工厂契约固定为 `SimulatorSession(*, external=None, factory=None, cleanup_callbacks=())`，其中 `factory: Callable[[], Simulator]`，`__enter__() -> Simulator`，`register_cleanup(callback: Callable[[], None]) -> None`，`close() -> None`，`__exit__(exc_type, exc, tb) -> bool`：external 存在时优先借用且不调用 factory；external 与 factory 同时提供不报错，以 external 优先并可记录诊断；均缺失则 `ValueError`。Simulator 在构造器中由 factory 创建；factory 抛错时不调用 close，创建成功后才标记 owns。cleanup callback 按注册逆序执行，再关闭自有 Simulator；外部 Simulator 仅清理本 session 注册的临时对象，不关闭仿真器。`close()` 幂等；无业务异常时传播首个清理异常，已有业务异常时保留原异常并记录清理错误，不能以清理错误遮蔽原错误。

候选失败的异常边界固定为 `src/core/errors.py::CandidateRejected(reason: str, metrics: Mapping[str, float] | None = None)`（表示一个规划/场景候选不可行，可由 navigation、obstacles 抛出，generation 捕获）和 `src/generation/errors.py::CaseResampleRequested(case_id: str, attempts: int, last_reason: str)`（表示当前案例应从原始配置重新采样，只由 generation 层创建/捕获）。navigation、obstacles、simulation 不得导入 generation。输入损坏、资源缺失、shape/数值契约错误、写入失败及未预期程序错误继续使用 `ValueError`、`OSError` 或原始异常，不得包装成候选失败。达到重试上限时 generation 抛出带有最后候选原因和尝试次数的 `CaseResampleRequested`。

### 代码坏味道与处理清单

| 优先级 | 坏味道及证据 | 重构动作 | 验收位置 |
| --- | --- | --- | --- |
| P0 | 配置校验曾依赖 `assert`（当前 `src/config/loader.py` 已改为 `_check`/`ValueError`） | 不回退；补充 `python -O` 非法配置回归，任务 2 审计其他外部输入 | 任务 2 |
| P0 | `src/pipeline.py::run_one` 同时规划、渲染、记录和清理 | 按阶段拆分并显式管理资源；保留原入口 | 任务 5 |
| P1 | 旧 `src.planning` 曾同时负责配置、相机先验和多类规划；当前已部分转发至 navigation | 继续将配置移到 config、相机先验留在 `navigation.camera_prior`、采样/轨迹拆到 navigation 子模块；保留旧公开导入 | 任务 1、2、3 |
| P1 | 配置字典和 `(position, yaw, timestamp)` 元组跨多层传递，字段语义隐含 | 只对跨阶段边界引入类型，明确相机与机器人坐标 | 任务 3 |
| P1 | NavMesh 参数在 `src/cli.py`、`src/pipeline.py`、`src/batch.py` 分别决定“何时烘焙/如何构造” | 统一 `simulation.navmesh` 的设置、缓存和 `ensure_navmesh` 决策；CLI/batch 只调用 | 任务 2、5、6 |
| P1 | 两个 `resample_polyline` 的规则不同但名称相同 | 先补对照测试；按需保留不同策略并明确命名 | 任务 2 |
| P1 | 动态脚本从其他模块导入 `_make_lateral_detour`、`_capsule_clearance_series` 等私有函数 | 识别真实公共能力并迁移到 `navigation.avoidance_candidates` / `obstacles.pedestrians.collision` 的公开接口，兼容旧调用 | 任务 3、4、7 |
| P1 | 规划流程中存在多处 `except RuntimeError`，部分候选失败被当作回退 | 区分预期不可行与意外错误；先记录现有回退语义，再按场景使用明确异常或结果 | 任务 4；不能笼统取消回退 |
| P2 | `navigation.camera_prior` 存在模块级 `_SNAPPED_CANDIDATE_CACHE`，旧 `planning` 与其共享 | 固定源文件 stat、NavMesh 路径、吸附限制和容量键；迁移后优先评估显式批次 cache/session，未证明收益不扩大全局状态 | 任务 1、3 |
| P2 | `src/pipeline.py`、`src/cli.py` 混合计算、输出和 `print` | 将进度报告从计算边界抽离；维持现有 CLI 输出语义或记录变化 | 任务 5、6 |
| P2 | `src/dynamic_avoidance_batch_core.py` 存在重复文件说明，动态模块职责交叉；`src/pipeline.py` 对 `filter_enabled` 重复赋值 | 在迁移时清理重复说明和已确认的重复赋值；重新扫描其余动态模块，只处理扫描确认的冗余；避免只为格式制造大范围 diff | 任务 4、7、9 |

长文件本身不作为缺陷或验收指标；只有在职责、依赖或测试边界确实改善时才拆分。对缓存和异常的修改必须先通过测试明确既有行为，不能把未确认的潜在风险当成已发生的故障。

## 任务 0：建立可复现基线和迁移清单

**创建/修改：** `.scratch/refactor-architecture/architecture-inventory.md`、`.scratch/refactor-architecture/README.md`；不修改正式源码和资产。实验产物只能放在 `.scratch/refactor-architecture/`。

**输入：** 当前工作树已有未提交改动、现有 164 项通过的 unittest 基线日志 `.scratch/refactor-architecture/recheck-unittest.log`。该日志使用 `PYTHONPATH=.` 及当前 Habitat-GS 环境命令生成；若实施前源码发生变化，必须重新生成基线，不能直接沿用旧数字。

- [ ] 记录解释器、Python 版本、Habitat-GS、CUDA、FFmpeg、NumPy/PyYAML/MCAP 版本；把 CPU、Habitat、GPU/资产三类检查分开。
- [ ] 用 AST 和 `rg` 建立四张清单：根目录模块的导出符号、脚本入口/参数、测试 test id、文档/配置对旧路径的引用；特别登记 `src.cli`、`src.pipeline`、`src.batch`、所有 `dynamic_*` 以及脚本私有导入。
- [ ] 标记当前 canonical 实现：`src/navigation/*`、`src/obstacles/*`、`src/simulation/*`、`src/recording/*`、`src/visualization/*`；确认旧根模块只是兼容层还是仍有实现，禁止把已经 canonical 的代码再复制一份。
- [ ] 在不覆盖既有输出的前提下，若场景资产可用，生成隔离到 `.scratch/refactor-architecture/baseline/` 的单路线和最小批次基线；若不可用，只记录阻塞原因，不伪造结果。
- [ ] 在 `architecture-inventory.md` 画出当前调用关系和目标迁移表；每个旧模块必须有“目标文件、保留的兼容符号、移除条件、责任测试”。

**运行：**

```bash
PYTHONPATH=. /data/anaconda3/envs/cloudrobo-habitat-gs/bin/python -m unittest discover -s tests -v
```

**验收：** 基线仍为 164 项通过（或对实际变化给出差异表）；有可追溯的模块/脚本/测试/文档清单；没有覆盖 `data/`、`outputs/` 或现有 `.scratch/` 内容。若不具备 Habitat-GS 资产，只验收 CPU/import 契约并将真实场景检查列为未执行。

### 任务 1：冻结 canonical 包边界和兼容策略

**修改：** `tests/test_business_package_layout.py`、新增 `tests/test_architecture_contracts.py`；必要时只修改现有规范包的 `__init__.py` 导出。**不在本任务实现大规模搬迁。**

**接口/约束：**

- 规范实现必须从 `src.config`、`src.core`、`src.navigation`、`src.obstacles`、`src.simulation`、`src.recording`、`src.visualization` 或后续 `src.generation` 导入。
- 旧入口 `src.planning`、`src.motion`、`src.motion_primitives`、`src.avoidance`、`src.navigation_scenarios`、`src.mcap_output`、`src.output_manifest` 以及旧 `src.dynamic_*` 的兼容语义由测试固定；`src.visualization` 已是 canonical 包，不列入旧 facade。兼容层不能包含第二份算法实现。
- `src/` 根目录不再新增业务实现文件；迁移期新增的根文件只能是明确标注用途的兼容转发。

- [ ] 为每个 canonical 模块增加“旧模块与规范模块是否为同一对象/是否共享缓存”的断言；覆盖当前已经通过的 motion、planner、obstacle、recording、visualization 兼容测试。
- [ ] 增加 AST 检查：根兼容模块不得定义新的业务函数/类；如必须为旧私有补丁保留 facade，显式列出允许符号和实际依赖模块。
- [ ] 增加隔离子进程导入检查：纯 `core`、配置加载、纯运动学和纯障碍几何不能加载 `habitat_sim`；`simulation` 和需要 PathFinder 的 planner 可以显式加载它。
- [ ] 定义兼容层移除门槛：README/docs/脚本/测试不再引用旧路径、仓库外导入清单无旧路径、pickle 等持久化数据无旧模块依赖、至少一个完整发布周期无兼容告警。达到前不删除旧入口。

**验收：** 依赖方向和兼容面可由测试表达；后续迁移只需把实现接到已定义的 canonical 接口，不再临时决定文件归属。

### 任务 2：收敛配置和最小领域数据契约

**新增/修改：** `src/config/snapshot.py`、`src/core/types.py`、`src/core/coordinates.py`、`src/config/loader.py`；新增 `tests/test_core_contracts.py`，更新 `tests/test_config.py`、`tests/test_pose_json_schema.py`。`src/planning.py` 只保留旧配置导出，不重新承载加载逻辑。

**接口：**

```python
# src/config/snapshot.py
build_effective_config_text(config_path: Path, config: Mapping[str, Any]) -> str

# src/core/types.py
@dataclass(slots=True)
class TrajectoryFrame:
    ground_position: np.ndarray # Habitat Y-up，NavMesh 地面锚点，单位 m
    yaw: float                 # 绕 Y 轴，单位 rad
    timestamp_s: float         # 单调递增，相对路线时间

@dataclass(slots=True)
class Trajectory:
    frames: tuple[TrajectoryFrame, ...]

@dataclass(slots=True)
class PedestrianTrack:
    capsules: np.ndarray       # [T, C, 7]
    root_xz: np.ndarray         # [T, 2]
    fps: float
    time_begin_s: float
    identifier: str = ""

@dataclass(slots=True)
class GenerationResult:
    route_points: np.ndarray
    trajectory: Trajectory
    diagnostics: Mapping[str, Any]
    output_dir: Path
```

- [ ] 先画出 tuple frame、相机位置、机器人地面锚点、AgentState 原点、相机高度、时间戳和 xyzw 的转换边界；`TrajectoryFrame.ground_position` 的语义只能有一个，不允许同一字段在不同阶段代表相机和机器人。
- [ ] 给 DTO 增加有限值、形状、帧数和时间递增校验；NumPy 数组不假装因 `frozen` 而不可变，明确复制/借用策略。
- [ ] 将当前 `src/batch.py::effective_config_text` 搬到 `config/snapshot.py`，保留中文注释、只替换路线 seed 的行为；`config_digest` 仍由 recording manifest 使用，避免把输出编码责任放入 config。
- [ ] 用边界转换函数把旧 `(position, yaw, timestamp)` tuple 和 `TrajectoryFrame` 互转；JSON/MCAP 输出仍使用当前字段、单位和四元数顺序。
- [ ] 覆盖空轨迹、单帧、非递增时间、错误形状、非有限坐标、相机高度偏移、旧配置注释和 `python -O` 非法配置检查。

**验收：** `load_config` 无 Habitat 依赖；有效配置字典、默认值、digest、effective YAML 与当前基线相同；只有跨能力边界使用 DTO，内部数学数组不被无收益包装。

### 任务 3：整理 navigation 能力和机器人控制

**新增/修改：** `src/navigation/planner.py`、`src/navigation/route_sampling.py`、`src/navigation/trajectory.py`、`src/navigation/avoidance_candidates.py`、`src/navigation/controllers/__init__.py`、`src/navigation/controllers/dwa.py`；根目录旧模块保持兼容；新增 `tests/test_navigation_api.py`，更新 `tests/test_motion_primitives.py`、`tests/test_motion_kinematics.py`、`tests/test_camera_trajectory_prior.py`、动态避障测试。

**目标映射：**

- `planner.py` 保留需要 PathFinder 的路线协调、相机终点连接、四元数适配和公开 `choose_route`；不再同时隐藏所有运动原语。
- `route_sampling.py` 承载三角面采样、连通岛候选、路线长度筛选等可独立验证的采样步骤；通过回调接收运动学验证器，不能反向导入 generation。
- `trajectory.py` 承载路线到帧序列的编排、rich/legacy profile 选择和运动诊断；`motion.py`/`motion_primitives.py` 继续只实现数学/运动原语。
- `avoidance.py` 继续承载 NavMesh A* 静态障碍绕行；新增 `avoidance_candidates.py` 承载基于障碍轨迹的横向候选搜索，避免把静态 A* 和动态控制器塞进同一函数。
- `controllers/dwa.py` 承载 `_step`、`_predict`、候选控制和 `run_controller`；它只消费机器人状态、参考路线和碰撞查询，不读取 driver、写 CSV、绘图或解析 CLI。

**建议公开接口：**

```python
choose_route(pathfinder, config, navmesh_path=None) -> tuple[ShortestPath, int]
build_motion(pathfinder, points, config) -> list[tuple[np.ndarray, float, float]]
plan_pedestrian_detour(baseline_states, baseline_times, tracks, route_xz, ...) -> AvoidanceCandidate
run_controller(start, goal, pedestrian_start, pedestrian_velocity, ...) -> Mapping[str, Any]
```

`build_motion()` 的 legacy tuple 返回值在兼容周期内保持不变；内部 DTO 适配使用上一节定义的显式转换函数，不能将 tuple 返回类型直接替换成 `Trajectory`。

- [ ] 按依赖顺序迁移“采样 → 轨迹 → 避障候选 → DWA”，每次只移动一个职责组；规范模块不能从旧 root 模块反向导入。
- [ ] 保持随机数对象、seed、候选顺序、运动时间戳、底盘速度/角速度约束；为相同 seed 对比路线点、帧数、标签和失败分支。
- [ ] 将 `tests/test_motion_primitives.py` 对 `src.planning._shortest_path` 的 patch 改到实际读取依赖的 canonical 模块，同时在兼容入口补一个旧 patch 回归测试；处理 `_SNAPPED_CANDIDATE_CACHE` 只保留一个实例。
- [ ] 动态控制器为不可行候选返回结构化结果或专用 `CandidateRejected`，不要用宽泛 `RuntimeError` 区分数据损坏；保留旧入口的异常文本直到兼容周期结束。
- [ ] 运行纯导航测试和动态控制测试；无 Habitat 的子进程验证 DWA/纯几何导入不加载渲染器。

**验收：** navigation 包内每个模块只有一类职责；机器人控制与行人数据变换解耦；固定输入输出和兼容 import 通过。

### 任务 4：将 static/dynamic 障碍能力统一归入 obstacles

**新增/修改：** `src/obstacles/pedestrians/__init__.py`、`driver.py`、`transform.py`、`crossing.py`、`collision.py`、`src/obstacles/orchestration/__init__.py`、`static_scenarios.py`、`pedestrian_crossing.py`；更新 `src/obstacles/scenarios.py`、`placement.py`；根动态模块改为 facade；新增 `tests/test_pedestrian_packages.py`，复用并迁移现有动态/场景测试。

**文件冲突迁移步骤：** 当前 `src/obstacles/orchestration.py` 是文件而目标是包，不能同时创建同名目录。先把旧实现移入迁移暂存文件，再建立 `src/obstacles/orchestration/` 包，最后把实现放入 `static_scenarios.py`，由 `orchestration/__init__.py` 重新导出 `build_obstacle_scenario` 和 `build_edge_follow_scenario`；所有调用完成切换后删除暂存文件。

**接口：**

```python
load_driver(path: Path) -> Mapping[str, Any]
minimum_capsule_clearance(first: np.ndarray, second: np.ndarray) -> float
capsule_clearance_series(robot_states, robot_times, capsules, fps, start_time, robot_radius) -> tuple[np.ndarray, float | None]
sample_crossing_stations(route_xz, count, seed, endpoint_margin_m=2.0, minimum_separation_m=4.0) -> np.ndarray
align_driver_segment(driver, start_xz, end_xz, ground_y) -> Mapping[str, Any]
```

- [ ] 将 `dynamic_pedestrians.py` 的 driver 校验、`dynamic_avoidance_batch_core.py` 的路线投影/交会采样/driver 变换、`dynamic_avoidance.py` 的胶囊净距拆到上述文件；`resample_route_xyz` 和 `apply_lateral_detours` 根据“机器人路线候选”归 navigation，不能留在行人模块中；保持动态候选算法当前 `np.arange` 路线 station 网格和端点处理，与运动原语的 `resample_polyline` 分开测试。
- [ ] 对 pickle 输入明确“只接受可信的本地生成资产”；加载后检查 `transl`、`joint_mats`、`proxy_capsules`、FPS、齐次矩阵和有限值，错误使用字段级 `ValueError`，不能在业务流程中半加载继续运行。
- [ ] `PedestrianTrack` 是碰撞/规划之间的唯一最小契约；driver 的 joint matrices、capsules 和 navmesh path 变换必须同一帧、同一旋转、同一缩放。
- [ ] 保留静态场景的触发、门洞可通行、资产尺寸、局部 A* 和 edge-follow 行为；障碍描述由 obstacles 创建，机器人路径由 navigation 规划，不能在 obstacles 中调用完整机器人 generation 流程。
- [ ] 复用 `tests/test_dynamic_pedestrians.py`、`tests/test_dynamic_pedestrian_collision.py`、`tests/test_dynamic_avoidance_batch_core.py`、`tests/test_navigation_scenarios.py`；新增时间窗无交集、首末帧、零长度胶囊、交会间距和 NavMesh 查询失败用例。
- [ ] 将旧 `src.dynamic_pedestrians`、`src.dynamic_pedestrian_collision`、`src.dynamic_avoidance_batch_core`、`src.dynamic_avoidance_batch_planning` 改成兼容 facade；`src.dynamic_avoidance` 因同时暴露 DWA、碰撞、固定实验和 CLI 符号，先用显式 re-export，不用错误的单一 `sys.modules` 别名。兼容导出至少覆盖现有测试实际使用的 `moving_circle_clearance`、`_lookahead_index`、`_predict`、`run_controller`、`fixed_episode_states`、`_capsule_clearance_series`，并将仅被 `dynamic_avoidance.main()` 使用的 parser 入口迁到明确的脚本模块，保留 `python -m src.dynamic_avoidance` 薄委托；不要把两个点到点实验合并。

**验收：** 不存在 `src/dynamic/` 顶层包；动态障碍能力在 `obstacles/pedestrians` 和 `obstacles/orchestration` 内可独立测试；旧 import 和结果数值保持兼容。

### 任务 5：抽离仿真适配和记录事务

**新增/修改：** `src/simulation/sensors.py`、`src/simulation/session.py`、`src/simulation/capture.py`、`src/simulation/avatars.py`、`src/recording/trajectory_recorder.py`、`src/recording/video.py`，必要时新增 `src/recording/cdr.py` 并从 `mcap.py` 拆低层编码；新增 `tests/test_simulation_adapters.py`，扩展 `tests/test_pipeline_lifecycle.py`、`tests/test_recording_lifecycle.py`、`tests/test_mcap_output.py`。

**接口：**

```python
build_navigation_sensors(config, habitat_api, *, include_depth: bool, include_topdown: bool = False) -> list
build_camera_info(config) -> dict[str, float | int]

class SimulatorSession:
    def __init__(self, *, external=None, factory=None, cleanup_callbacks=()): ...
    def __enter__(self) -> Simulator: ...
    def register_cleanup(self, callback: Callable[[], None]) -> None: ...
    def close(self) -> None: ...
    def __exit__(self, exc_type, exc, tb) -> bool: ...

capture_frame(simulator, frame: TrajectoryFrame, camera_config) -> CapturedFrame
```

`SimulatorSession.__init__` 与后文契约一致：若仅提供 `factory`，构造器立即创建 simulator；若提供 `external`，构造器只借用，不调用 factory；`__enter__` 返回已就绪 simulator。

- [ ] 把 `pipeline.py` 和 `batch.py` 中重复的 RGB/Depth/topdown sensor 构造统一到 `sensors.py`；测试分辨率、HFOV、near/far、相机锚点高度、depth 开关和 topdown 参数。
- [ ] `SimulatorSession` 通过注入的 factory/外部 simulator 可测试；覆盖自建成功、自建异常、外部借用、跳过全部路线、临时障碍清理和重复 close。由于当前契约要求 factory 在构造器执行，factory 抛错用例必须断言“未调用 simulator.close”，并补充 external 与 factory 同时提供时 external 优先且 factory 不调用。
- [ ] 将动态批次的 `_simulator`、Avatar manager 加载/更新时间和数量校验迁移到 `avatars.py`；Avatar 数量不符、场景配置缺失和初始化异常必须关闭已创建资源。
- [ ] capture 只返回同步 RGB、Depth、相机位置、xyzw 和时间戳，不直接 import `imageio`/`NavigationMcapWriter` 的私有实现；视频/MCAP 由 recorder 拥有。
- [ ] 定义 `TrajectoryRecorder` 的事务语义：writer 都写入路线临时目录；正常退出先完成并关闭全部 writer，再发布最终文件；任一完成/发布失败都 abort、清理临时文件、不得生成可续跑的 manifest，原始异常优先保留。若已发布的同批次文件需要回滚，只删除本次 recorder 创建的文件。
- [ ] 明确视频关闭失败时 MCAP 的策略：MCAP 不作为成功产物发布，failure.json 记录失败阶段；保留的诊断临时文件不能满足 `is_route_complete`。对“视频关闭失败、MCAP 完成失败、渲染中断、MCAP 初始化失败”各有测试。
- [ ] 保持 `NavigationMcapWriter.finish()` 只完成一次底层 writer；确认 `mcap.py` 低层 CDR/Protobuf 拆分不会改 schema、topic、时间戳和编码。不要把不存在的重复 finish 当作重构目标。

**验收：** 仿真对象、视频 writer、MCAP writer 的所有权可画成单向生命周期图；外部 simulator 不被关闭；异常时没有假成功路线；现有 MCAP/schema 测试和生命周期替身测试通过。

### 任务 6：建立 generation 业务包并迁移单路线/批次流程

**新增/修改：** `src/generation/__init__.py`、`workflow.py`、`batch.py`、`resume.py`、`report.py`、`commands.py`、`src/config/snapshot.py`、`scripts/navigation/validate_navigation.py`；将 `src/pipeline.py`、`src/batch.py` 收敛为兼容 facade；将 `scripts/validate_navigation.py` 收敛为 wrapper；新增 `tests/test_generation_workflow.py`、`tests/test_generation_imports.py`、`tests/test_command_entrypoints.py`，更新 `tests/test_batch_resume.py`、`tests/test_pipeline_config_isolation.py`、`tests/test_pipeline_lifecycle.py`。

**接口：**

```python
# src/generation/workflow.py
run_route(request: RouteRequest, config: Mapping[str, Any],
          simulator: Simulator | None = None) -> GenerationResult

# src/generation/batch.py
run_batch(options: BatchOptions, config: Mapping[str, Any]) -> BatchResult

# src/generation/resume.py
required_route_outputs(output_config, navigation_config=None) -> list[str]
is_route_complete(route_dir: Path, report: Mapping[str, Any], config: Mapping[str, Any]) -> bool

# src/generation/commands.py
execute_navigation(command: NavigationCommand, config: Mapping[str, Any]) -> None
```

- [ ] 将 `run_one` 迁成 `run_route(RouteRequest, config, simulator=None) -> GenerationResult`，再拆成可单测的阶段函数：`prepare_scene`、`plan_route`、`apply_obstacle_scenario`、`validate_trajectory`、`build_report`、`render_and_record`、`publish_artifacts`；阶段函数只接受显式输入/输出，不共享隐式全局状态。
- [ ] 保持现有阶段顺序和 `run_one(args, config, render_sim=None)` 兼容签名；`bake-only` 不创建 RGB/Depth/topdown sensor 或渲染 session，但允许通过 `simulation.navmesh` 创建只用于 NavMesh 烘焙、`create_renderer=False` 的短生命周期 Simulator；`render_sim` 外部传入时不关闭。
- [ ] 把当前 `src/batch.py` 的 seed 分配、路线目录、配置快照、续跑判断、失败汇总迁移到 `generation/batch.py`/`resume.py`；仿真器复用交给 `simulation/session.py`，sensor 构造交给 `simulation/sensors.py`。`generation.batch` 接收 `NavigationCommand` 或已解析的 batch options，不再让核心批次逻辑依赖 `argparse.Namespace`；旧 `run_batch(args, config)` 只做兼容适配。
- [ ] 将 report 字段组合与 JSON 原子写入分离：`generation/report.py` 只组合 `dict`/DTO，`recording/manifest.py` 负责编码和文件发布；`validation.json` 和 `manifest.json` 只在成功输出完成后发布。
- [ ] 对固定 seed、`--single`、全部跳过、部分失败、配置不匹配、已有 `failure.json`、`--force` 和 MCAP/非 MCAP 续跑逐项测试；不改变已有退出码和错误文件结构。
- [ ] 根 `src/pipeline.py`、`src/batch.py` 只保留旧函数转发；其内部不得再出现 Habitat 传感器构造、批次循环、writer 编码或算法实现。
- [ ] 在 `scripts/navigation/validate_navigation.py` 保留 argparse、help 和默认路径，parser 结果映射为 `NavigationCommand`，调用 `src.generation.commands.execute_navigation`；旧 `scripts/validate_navigation.py` 仅薄委托该入口。`src.cli.main` 延迟委托 canonical script 并保留 `main(argv=None)`，不得在模块顶层导入 `src.batch`、Habitat 或可视化。现有测试使用 `src.cli` 的 `effective_config_text`、`is_route_complete`、`required_route_outputs` 和 `run_batch` 在兼容期显式重导出同一 generation API；待任务 1 移除门槛满足才删除。

**验收：** `src` 中没有 `route_generation.py`、`batch_generation.py`、`dynamic_generation.py`；单路线和批次由同一 generation 能力包按执行范围组织；`pipeline.py`/`batch.py` 的职责和文件大小显著收敛，旧入口仍可调用。

### 任务 7：迁移行人交会案例和动态批次脚本

**新增/修改：** `src/generation/cases/__init__.py`、`src/generation/cases/pedestrian_crossing.py`、`scripts/obstacles/run_pedestrian_crossing_batch.py`、`scripts/people/render_gamma_avatars.py` 的复用边界；旧 `scripts/run_dynamic_avoidance_batch.py` 保留薄包装；新增 `tests/test_pedestrian_crossing_case.py`、`tests/test_command_entrypoints.py`，更新 `tests/test_dynamic_avoidance_batch_runner.py`、`tests/test_dynamic_release.py`。

**对象/接口：**

```python
class PedestrianCrossingCase:
    def run(self, context: CaseContext) -> Path: ...

run_pedestrian_crossing_batch(options: BatchOptions,
                              config: Mapping[str, Any]) -> BatchResult
```

`PedestrianCrossingCase` 只持有单案例配置、依赖和重试状态；不要让它拥有全局 Habitat simulator。driver 变换由 `obstacles.pedestrians`，机器人候选由 `navigation.avoidance_candidates`，Avatar 由 `simulation.avatars`，输出由 `TrajectoryRecorder` 各自负责。

- [ ] 把当前约 650 行脚本按职责迁移：`_resample_frames` 到 navigation/trajectory，`_validate_render_frames` 到 obstacles collision 验收，`_next_retry_args` 到 generation case retry，`_find_collision_timing` 到 pedestrians/collision，`_driver_specs` 到 obstacles/orchestration/pedestrian_crossing，`_simulator` 到 simulation/avatars，`_write_mcap` 删除并改成 capture + recorder。函数边界需通过独立输入/输出类型确定，不把整个脚本拆成同规模的私有函数搬运。
- [ ] 用专用的 `CandidateRejected`/`CaseResampleRequested` 表示路线容量不足、NavMesh 绕行通道不足、候选碰撞和重采样上限；driver 形状错误、Avatar 资产缺失、写出失败、代码异常不吞掉也不伪装成普通候选失败。
- [ ] 不修改 `args` 对象来传递 `route_speed_mps`、`route_yaw_rate_radps` 等派生值（当前 `run_case` 确实会改写这两个属性）；使用 `CaseContext` 或局部不可变参数对象，保证 retry 每次从原始参数派生。
- [ ] 将旧脚本中的私有导入改为 canonical public API；旧路径只把参数转发到 `scripts/obstacles/run_pedestrian_crossing_batch.py`，为旧测试保留显式兼容别名并记录移除条件。
- [ ] 保持输出目录拒绝覆盖、resample 目录不覆盖既有案例、report 状态 `rendering/complete`、MCAP/MP4 路径、batch_manifest、failure.json、退出码和固定行人绝对时间轴。
- [ ] 脚本采用延迟导入 Habitat/imageio/Avatar 依赖，使 `--help` 和 CPU API 测试不要求 GPU；当前 `scripts/run_dynamic_avoidance_batch.py` 和 `scripts/people/render_gamma_avatars.py` 在模块顶层导入这些依赖，需将 parser、纯路径/配置校验与运行时适配分开。直接从 `/tmp` 或仓库外 cwd 运行时仍能解析参数并给出可定位的资源错误。

**验收：** 旧 `run_dynamic_avoidance_batch.py` 仍可执行但不再承载业务实现；正式名称使用 pedestrian crossing/obstacle orchestration，不出现 `dynamic_generation.py`；动态测试和脚本 help/退出码通过。

### 任务 8：整理其余 scripts、tests、configs、docs 和 third_party 边界

**修改/新增：** 任务 6/7 未完成的 `scripts/scene/`、`scripts/navigation/`、`scripts/obstacles/`、`scripts/rendering/`、`scripts/tools/`、`scripts/environment/` 入口包装；`tests/` 只在有价值时分层；`README.md`、现有 `docs/deployment.md`、`docs/dynamic-pedestrian-pipeline.md`、`docs/dynamic-pedestrians.md`、`docs/navigation-scenarios.md`、新增 `docs/architecture.md`；`third_party/` 说明文件；不移动资产，不创建已存在的 docs 文档副本。

**建议脚本映射：**

| 目录 | canonical 入口 | 旧路径处理 |
| --- | --- | --- |
| `scripts/scene/` | `prepare_scene.py`、`prepare_gaussian_scene.py`、`split_sanyapo_scene.py`、`convert_navmesh.py`、`create_topdown_gaussian_crop.py` | 旧根路径 wrapper，参数和输出路径不变 |
| `scripts/navigation/` | `validate_navigation.py`（任务 6 迁移）、`generate_rich_motion_preview.py`、`run_point_to_point_avoidance.py`、`render_rich_motion_preview.py` | `run_validation.sh` 和旧 Python 路径继续可用；任务 8 不重复搬迁任务 6 已迁移的 validate 命令 |
| `scripts/obstacles/` | `run_pedestrian_crossing_batch.py`、`people/` 下 driver/Avatar 工具 | 旧 dynamic/people 路径保留 wrapper |
| `scripts/rendering/` | `render_dynamic_avoidance_camera.py`、`render_point_to_point_*.py` | 旧路径 wrapper；不让渲染脚本成为业务库 |
| `scripts/tools/` | `benchmark_mcap.py`、`repair_mcap.py`、`summarize_*.py`、诊断脚本 | 参数/退出码保持 |
| `scripts/environment/` | `build_habitat_gs.sh`、`fetch_submodules.py`、`migrate_local_data.sh`、批量 shell wrapper | 不自动执行外部安装/迁移 |

- [ ] 迁移前后比较 `unittest discover` 的 test id 集合和数量；若创建子目录，增加必要的 `__init__.py` 或显式 discovery 配置，禁止旧副本和新副本双收集。
- [ ] 为单元、集成、系统/GPU 测试标记依赖前置条件；CPU 不具备真实场景时只报告未执行，不把 skip 当 pass。
- [ ] 扫描并更新所有 Markdown、Shell、YAML、测试中的旧路径；不重命名公开配置字段，不修改默认值、注释、相对路径和 config digest。
- [ ] 为 `third_party/` 补充 Habitat-GS 来源、补丁适用 commit、CUDA/Python/FFmpeg 前置条件和本地源码忽略规则；不把第三方源码复制进 `.scratch`。
- [ ] 为仓库外启动、`--help`、非法参数、缺文件、输出已存在、失败退出码补命令级测试；正常命令的真实 GPU 运行留给任务 9。

**验收：** 其他目录不再只是“src 重构后的遗留物”；脚本入口按能力分类但旧路径兼容；配置、测试、文档、第三方和数据边界均有明确责任人/权威路径。

### 任务 9：代码坏味道专项、最终回归和交付文档

**修改：** 迁移涉及的源码、`tests/test_architecture_contracts.py`、`README.md`、`docs/architecture.md`；只修已验证的坏味道，不借重构顺手改变算法。

- [ ] 消除或记录 `pipeline.py::run_one`、动态 `run_case`、旧 `batch.py::run_batch` 的长函数；验收改成阶段边界和资源所有权，而不是机械的行数阈值。
- [ ] 删除 `pipeline.py` 密度报告的不可达分支；保留“没有 camera prior”“有 prior 但 density filter 关闭”“有 prior 且 density filter 开启”三种 report 和 route 语义，且先新增回归测试再改实现：启用先验但文件缺失/损坏必须失败；先验存在时统计 report 字段仍保留，filter 仅影响路线筛选，comparison 仅影响图像产物。
- [ ] 统一 `pipeline.py`/`batch.py` 的传感器构造和相机参数来源；禁止在多个流程重新组装相同 near/far/HFOV/height 语义。
- [ ] 清理 `dynamic_avoidance_batch_core.py` 重复文件说明和已确认的 `pipeline.py::filter_enabled` 重复赋值；重新扫描 `dynamic_avoidance.py::run_experiment` 的 matplotlib/其他延迟导入，只有扫描确认重复才清理，不把单次 `import matplotlib` 当成既定坏味道；只提交与迁移同一文件的低风险清理。
- [ ] 将宽泛 `except RuntimeError` 分为候选不可行、资源/输入错误和程序错误；清理阶段可尽力捕获但必须保留原异常，不能静默 `pass` 掩盖重要失败。
- [ ] 检查所有业务流程是否修改调用方 config/args；路线重试必须深拷贝或使用不可变上下文，模块级缓存必须有键、失效和作用域测试。
- [ ] 用 AST/静态扫描确认：规范业务包不导入 `scripts`；脚本不被业务包导入；正式模块不从私有 CLI 函数取算法；不存在 `route_generation.py`/`batch_generation.py`/`dynamic_generation.py`。
- [ ] 运行全量 CPU 测试，并按环境条件运行 Habitat/GPU/资产测试；保存命令、版本、通过/失败/未执行和原因。
- [ ] 如资产可用，重复固定 seed 单路线、小批次、断点续跑、失败恢复、动态交会渲染；核对 JSON、MCAP topic/schema、视频帧数、标签、坐标/四元数、净距和资源释放。
- [ ] 更新架构图、兼容层移除条件、脚本新旧入口表、配置/输出契约、动态行人流程和已知未验证项；文档不得把历史计划写成当前实现。

**最终验收：** 计划目标目录与实际代码一致；旧入口可在兼容期运行；生成行为、产物 schema 和续跑语义没有未经记录的变化；没有运行的 GPU/资产检查明确标为未验证。

## 实施次序、门禁和独立交付

1. 任务 0 先完成清单和基线；任务 1 冻结边界后才允许新增 canonical 文件。
2. 任务 2 是所有跨包 DTO 和配置快照的前置；任务 3、任务 4 可并行推进，但任务 4 的 `PedestrianTrack` 先与任务 2 对齐。
3. 任务 5 先于任务 6，因为 workflow/batch 不能在仿真和记录所有权未确定时拆分。
4. 任务 6 完成后再做任务 7；动态案例不得继续把 Avatar/MCAP 实现留在脚本中。
5. 任务 8 可以在任务 6/7 各自稳定后分批交付；任务 9 是最终门禁，不以单元测试全绿替代真实场景验收。
6. 每个任务完成“修改 → 最小测试 → 相关测试 → 依赖方向/导入检查 → 记录差异”后再进入下一个任务；实现阶段每个任务应单独提交，便于回滚单个迁移步骤但不使用破坏性 Git 命令。
7. 当前用户只要求重新检查和完善计划；在用户确认目标目录和兼容策略前，不开始上述大规模实现。
