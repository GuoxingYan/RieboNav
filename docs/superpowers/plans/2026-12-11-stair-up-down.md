# 楼梯上下往返场景实施计划

> **执行方式：** 在当前会话中逐项实现；步骤使用复选框记录。

**目标：** 将楼梯作为可行走静态几何接入导航场景；选择 `stair_up_down` 后随机抽取可解析楼梯，生成逐级上行、顶部掉头、逐级下行的轨迹。

**架构：** 直接读取 sand3d 生成的 GLB 与 `parameters.csv`，按踏面法线和级间位移识别 GLB 编码上轴，恢复生成器原始垂直比例，再统一到 Habitat Y-up。当前 Habitat-Sim 构建没有 Bullet，因此将校准后的楼梯三角面并入场景碰撞 PLY 副本，为每个布局单独烘焙并缓存 NavMesh；路线规划强制经过每一级踏面中心，批次和渲染复用相同资产变换。

**技术栈：** Python、NumPy、Habitat-Sim/Recast、GLB 2.0 二进制格式、现有 unittest。

**需求来源：** 当前对话中的 stair_000 试通、目录级随机选择、NavMesh 可行踏面、`stair_up_down` 标签和逐级往返轨迹要求；用户已确认逐级中心必经、中心线连续运动及目录内可解析资产范围。

## 全局约束

- 使用已有 Habitat-Sim 与 NumPy，不新增运行依赖。
- Habitat 场景和导出轨迹统一为 Y-up；依据 GLB 踏面朝向及实测 NavMesh 结果确认输入变换。
- `stair_000` 按 CSV 的 `height_scale` 逆变换恢复约 16.7 cm 阶高；水平宽度和踏步进深保持生成器尺寸。
- 楼梯是 NavMesh 静态可行走几何，不作为绕行障碍；楼梯布局 NavMesh 与基础场景 NavMesh 分开缓存。
- 每条 `stair_up_down` 路线覆盖所有可解析的上行踏面中心，顶部转向后按逆序覆盖下行踏面中心。
- 新增/修改源文件使用中文文件说明；新增/修改函数、方法使用中文 docstring。
- 执行针对性单测、现有回归用例和 zhiyu 上的端到端 bake-only/规划验证；渲染依赖不可用时明确记录限制。

## 评审关注

- GLB 节点嵌套、根缩放、上轴和参数 CSV 不匹配：必须拒绝或清楚报告，不能静默生成错误中心点。
- L/U/扇形楼梯的转折面不能漏级或按错误高度排序：每个可行走踏面必须在往返路线中各出现一次。
- `max_climb_m`、坡度、踏面宽度不兼容：该资产从随机候选中过滤，并留下原因。
- 楼梯与场景地面不连通或占地出界：布局候选重试，达到上限后带诊断失败。
- 缓存参数或资产/位姿变化：必须失效并重烘焙，不能复用其他楼梯布局的 NavMesh。

---

### Task 1：解析和校准楼梯资产

**文件：**
- 创建：`src/stairs/__init__.py`
- 创建：`src/stairs/assets.py`
- 测试：`tests/test_stair_assets.py`

**接口：**
- 产出 `StairAsset`：资产路径、种类、输入上轴、尺寸、局部踏面中心、踏面次序和面法线。
- 产出 `load_stair_assets(directory: Path, parameters_csv: Path | None = None) -> list[StairAsset]`；只返回 GLB/参数一致且踏面可解析的资产，排序稳定。
- 产出 `asset_to_habitat(points: np.ndarray, up_axis: str, vertical_scale: float) -> np.ndarray`。

- [x] 解析器测试覆盖 stair_000 尺寸/中心、000/025/050/075 代表布局、错误资产过滤；另验证目录中 100 个资产均可读取。
- [x] 实现 GLB accessor、bufferView、节点层级变换；提取普通与扇形踏面，用面积加权质心求落点。
- [x] 从几何和 CSV 阶高识别输入轴，按 `height_scale` 恢复竖直尺寸并统一到 Habitat Y-up。
- [x] `python -m unittest tests.test_stair_assets -v` 通过。

### Task 2：楼梯布局、静态 NavMesh 烘焙与缓存

**文件：**
- 创建：`src/stairs/scenario.py`
- 修改：`src/simulation/navmesh.py`
- 测试：`tests/test_stair_navmesh.py`

**接口：**
- 产出 `StairPlacement`：资产、水平位姿、统一几何变换、碰撞资产、缓存 NavMesh 路径。
- 产出 `prepare_stair_placement(pathfinder, scene_dir, assets, nav_config, seed, habitat_api) -> StairPlacement`。
- 产出 `stair_navmesh_cache_key(scene_fingerprint, asset, transform, nav_config) -> str`。

- [x] 缓存键测试覆盖场景、GLB 字节、资产校准/几何、位姿和 NavMesh 设置变化。
- [x] 保持基础 NavMesh 的静态对象开关默认关闭；由于当前运行时无 Bullet，将楼梯三角面拼入 PLY 副本后单独烘焙布局 NavMesh。
- [x] 按种子选择资产和布局，校验占地、入口高度及 NavMesh 连通；失败时重试并提供诊断。
- [x] 校验 PLY 二进制属性布局；不支持的属性顺序明确报错，避免错误拼接。
- [x] `python -m unittest tests.test_stair_navmesh -v` 通过。

### Task 3：逐级往返路径与场景标签

**文件：**
- 创建：`src/navigation/stair_trajectory.py`
- 修改：`src/obstacles/scenarios.py`
- 测试：`tests/test_stair_trajectory.py`
- 测试：`tests/test_navigation_scenarios.py`

**接口：**
- 产出 `build_stair_round_trip(pathfinder, placement, motion_config) -> StairTrajectory`，其中包含有序路线点、逐帧位姿、周转点和中心覆盖诊断。
- 场景标签 `stair_up_down` 写入 `SCENARIO_TAGS` 与 `TAG_ORDER`。

- [x] 往返路线测试验证逐级顺序、踏面中心双向命中、顶部掉头及角速度限制。
- [x] 仅在踏步进深小于 `stair_tread_center_max_depth_m`（默认 0.5 m）时将各级踏面中心列为强制点；宽踏面改用 NavMesh 最短路径。
- [x] 逐帧沿中心线插值并吸附 NavMesh；每帧验证可行性，资产阶高超限时过滤。
- [x] 场景标签固定/加权选择、成功后写入及标签顺序沿用既有场景标签机制。
- [x] 修正顶部掉头索引，并删除到达地面后多余的 180° 原地转向。
- [x] `python -m unittest tests.test_stair_trajectory tests.test_navigation_scenarios -v` 通过。

### Task 4：生成流程、批次、渲染和诊断报告接入

**文件：**
- 修改：`src/generation/workflow.py`
- 修改：`src/generation/batch.py`
- 修改：`src/generation/types.py`
- 修改：`src/generation/render.py`
- 修改：`src/simulation/obstacles.py`
- 修改：`src/config/loader.py`
- 修改：`configs/default.yaml`
- 创建：`configs/examples/stair-up-down.yaml`
- 修改：`tests/test_generation_workflow.py`
- 修改：`tests/test_batch_resume.py`

**接口：**
- `PreparedRoute` 携带可选 `stair_placement` 和路线诊断。
- 渲染在现有 Gaussian/场景上显示对应楼梯 GLB；每条路线结束移除该对象。
- stairs 场景使用布局 NavMesh；普通场景仍用现有基础 NavMesh。

- [x] 生成流程、批次、渲染对象生命周期和报告接入楼梯场景；固定/加权场景选择成功后附加标签。
- [x] 报告记录资产、尺寸、输入编码上轴、布局变换、缓存、路线和逐帧检查结果。
- [x] 提供固定选择 stair_000 的 zhiyu 示例配置。
- [x] 生成流程和批次续跑相关测试通过。

### Task 5：文档与真实场景端到端验收

**文件：**
- 修改：`README.md`
- 修改：`docs/navigation-scenarios.md`
- 修改：`docs/pose-schema.md`
- 产物：指定输出目录中的验证报告、轨迹俯视图与踏面侧视审计图。

- [x] 文档说明布局 NavMesh 在线烘焙与缓存、资产筛选、配置字段和运行方式。
- [x] zhiyu 上 stair_000 无渲染端到端规划通过：6 级、每级 0.1667 m、宽 3.0525 m、进深 0.3205 m；路径长 7.409 m，全部导航步骤可行，中心误差 0，标签含 `stair_up_down`。
- [x] 使用独立渲染配置完成 `outputs/stair-up-down-rendered/route_0000`：223 帧 RGB 与 H.264 视频，640×360、10 FPS、22.3 秒；已检查起点/中段/终点关键帧。
- [x] 完成针对性测试和全量测试；全量首轮暴露了批次过早准备渲染场景的问题，修正后需再次运行确认。

## 已定实现选择

- 输入文件为 `/data/projects/agent/simready/sand3d/.scratch/stair_batch/glb/`，逐级高度恢复由同目录 `parameters.csv` 的 `height_scale` 驱动。
- 首个真实资产 `stair_000.glb`；随机候选包含目录中所有可解析且通过可行性预检的楼梯。
- 踏面中心按几何三角形面积加权求取；多跑/扇形步按实际上升高度排序，避免只依赖节点名或包围盒中心。
- 楼梯 NavMesh 对完整场景与放置变换烘焙；同一布局按内容指纹缓存。基础场景 `wanda.navmesh` 不作为可变布局缓存。
- 验收场景选本地资源齐全的 `data/zhiyu`。
- GLB 原始查看器的 Z-up 显示约定不代表 Habitat 网格坐标；解析报告按几何和 CSV 判得输入编码上轴，并将其显式转换为项目 Y-up。
- 踏面中心采样深度阈值默认 0.5 m；目录中 100 个资产当前最大进深约 0.321 m，因此当前批次均采用逐级中心必经点。
- 旧楼梯 NavMesh 缓存键不包含尺寸校准信息；现已纳入上轴、`height_scale`、踏面中心、顶部平台和包围盒，参数变化会生成新缓存。
