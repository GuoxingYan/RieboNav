# 小吃街生成性能优化实施计划

> **执行方式：** 由当前会话在已隔离 worktree 内按步骤实施，逐项运行针对性测试。

**目标：** 为单路线批次记录关键阶段耗时，复用预检生成的路线执行对象，并在有路线需要渲染时才初始化一次 Habitat Simulator。

**架构：** 把路线规划产物封装为进程内 `PreparedRoute`，批次先完成规划和预检，再把对象交给渲染入口。批次报告记录场景准备、NavMesh、Simulator 初始化和路线阶段时间；单路线报告记录规划、渲染采集和记录写出时间。单路线 API 默认返回约定保持兼容。

**技术栈：** Python、Habitat-Sim/Habitat-GS、`unittest`。

**依据：** 用户已授权执行优化计划 1、2、3；基线及复现记录见 `.scratch/performance-xiaochijie/README.md`。

## 全局约束

- 不改场景输入、NavMesh 资产和默认生成配置。
- 批次内 Gaussian Simulator 最多初始化一次，并只在存在待渲染路线时初始化。
- preflight 与正式渲染使用同一条已验收路线和同一份随机布局。
- 新增或修改的函数使用中文说明；保持旧单路线调用返回语义。
- 使用相同小吃街数据、seed、配置、输出选项完成前后对照。

## 评审关注

- 已完成路线续跑时不应无故初始化渲染器；由批次生命周期测试覆盖。
- preflight 失败的路线不能进入渲染；保留并扩展失败隔离测试。
- preflight 成功后不得重新调用路径/动作规划；测试检查同一 `PreparedRoute` 被交给渲染。
- `bake_only` 和关闭 preflight 配置仍需保持已有行为；由批次分支测试覆盖。
- Simulator 初始化或路线渲染失败时仍写出结构化失败阶段；现有错误路径测试覆盖并补计时信息。

---

### 任务一：定义并测试路线规划产物的复用契约

**文件：** `src/generation/types.py`、`src/generation/workflow.py`、`tests/test_generation_workflow.py`

- [x] 增加内部 `PreparedRoute` 数据类，显式携带正式渲染所需路线状态。
- [x] 先测试：预检返回的对象传入正式阶段后，规划函数不再运行且输出仍含相同路径/标签。
- [x] 实现 `run_route`/`run_one` 可选的 prepared 输入/输出参数，默认调用保持兼容。
- [x] 运行 `tests/test_generation_workflow.py` 与 `tests/test_pipeline_lifecycle.py`。

### 任务二：批次先规划、复用结果并延迟创建 Simulator

**文件：** `src/generation/batch.py`、`tests/test_generation_preflight.py`

- [x] 先测试：规划失败时 Simulator 不创建；成功时先规划后只创建一次，并将同一对象交给渲染。
- [x] 移动 sensor 与 Simulator 构造到待渲染路线准备完成之后。
- [x] 收集通过规划的 `PreparedRoute`，渲染时复用它；失败路线保留现有 `failure.json` 阶段语义。
- [x] 覆盖无待渲染路线、`bake_only`、`preflight_before_render=false` 分支。
- [x] 运行 `tests/test_generation_preflight.py` 与 `tests/test_batch_resume.py`。

### 任务三：增加阶段耗时报告

**文件：** `src/generation/batch.py`、`src/generation/workflow.py`、`src/generation/render.py`、相关测试

- [x] 先测试：运行报告包含非负阶段耗时，且帧数与逐帧均值可推导出渲染采集总耗时。
- [x] 记录 NavMesh 缓存/烘焙、批次 Simulator 初始化、路线规划/验收、渲染采集、录制循环及单路线总耗时。
- [x] 将批次级时间合入路线 `validation.json`，保留现有 `render_mean_seconds` 字段兼容。
- [x] 运行相关单元测试，再使用同一窄路路线复跑并对比 baseline `validation.json`。

### 验收

- [x] 单路线输出标签、路径、帧数和产物类型与同 seed 基线一致。
- [x] 每条路线的动作规划只执行一次；批次只初始化一次 Simulator。
- [x] 对照报告给出总耗时、场景加载、路线规划、帧渲染、编码写出以及百分比变化。

### 实际结果

- 优化后 `batch_performance.json`：规划 92.00 秒、Simulator 初始化 298.07 秒、最终处理 20.95 秒、批次总计 420.19 秒；命令墙钟 424.11 秒。
- 优化前命令端到端约 503 秒，未有完整阶段埋点。按墙钟估算节省约 79 秒（约 15.7%）；主要收益对应省掉的一次约 89 秒路线规划。
- 两次输出的 `path.npy` 和 `trajectory.npy` 逐元素相同；窄路标签、292 步、293 帧及动作候选尝试次数相同。
- 优化功能定向回归测试 29 项通过。后续按当前正式模块入口修正过期导入断言，并统一 S 曲线累计转向标签预期；最终全量测试 194 项通过，详见 `.scratch/performance-xiaochijie/full_suite_current.log`。
