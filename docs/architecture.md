# 代码能力边界

`src/` 只放业务能力包：

- `config/` 读取、校验配置并生成有效配置快照。
- `core/` 保存跨业务复用的纯几何与基础类型。
- `navigation/` 负责路线采样、运动学、轨迹原语和避障规划。
- `obstacles/` 负责静态场景、行人轨迹、碰撞计算与障碍编排。
- `simulation/` 管理 Habitat 场景、传感器和 Simulator 生命周期。
- `recording/` 写出视频、MCAP、位姿和产物清单。
- `visualization/` 生成路线和场景诊断图。
- `generation/` 协调单路线、批次、续跑和结果报告。

单路线 API 为 `src.generation.workflow.run_route(RouteRequest, config, simulator=None)`，
批次 API 为 `src.generation.batch.run_batch`，续跑判断位于
`src.generation.resume`。渲染写出位于 `src.generation.render`，最终报告位于
`src.generation.report`。行人交会案例由 `src.generation.cases.pedestrian_crossing`
协调；DWA 控制器位于 `src.navigation.controllers.dwa`。

命令行与工具按职责分目录：导航脚本位于 `scripts/navigation/`，障碍和行人脚本位于
`scripts/obstacles/`，场景准备位于 `scripts/scene/`，渲染位于 `scripts/rendering/`，
结果工具位于 `scripts/tools/`，环境命令位于 `scripts/environment/`。脚本从 `src/`
业务包导入可复用实现；业务包不导入脚本。

`data/` 保存本地输入，`outputs/` 保存生成结果，`.scratch/` 保存隔离实验，
`third_party/` 保存外部源码与补丁。重构保留配置字段以及 JSON、MCAP、视频和续跑产物约定。
