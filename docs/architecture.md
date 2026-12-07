# 代码能力边界与兼容入口

`src/` 是可导入的业务代码。`config` 读取配置并保留路线生效快照；`core`
保存跨能力的纯数据与几何；`navigation` 负责路线、运动与避障候选；
`obstacles` 负责静态障碍、行人 driver、碰撞及场景编排；
`simulation` 负责 Habitat 传感器与 Simulator 生命周期；
`recording` 负责视频、MCAP 和产物索引；`visualization` 绘制诊断图；
`generation` 负责单路线、批次和续跑协调。

单路线入口为 `src.generation.workflow.run_route(RouteRequest, config, simulator=None)`，
返回 `GenerationResult`。兼容入口 `src.pipeline.run_one(args, config, render_sim=None)`
仍保留原签名与返回值。批次实现位于 `src.generation.batch`，
续跑规则位于 `src.generation.resume`，生效配置快照位于 `src.config.snapshot`。
`src.batch`、`src.cli` 继续供旧调用方使用。
单路线的只读场景解析位于 `src.simulation.scene`，
传感器规格位于 `src.simulation.sensors`，渲染、同步帧采集及写出阶段
位于 `src.generation.render`，最终报告组合位于 `src.generation.report`。
行人交会单案例由 `src.generation.cases.pedestrian_crossing` 协调；
`src.obstacles.orchestration` 提供静态场景与行人 track 组合，
`src.navigation.controllers.dwa` 提供差速动态控制，
`src.recording.pedestrian_capture` 通过统一 `TrajectoryRecorder` 写出行人案例；
录制器先写临时目录，全部 writer 完成后再发布正式视频与 MCAP。

正式导航命令是 `scripts/navigation/validate_navigation.py`，行人交会批次命令是
`scripts/obstacles/run_pedestrian_crossing_batch.py`。场景准备、运动预览、
渲染、结果工具和环境 Shell 命令分别在 `scripts/scene/`、
`scripts/navigation/`、`scripts/rendering/`、`scripts/tools/` 和
`scripts/environment/`；行人 driver 与 Avatar 命令位于
`scripts/obstacles/people/`。旧脚本路径保留兼容转发。
脚本应从业务包导入可复用实现，
业务包不得反向依赖 `scripts/`。

配置 YAML 的字段与路径、现有 JSON/MCAP 结构、视频命名和续跑判断保持兼容。
`data/` 是本地输入，`outputs/` 是生成结果，`.scratch/` 是隔离实验，
`third_party/` 是外部源码和补丁，重构不迁移这些内容。

旧路径移除前需要核查仓库内文档、脚本和测试不再引用旧入口，
仓库外调用与持久化 pickle 不再引用旧模块，并经过完整发布周期。
目前单元测试覆盖接口、续跑和视频/MCAP 联合发布的故障注入；
真实场景与 GPU 渲染仍需单独验证。
