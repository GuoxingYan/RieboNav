# 动态行人与避障数据生成

本文件是当前动态行人数据的操作指南：它复用现有路线和差速运动学，使用 SMPL-X driver 的代理胶囊检查行人与机器人之间的净距，并可通过 Habitat-GS 的 GaussianAvatar 生成 RGB、深度、位姿、MP4 和 MCAP。批量规划使用已知行人轨迹，属于离线数据生成，不是视觉感知闭环或实车避障控制器。

历史验证结论见[动态行人验证记录](dynamic-pedestrians.md)和[动态避障实验记录](dynamic-avoidance.md)。

## 输入和依赖

- 使用支持 GaussianAvatar 的 Habitat-GS 构建，准备配置文件指定的场景、碰撞 mesh 与 NavMesh；渲染需要可用的 GPU、PyTorch 以及对应的人体模型依赖。仅安装 `cloudrobo-habitat-gs` 环境并不能保证这些依赖齐全。
- 提供带 `joint_mats`、`proxy_capsules`、`transl` 和 `fps` 的行人 driver。driver 使用 pickle 格式，只加载可信来源的文件。
- 当前验证使用的 Habitat-GS 会强制以 40 FPS 播放 Avatar，因此渲染和批量生成要求 driver 为 40 FPS；视频输出帧率可以单独配置。
- Avatar 目录通过环境变量 `CLOUDROBO_AVATAR_ROOT` 指定，默认是项目的 `data/avatars`。目录需含 `smplx/` 和 `avatar1/canonical_gs.npz` 等资产；批量任务最多使用六种 Avatar。
- 资产、driver、生成视频和 MCAP 不在仓库中。为已有 driver 重新烘焙动作的 `scripts/obstacles/people/retarget_gamma_driver.py` 还需要 PyTorch、SMPL-X 模型和 Habitat-GS 的 `tools_gs`。当 Habitat-GS 不在项目根目录时，设置 `CLOUDROBO_HABITAT_GS_ROOT` 指向其源码目录。

## 批量生成

在项目根目录运行，修改输入路径以匹配本机环境：

```bash
export CLOUDROBO_AVATAR_ROOT=/path/to/avatars
PYTHONPATH=. /data/anaconda3/envs/cloudrobo-gamma-run/bin/python \
  scripts/obstacles/run_pedestrian_crossing_batch.py \
  --config configs/default.yaml \
  --driver /path/to/pedestrian.driver.pkl \
  --output outputs/dynamic-avoidance-batch/results \
  --count 1 --minimum-pedestrians 1 --maximum-pedestrians 1
```

配置中的 `scene.directory` 指定场景，渲染场景引用该目录的 `wanda.navmesh`、`wanda_crop.gs.ply` 和 `wanda_crop_mesh_yup.ply`。每个成功案例写出报告、MP4 和 MCAP；失败案例写出 `failure.json`，批次汇总写入 `batch_manifest.json`。已有案例目录会拒绝覆盖，重新运行时应指定新的输出目录。更多参数使用 `--help` 查看。

## 行人及视频工具

- `scripts/obstacles/people/render_gamma_avatars.py`：生成单人或双人固定机位视频；使用 `--scene-dir`、`--avatar-root`、`--driver` 和 `--output-dir` 指定资产及输出。
- `scripts/obstacles/people/render_occlusion_demo.py`：以固定 RGB-D 图像和程序化椭球人物生成遮挡对照，使用 `--source` 和 `--output` 指定目录；它不使用 SMPL-X 模型，也不代表真实人体渲染。
- `scripts/obstacles/people/retarget_gamma_driver.py`：使用参考动作和 NavMesh 生成 driver；默认场景和参考动作路径见脚本，需在具备 PyTorch 与上游工具的环境中运行。
- `scripts/obstacles/people/validate_gamma_drivers.py`：检查默认输出目录中的两份 driver 和代理胶囊净距。
- `scripts/rendering/render_dynamic_avoidance_camera.py`：对已有动态避障报告渲染相机轨迹，支持 `--report` 和 `--output`。
- `scripts/navigation/generate_point_to_point_collision.py`、`scripts/navigation/run_point_to_point_avoidance.py` 与 `scripts/rendering/render_point_to_point_*.py`：按 `data/point-to-point/` 的输入生成并渲染点到点对照，结果写入 `outputs/point-to-point/`。这些示例依赖指定场景和数据，不会自动生成输入。

点到点碰撞生成器仅接受近似直线的 NavMesh 路径，遇到弯曲路径或受阻步进会报错。避障入口在新目录缺少轨迹时兼容旧版 `outputs/` 中的轨迹和 driver。

碰撞检测接口为 `src.obstacles.pedestrians.collision.minimum_capsule_clearance(first, second)`，输入是帧数相同的 `[T, C, 7]` 胶囊数组，输出为同步帧和胶囊对的最小表面净距，负值表示碰撞。

## 检查

```bash
PYTHONPATH=. /data/anaconda3/envs/cloudrobo-habitat-gs/bin/python \
  -m unittest discover -s tests -p 'test_dynamic*.py' -v
```

真实场景的碰撞检测只反映输入 driver、代理胶囊和采样时间；外部模型、GPU、场景遮挡及生成结果仍需在目标环境中单独验收。
