# Rich-motion 轨迹预览

`scripts/navigation/generate_rich_motion_preview.py` 调用项目现有 NavMesh 规划器生成一条丰富运动轨迹，并输出逐帧 CSV/JSON、路线俯视图、运动学曲线与验证报告。`scripts/navigation/render_rich_motion_preview.py` 读取通过验证的 CSV，在 Habitat-GS 场景中生成对应的第一人称 RGB MP4。该预览用于检查动作模板与渲染，不生成 MCAP，也不代替批量生成验收。

## 前置条件

- 使用已安装项目运行依赖的 `cloudrobo-habitat-gs` Conda 环境。
- `configs/fullres-5.yaml` 指向本机存在的场景目录、Gaussian/mesh 资源、`wanda.stage_config.json` 与 `wanda.navmesh`。
- 如果启用了采集轨迹先验，对应 `cameras.json` 必须存在并能投影到 NavMesh。
- 输出只写入 Git 忽略的 `outputs/rich-motion-preview/`。

## 生成轨迹

```bash
cd /data/projects/CloudRobo
PYTHONPATH=. /data/anaconda3/envs/cloudrobo-habitat-gs/bin/python \
  scripts/navigation/generate_rich_motion_preview.py \
  --config configs/fullres-5.yaml \
  --output outputs/rich-motion-preview \
  --batch-seed 1701 \
  --tangent-probability 1.0
```

脚本使用导航 seed `17`、单动作 composition 和 batch seed `1701`。切向连接概率默认 `1.0` 仅为预览参数；生产配置保持自身概率。生成阶段检查配置长度范围、全部帧 NavMesh 可行性、采集轨迹缓冲、线/角速度上限和终点误差；检查失败会抛出异常，不产生通过报告。

## RGB 渲染

确认 `validation_report.json` 的 `status` 为 `passed` 后再渲染：

```bash
PYTHONPATH=. /data/anaconda3/envs/cloudrobo-habitat-gs/bin/python \
  scripts/navigation/render_rich_motion_preview.py \
  --config configs/fullres-5.yaml \
  --trajectory outputs/rich-motion-preview/trajectory.csv \
  --output outputs/rich-motion-preview/navigation_rgb_preview.mp4
```

## 产物

- `trajectory.csv`：逐帧相机位置、航向、四元数、线速度和角速度。
- `trajectory.json`：完整逐帧位姿、动作诊断及轨迹 tags。
- `trajectory_topdown.png`：NavMesh 可行走区域和路线俯视图。
- `motion_profile.png`：线速度、角速度与曲率图。
- `validation_report.json`：采样 seed、帧数、累计路程、tag 和逐项检查结果。
- `navigation_rgb_preview.mp4`：与 CSV/JSON 位姿对应的 RGB 视频。

所有结果、视频和场景资产均为本地实验数据，不纳入 Git。
