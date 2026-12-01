# 丰富运动预览

本目录用于检查由真实 `data/scene_fullres/wanda.navmesh` 规划出的 U 型掉头与切向续行轨迹。只渲染 RGB 预览视频，不生成 MCAP。

## 复现

```bash
cd /data/projects/CloudRobo
PYTHONPATH=. /data/anaconda3/envs/cloudrobo-habitat-gs/bin/python \
  .scratch/rich-motion-preview/generate_preview.py
PYTHONPATH=. /data/anaconda3/envs/cloudrobo-habitat-gs/bin/python \
  .scratch/rich-motion-preview/render_preview_video.py
```

预览脚本默认将切向连接尝试概率设为 100%，以便检查这种运动；正式配置仍使用 35%，且不可行时回退原连接方式。

## 产物

- `output/trajectory.csv`：逐帧相机 XYZ、航向、四元数、线速度和角速度。
- `output/trajectory.json`：完整逐帧位姿、动作诊断及整条轨迹 Tags。
- `output/trajectory_topdown.png`：NavMesh 可行走区域与 U 型路线俯视图。
- `output/motion_profile.png`：线速度、角速度和路径曲率随时间变化图。
- `output/navigation_rgb_preview.mp4`：与 CSV/JSON 逐帧位姿一致的 Habitat-GS 第一人称 RGB 视频。
- `output/validation_report.json`：累计路程、动作采样次数及逐项验证结果。

默认复现使用 `configs/fullres-5.yaml`、导航 seed `17`、批次 seed `1701`，只排程一个 `arc_u_turn`。输出累计路程应在 50–100 米内。
