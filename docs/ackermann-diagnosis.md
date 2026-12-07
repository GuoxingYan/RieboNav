# 万达广场正式批次失败重放

从项目根目录运行，使用正式批次 `outputs/ackermann-50/route_*/effective_config.yaml`、`failure.json`，场景 `data/scene_fullres/wanda.navmesh` 和归档配置指定的采集相机先验。报告底图来自场景同目录的 mesh_topdown 与 wanda_navmesh_visual_cache 隐藏缓存，成功轨迹来自该批次 trajectory.npy。输出写入本目录。

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /data/anaconda3/envs/cloudrobo-habitat-gs/bin/python scripts/tools/diagnose_ackermann_failure.py
/data/anaconda3/envs/cloudrobo-habitat-gs/bin/python scripts/tools/report_ackermann_diagnosis.py
```

failure-diagnosis.html 为可离线展开的逐条报告，failure-overlay.png 为全体定位点总览，diagnosis.json 保留每次拒绝记录。密集点会互相覆盖，计数以记录为准。
