# Habitat-GS 外部依赖边界

本目录保存 Habitat-GS 的本地构建补丁
`habitat-gs-minimal-build.patch` 和资源配置 `PbrImages.conf`。
外部源码不在本仓库提交，也不在架构迁移中自动下载、修改或升级。
实际源码及补丁适用的 Git commit 应以部署环境的 `third_party/habitat-gs`
检出记录为准；当前工作树未包含该检出，不能声称补丁已在某个 commit
验证通过。

现有构建入口是 `scripts/environment/build_habitat_gs.sh`，旧路径
`scripts/environment/build_habitat_gs.sh` 是构建入口。构建脚本依赖项目指定的
Conda Python、CUDA 工具链、系统 OpenEXR 和本地 `data/system-deps/`
头文件。FFmpeg 由运行环境的视频输出链使用；版本和硬件条件应在
真实场景验收记录中确认。不要把本地源码、场景和临时构建日志加入仓库。
