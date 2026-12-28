# 楼梯表面纹理

这四个 1K 漫反射 JPEG 原文件来自 [Poly Haven](https://polyhaven.com/)，按其[资产许可说明](https://polyhaven.com/license)以 CC0 提供。仓库仅随附楼梯渲染使用的漫反射贴图。模型来源和材质来源分开，楼梯 GLB 按各自的授权使用。

| 文件 | 作者 | 来源 |
| --- | --- | --- |
| `walnut_veneer_02_diff_1k.jpg` | Jenelle van Heerden | [Walnut Veneer 02](https://polyhaven.com/a/walnut_veneer_02) |
| `oak_veneer_01_diff_1k.jpg` | Jenelle van Heerden | [Oak Veneer 01](https://polyhaven.com/a/oak_veneer_01) |
| `red_oak_veneer_diff_1k.jpg` | Jenelle van Heerden | [Red Oak Veneer](https://polyhaven.com/a/red_oak_veneer) |
| `rough_concrete_diff_1k.jpg` | Dimitrios Savva | [Rough Concrete](https://polyhaven.com/a/rough_concrete) |

[外观生成器](../../src/stairs/appearance.py)在渲染副本中设置色调、木纹走向和粗糙度。原图未重编码，运行期间无需下载。原文件 SHA-256 如下。

```text
c14681f72f59f17bff568cae7a837641443b607b899f0c279cd64a5638f877a7  oak_veneer_01_diff_1k.jpg
28fd7bcc1b8b3cc0531591353820ef143d4af27e8c5cf6170f78b223e39c34ad  red_oak_veneer_diff_1k.jpg
dd7fc03e152eb8c2fd511248aa2e9bf7428a645bd0e0b74ac1d887ad136cb0bc  rough_concrete_diff_1k.jpg
0e066c9876dc2517f2571f3d177e892b5631020d27b16cfd385a80a69493fdea  walnut_veneer_02_diff_1k.jpg
```
