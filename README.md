# GaussianWrapping 实验结果

本仓库整理自本地 `GaussianWrapping_result`，包含 GaussianWrapping 实验的定量指标、代表性渲染、运行记录、报告和最终 mesh。整理日期：2026-08-28。

## 结果概览

| 场景 / 实验 | 迭代 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 可视化 | Mesh |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Saint-Joseph-Oratory F1-2 | 50,000 | 22.5016 | 0.7671 | 0.3126 | 指标筛选的 12 组 Render/GT | 源实验未生成 |
| Barn baseline, LLFF hold=8 | 30,000 | 28.3489 | 0.8934 | 0.1533 | 完整 52 组测试 Render/GT | MTet、PAM 多个版本 |
| SMBU GaussianWrapping | 30,000 | — | — | — | 均匀采样的 12 个视图 | exact、with-normal |
| SMBU dense5 | 50,000 | — | — | — | 均匀采样的 12 个视图 | 源目录无 mesh |

`—` 表示原始结果目录没有提供对应指标，仓库不补造数据。

## 目录

- [`experiments/saint-joseph-oratory-f1-2`](experiments/saint-joseph-oratory-f1-2)：F1-2 配置、指标、日志、12 个优选视图及 GT。
- [`experiments/barn-baseline-hold8`](experiments/barn-baseline-hold8)：Gaussian/mesh 指标、完整测试视图、环境记录、报告和 mesh。
- [`experiments/smbu-gaussian-wrapping`](experiments/smbu-gaussian-wrapping)：最终 mesh 与 12 视图渲染。
- [`experiments/smbu-dense5`](experiments/smbu-dense5)：dense5 配置、运行时间与 12 视图渲染。
- [`MANIFEST.sha256`](MANIFEST.sha256)：仓库内二进制结果文件的 SHA-256 完整性清单。

每个实验目录均有独立 README，解释指标、文件含义和已知异常。

## 上传范围

按整理要求，本仓库不包含 3DGS 模型：

- 不上传 `.pth` 检查点；
- 不上传 `point_cloud/` 或 `Gaussian/` 下的 Gaussian Splat PLY；
- 不上传训练集全量渲染、输入点云或数据集 GT mesh；
- 不上传 mesh 评估生成的 precision/recall 点云和 candidate points。

本仓库保留带三角面片的最终/阶段性 mesh、定量指标、评估曲线、配置、日志和代表性图像。Barn 的 Gaussian 指标文件中仍会记录原模型路径和模型规模，便于追溯，但模型文件本身不在仓库中。

## 大文件

所有 `.ply` mesh 由 Git LFS 管理。完整克隆前请先安装 Git LFS：

```bash
git lfs install
git clone https://github.com/abstractunm-jpg/research-result.git
cd research-result
git lfs pull
```

普通 Git 文件保持可直接浏览；下载 mesh 时才需要拉取对应 LFS 对象。
