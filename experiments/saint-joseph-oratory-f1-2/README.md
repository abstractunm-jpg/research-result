# Saint-Joseph-Oratory F1-2

## 摘要

- 训练迭代：50,000
- 图像数量：243
- 原始分辨率：4032 × 3024
- GPU：NVIDIA GeForce RTX 4090 24GB
- 训练 wall time：8,372 秒（约 2 小时 19 分）
- PSNR：22.5016
- SSIM：0.7671
- LPIPS：0.3126

F1-1 配置约在第 38,220 次迭代发生 CUDA OOM，因此该次结果采用 F1-2 配置。源实验明确记录 `mesh_generation: false`，所以这里没有 mesh。

## 可视化选择

`renders/selected` 保存 12 个优选渲染，`ground-truth/selected` 保存同名 GT。筛选范围为 31 个测试视图，方法是对 PSNR（降序）、SSIM（降序）和 LPIPS（升序）的名次求和，名次和越小越优。完整排序与逐视图数值见 `metrics/selection_best12.json` 和 `metrics/per_view.json`。

## 目录说明

- `config/`：相机、运行参数和 F1-2 参数记录。
- `metrics/`：整体指标、逐视图指标和优选视图清单。
- `renders/selected/`、`ground-truth/selected/`：成对的 12 个视图。
- `logs/`：训练、渲染、评估、筛选和资源监控日志。
- `run/`：起止时间、耗时和各阶段退出码；已记录的退出码均为 0。

3DGS 的 `point_cloud/iteration_*` 模型未纳入仓库。
