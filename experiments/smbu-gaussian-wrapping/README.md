# SMBU GaussianWrapping

## 内容

- 训练迭代：30,000
- `renders/12-views/`：从 829 个 COLMAP 相机中均匀采样的 12 个 RGB 视图。
- `meshes/mesh_exact_computation_2pivots_transmittance_threshold_0.7.ply`：提取 mesh，约 156.00 MiB。
- `meshes/mesh_with_normal.ply`：带顶点法向的 mesh，约 285.59 MiB。

两份 mesh 均有 3,882,220 个顶点和 7,805,152 个三角面。原始目录没有提供 PSNR、SSIM、LPIPS 或几何评估指标，因此这里不填写推测值。

`source-notes/README.txt` 保留了原结果目录的说明。`Gaussian/` 下的原始 3DGS 模型、法向可视化点云和 xyz+normal 点云未上传。
