# 济南清真南大寺精修点云

- [精修点云全流程详解](docs/精修点云全流程详解.md)
- [Stage 0 人工标定与初始粗对齐](cad_to_3d/)
- [语义分层 DXF 重建规范](docs/语义分层DXF全自动重建与点云融合规范.md) · [50 柱平面图示例](docs/examples/dxf_columns_demo/nandasi_50_columns_plan.dxf) · [预览图](docs/examples/dxf_columns_demo/nandasi_50_columns_dxf_preview.png)
- [118.2 万点展示 PLY](stage3_refinement/experiments/pointcloud_fusion_enu/facade_fused_colored.ply) · [四视角渲染](stage3_refinement/experiments/pointcloud_fusion_enu/fusion_overview_renders.png) · [融合报告](stage3_refinement/experiments/pointcloud_fusion_enu/pointcloud_fusion_report.json)
- [131 件立面本体 OBJ](stage3_refinement/experiments/facade_131_lineart_review/stage3_ba_facade_refined.obj) · [含上下文 OBJ](stage3_refinement/experiments/facade_131_lineart_review/stage3_ba_facade_with_ctx.obj) · [逐件总检索引](stage3_refinement/experiments/facade_131_lineart_review/index.html)

## 数据下载

共 20 份分包、11,251 个数据与产物文件，压缩后约 8.30 GiB。每份分包可独立解压。[下载全部附件](https://github.com/abstractunm-jpg/research-result/releases/tag/kaogu-dataset-2026-12-10) · [分包 SHA-256](data/ARCHIVES.sha256) · [文件 SHA-256](data/FILES.sha256)

| 内容 | 分包 |
| --- | --- |
| 原始 CAD、原版 COLMAP、1,110 张掩码和两份线稿权重 | [01-inputs-cad-sfm-masks.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-dataset-2026-12-10/01-inputs-cad-sfm-masks.tar.zst) |
| 17 类构件与 Stage 2 装配基线 | [02-stage1-stage2.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-dataset-2026-12-10/02-stage1-stage2.tar.zst) |
| Stage 3 线稿缓存 | [03-stage3-lineart-cache.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-dataset-2026-12-10/03-stage3-lineart-cache.tar.zst) |
| Stage 3 各轮立面精修、网格、报告和对照图 | [04-stage3-facade-refinement.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-dataset-2026-12-10/04-stage3-facade-refinement.tar.zst) |
| 最终立面、融合点云、原径向 COLMAP 和去畸变训练相机 | [05-final-colmap-and-facade.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-dataset-2026-12-10/05-final-colmap-and-facade.tar.zst) |
| 1,110 张原始照片 | [01](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-dataset-2026-12-10/06-distorted-original-jpegs-01.tar.zst) · [02](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-dataset-2026-12-10/06-distorted-original-jpegs-02.tar.zst) · [03](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-dataset-2026-12-10/06-distorted-original-jpegs-03.tar.zst) · [04](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-dataset-2026-12-10/06-distorted-original-jpegs-04.tar.zst) · [05](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-dataset-2026-12-10/06-distorted-original-jpegs-05.tar.zst) · [06](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-dataset-2026-12-10/06-distorted-original-jpegs-06.tar.zst) · [07](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-dataset-2026-12-10/06-distorted-original-jpegs-07.tar.zst) · [08](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-dataset-2026-12-10/06-distorted-original-jpegs-08.tar.zst) · [09](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-dataset-2026-12-10/06-distorted-original-jpegs-09.tar.zst) · [10](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-dataset-2026-12-10/06-distorted-original-jpegs-10.tar.zst) · [11](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-dataset-2026-12-10/06-distorted-original-jpegs-11.tar.zst) |
| 1,110 张去畸变训练图 | [01](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-dataset-2026-12-10/07-undistorted-training-jpegs-01.tar.zst) · [02](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-dataset-2026-12-10/07-undistorted-training-jpegs-02.tar.zst) · [03](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-dataset-2026-12-10/07-undistorted-training-jpegs-03.tar.zst) |
| Stage 3 上下文参照网格 | [08-stage3-context-reference-meshes.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-dataset-2026-12-10/08-stage3-context-reference-meshes.tar.zst) |

## 解压和校验

在仓库根目录运行以下命令。每个分包按相对路径解压进 `kaogu/`，原径向场景的 `images` 相对链接会指向解包后的 1,110 张原始照片。

```bash
gh release download kaogu-dataset-2026-12-10 \
  -R abstractunm-jpg/research-result --pattern '*.tar.zst' --dir kaogu-downloads

(cd kaogu-downloads && sha256sum -c ../kaogu/data/ARCHIVES.sha256)

for archive in kaogu-downloads/*.tar.zst; do
  tar --zstd -xf "$archive" -C kaogu
done

(cd kaogu && sha256sum -c data/FILES.sha256)
```

解压后的原始数据在 `inputs/`，中间产物保留在各阶段目录。训练场景在 `stage3_refinement/experiments/pointcloud_fusion_enu/mixgs_pinhole_enu/`，原径向场景在同层的 `colmap_fused_enu/`。

复跑前按本机目录设置源码中的原始 SfM、照片、掩码和 CAD 路径。候选采样、可见性及着色的临时工作缓存可按全流程详解的融合步骤重建。
