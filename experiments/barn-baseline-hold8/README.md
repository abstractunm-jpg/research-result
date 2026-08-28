# Barn baseline — LLFF hold=8

## Gaussian 渲染指标

| 迭代 | 测试视图 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 训练时间 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 30,000 | 52 | 28.3489 | 0.8934 | 0.1533 | 1,879 秒（约 31 分） |

完整 52 组渲染与 GT 分别位于 `renders/test` 和 `ground-truth/test`。整体、逐视图与实验摘要位于 `metrics/gaussian`。Gaussian 模型本身未上传。

## Mesh 指标

距离阈值为 0.01。MTet 的三套评估结果如下：

| 评估方式 | Precision | Recall | F-score |
| --- | ---: | ---: | ---: |
| legacy | 0.6364 | 0.4670 | 0.5387 |
| uniform | 0.5113 | 0.5186 | 0.5149 |
| virtual scan | 0.5582 | 0.4586 | 0.5035 |

PAM 的 uniform 和 virtual-scan 评估未产生有效指标；日志分别记录了裁剪后无可采样面片、渲染 fragments 为空。legacy 输出 0/0/0 后又因空曲线绘图失败，因此该数值不应视为可靠的模型质量结论。原始日志与现有 PR 曲线均保留在 `metrics/mesh` 和 `logs`。

## Mesh 文件

| 文件 | 大小（MiB） | 含义 |
| --- | ---: | --- |
| `mesh_mtet_2pivots_raw.ply` | 193.95 | MTet 原始输出 |
| `mesh_mtet_2pivots_raw_largest_component.ply` | 181.86 | 最大连通分量 |
| `mesh_mtet_2pivots_raw_largest_component_main_roi.ply` | 122.60 | 主 ROI 裁剪结果；同目录 JSON 记录裁剪过程 |
| `mesh_mtet_2pivots_post.ply` | 216.61 | MTet 后处理结果 |
| `mesh_pam_blender_roi_1m_post.ply` | 43.64 | PAM Blender ROI 后处理结果 |
| `mesh_pam_scene_1m_post.ply` | 47.44 | PAM scene 后处理结果 |

所有 PLY 都包含 `element face`，由 Git LFS 管理。candidate points、precision/recall 评估点云和 Barn 数据集 GT mesh 未上传。

## 其他内容

- `config/`：相机、数据划分、几何评估参数和运行环境快照。
- `reports/`：最终消融实验 Word 报告与目录树图片；诊断/QA 中间文件未收录。
- `logs/`：训练、测试渲染、mesh 提取和各评估方式的原始日志。
