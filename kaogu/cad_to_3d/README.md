# 南大寺 Stage 0 · CAD 到 ENU 初始粗对齐

南大寺实跑流程从人工提供的 CAD 轴网、图纸像素标尺和场景刚体初值起步。已有的 COLMAP 点云处于 RTK ENU 米制坐标系。最早的脚本把点云投到 CAD 图上，让操作者检查两者的屋脊、檐线和台基是否对齐。通用的零初值配准需要另行实现。

## 早期标定核验

- 图纸上以西侧 ① 轴为 X 原点、建筑中心线为 Y 原点、图纸 ±0.000 为 Z 原点。以图纸轴号和标高控制点量取比例。四面立面和两个剖面各保存一组像素原点、横纵比例与方向。[图纸标尺](evidence/rulers/) · [原始图纸和点云](data/)
- 以主脊等可辨结构对看 ENU 俯视和南向正投影。早期脚本使用后殿主脊平面位置作为 CAD 旋转枢轴 `(8.155, 0) m`，固定尺度为 1，应用已给定的偏航和平移。历史记录保存了量尺和叠图，现存工程文件中未找到初值的逐次调参记录。[ENU 俯视网格图](evidence/enu_top_grid.png) · [ENU 南向网格图](evidence/enu_south_grid.png)
- 脚本将 ENU 点反变换到 CAD，再按每张立面的像素标尺正投影。南、东、西三面分别按深度保留近侧点，用红色叠印 CAD 墨线。原始点云 752,038 点，裁切后有 357,725 点参与叠图。后殿主脊 X 复跑读数为 8.162 m，图纸值为 8.155 m。前殿宽窗口内的 Z 最大值含其他屋顶点，只能用作粗检信号。[早期脚本](01_verify_alignment_and_extract_lines.py) · [标定 JSON](output/calibration.json) · [三面叠图](output/01_cad_vs_sfm_alignment_check.png)

## Stage 2 实跑输入

两版共用 CAD 枢轴 `(8.155, 0) m` 和尺度 1。下表的平移为枢轴对应的 ENU 坐标。

| 参数版本 | 东向平移 / m | 北向平移 / m | 高程偏移 / m | 偏航 |
| --- | ---: | ---: | ---: | ---: |
| 12 月 2 日早期叠图核验 | −30.65 | −6.15 | −0.77 | +1.50° |
| 后续 Stage 2 固定初值 | −30.65 | −6.22 | −0.78 | +1.45° |

50 根柱的柱号、CAD 沿排坐标、柱形和尺寸来自平面图及立面对照，固化在 `build_verified_column_inventory()`。Stage 2 用固定变换把 SfM 点转到 CAD，再在四条预设柱排附近筛红色柱身点，用中位数微调排的法向位置。用实跑的 COLMAP 二进制点云复核得到 23 根方柱、27 根圆柱，50 个柱脚的 CAD 和 ENU 坐标均在已发布清单的 0.75 mm 内。[原柱网平面图](data/plan_13.13.00.png) · [西排量读图](evidence/column_grid/fp_west_band.png) · [Stage 2 固定变换](../stage2_assembly/run_stage2_pipeline.py#L29-L37) · [柱网代码](../stage2_assembly/run_stage2_pipeline.py#L248) · [实跑装配清单](../stage2_assembly/experiments/stage2_fixed_local/stage2_manifest.json)

## 复现早期叠图

从仓库根目录运行，需要 Python 和 Pillow。归档版脚本从项目目录读取原始数据，支持单独指定输出目录。复跑生成的 PNG 和 JSON 与历史输出逐字节一致。

```bash
python kaogu/cad_to_3d/01_verify_alignment_and_extract_lines.py \
  --output-dir /tmp/nandasi-cad-alignment
```
