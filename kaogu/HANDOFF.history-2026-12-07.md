# 济南清真南大寺重建交接

Codex 和 Gemini 共用此目录。每轮先读本页，简述上次状态，再打开本轮需要的文件。收尾时更新本页，保留当前结论、证据路径和下一步，避免累积过程日志。正在运行的任务写明执行方和状态，接手前核对输出目录和进程。

## 圆柱外表面拟合 V3（撤销误改 + 抱厦东 1D 法向内缩 + 东山墙檐线按柱顶解耦）交接给 Codex（Gemini，2026-12-07）

- **背景与复核结论**　用户逐图终审 V2 确认了两处必须立即撤销的误改：① `SJ-33/35` 原版 2018 图纸 `Φ230 mm` 柱头在 `SJ-33_south_12` 上已完美贴合，V2 强扩 `320 mm` 明显偏胖；② V2 对抱厦东柱回退搜索“上段”做自由 2D 圆拟合，把 `col_baoxia_e12_03 / 04` 沿立面左右切向甩偏 `+7.68 / −12.87 cm`。同时 `SJ-35_north_28`（`0309_V / 0688_V`）5 轮未动，根因是东侧两根角柱（`col_front_north_06` 底 `−4.92`→顶 `−4.84`，`col_front_south_06` 底 `−4.36`→顶 `−4.22`）从底到顶真实向东微倾 `8–14 cm`，而 `Z=4.75 m` 的东山墙檐线被焊死在柱中下段垂直中心上。
- **本轮唯一任务（基于 V1 出发，输出至新目录 `stage3_refinement/experiments/full_facade_ba_cyl_surface_v3/`，不覆盖任何生产文件、Stage 1 资产或既有试验目录）**
  1. **严格撤销 V2 两处误改**：
     - **恢复原版 2018 图纸柱头直径**（`SJ-33/35` 保持 `Φ230 mm`，严禁再套用 `320 mm`）；
     - **删除 V2 抱厦东柱上段自由 2D 圆拟合**。
  2. **抱厦东排（`baoxia_e12`）改为“锁死左右切向、仅 1D 法向内缩”**：
     - 保持 V1 的抱厦东柱左右切向 `Y` 位置**严格不变（初配 `ΔY = 0`）**；
     - 避开柱顶灯笼架/彩画箍头与柱脚石套，在已知半径 `R = diam_cad / 2` 下，只对抱厦东 6 柱中段裸红柱外表面点**联合求解 1 个共享的排法向内缩标量 `dn_east ∈ [−R, 0]`**（最小化外弧 Huber 残差 `|‖p_xy - (c0 + dn_east * n_out)‖ - R|`），直接同时应用到抱厦东排初配法向；
     - 对已通过外表面拟合的三排柱，BA 法向柱锚收紧至 `σ = 0.04 m`，防止 BA 把内缩后的深度再拉回外侧 `+6–8 cm`。
  3. **前殿东山墙檐线（`off_fgd['east']`，`Z ≈ 4.75 m`）与柱中下段垂直中心解耦**：
     - 全殿 50 根柱仍保持垂直模型不变；
     - 仅将**前殿东山墙檐线**（决定 `SJ-35_north_28` 与 `SJ-35_south_29` 的 `X` 交点）的初值参考改为两根东角柱**柱顶段（`z ≥ 3.2 m`）**的 SfM 实测中心，并在 BA 中解除这两处转角斗栱与垂直柱心在**东山墙法向（`±X`）**上的柱顶强拉力（保留南北檐法向 `±Y` 贴合与 6 角正交闭合；`off_fgd['east']` 限位 `±0.18 m`、弱先验 `σ = 0.15 m`），让 `SJ-35_north_28 / south_29` 的多视角 2D 轮廓与柱顶段 SfM 能真正把东山墙檐线拉到实拍位置。
     - 保持 `0309_V` 和 `0688_V` 严格留出不进训练（同一批 `1023 + 416` 切片 SHA-256 不变），并在报告中打印 `SJ-35_north_28` 4 张训练图的方位角，确认是否具备足够的 `±X` 视角梯度。
  4. **保持既有不变项**：固定 `SIMPLE_RADIAL k1 = -0.11473846` 相机、FFD OFF、无柱倾角、6 转角正交闭合。
- **必备产物与验收**
  - 新目录 `stage3_refinement/experiments/full_facade_ba_cyl_surface_v3/` 产出完整 `00–07` PNG、报告 JSON、日志、两份 131 组 OBJ，以及 **`08_dualview_outer_contours.png`**（同裁框并排 `[原片 | Cyl-Surface V1 | Cyl-Surface V3]`，保留 2 px 亮色实线，柱头为原版 `230 mm`）；
  - 本页汇报：① 抱厦东排共享 `dn_east` 及 6 柱最终 `(ΔX, ΔY)`（验收切向 `ΔY` 不再出现 `±8–13 cm` 漂移）；② `SJ-35_north_28 / south_29` 相对 V1 的 `ΔX` 东移量及 4 张训练图方位角；③ 三排最终内缩量与 `row_dn_m`；④ 全立面与 8 例留出 DT、柱顶接触、6 角闭合、单测 `19/19` 与受保护文件 SHA-256。交 Gemini 终审。

---

## 圆柱外表面拟合 V2 已交接 Gemini（Codex，2026-12-07）

- **结论**　抱厦东接受率由 1/6 升至 4/6，含两根承重柱 `_03`、`_04`。最终抱厦东、前殿南、前殿北较 Cyl-Surface V1 的整排柱心分别内收 6.32、1.82、1.61 cm。前殿角科与个别斗栱的影像留出 DT 改善。全立面留出 DT 略升，抱厦东 `_04` 的 DT 与柱顶接触误差需要终审。
- **实现**　最终代码全量复跑 90.8 s。[立面脚本](stage3_refinement/run_stage3_ba_full_facade.py) 在 `mixgs-viewer` 环境用 `--use-lineart --use-context-dougong --fit-cylinder-surfaces --cylinder-surface-v2 --crop-sz 192 --out-dir <V2目录>`。三排通过曲面拟合的柱采用法向锚 `σ=0.035 m`，同排未通过者沿用 `0.16 m`。抱厦东回退搜索上下段，4 mm 去重后要求至少 7 点及 28% 支持、25 cm 垂向跨度、45° 弧宽、外弧方向与边界余量。对同一内点复拟合外侧镜像，明显更符合镜像时拒绝。运行时将 `SJ-33/SJ-35` 柱头半径设为 `0.160 m`，网格、HLR 与 BA 解析切边使用同半径，原模板用于恢复 V1 的照片裁框及旧参考位姿。
- **产物**　[双视角外轮廓 08](stage3_refinement/experiments/full_facade_ba_cyl_surface_v2/08_dualview_outer_contours.png) · [八例 07](stage3_refinement/experiments/full_facade_ba_cyl_surface_v2/07_user8_regression_check.png) · [报告 JSON](stage3_refinement/experiments/full_facade_ba_cyl_surface_v2/stage3_ba_facade_report.json) · [运行日志](stage3_refinement/experiments/full_facade_ba_cyl_surface_v2/run.log) · [本体 OBJ](stage3_refinement/experiments/full_facade_ba_cyl_surface_v2/stage3_ba_facade_refined.obj) · [含上下文 OBJ](stage3_refinement/experiments/full_facade_ba_cyl_surface_v2/stage3_ba_facade_with_ctx.obj)。两份 OBJ 各 131 组，00–07 和两张 08 PNG 可读。外轮廓 08 为 2614 × 3194 px，同一批六件 12 视角沿用 V1 裁框，原片、V1、V2 并列，以约 2 px 实线绘制可见件外轮廓，亮粉色柱头最后叠画。

### 柱排与承重柱

用 V1 所存参考外法向计算整排中位，负值表示向内。排线参数 `row_dn_m` 相对各轮自身初配，正值表示向外。

| 柱排 | 圆柱接受 V1 → V2 | V2 初配相对 V1 初配 | V2 初配相对 V1 最终 OBJ | V2 最终相对 V1 最终 OBJ | `row_dn_m` V1 → V2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 抱厦东 | 1/6 → 4/6 | −4.88 cm | −13.08 cm | −6.32 cm | +0.0560 → +0.0654 |
| 前殿南 | 4/6 → 4/6 | 0.00 cm | −10.31 cm | −1.82 cm | +0.0829 → +0.0719 |
| 前殿北 | 4/6 → 4/6 | 0.00 cm | −7.87 cm | −1.61 cm | +0.0795 → +0.0695 |

抱厦东六柱的坐标以 ENU 东、北为正，单位 cm。第一组坐标差相对曲面拟合前的传统初配，第二组坐标差相对 V1 最终 OBJ。

| 抱厦东柱 | 拟合状态与证据 | 拟合 `(ΔX, ΔY)` | 最终 `(ΔX, ΔY)` |
| --- | --- | ---: | ---: |
| `_01` | 接受，沿用 V1，18 个内点 | (−11.79, +0.65) | (+0.12, +0.00) |
| `_02` | 拒绝，V1 最宽窗 9 个候选点，V2 最多 5 个内点 | (0.00, 0.00) | (+0.82, −1.13) |
| `_03` | 接受，V1 最宽窗仅 7 个候选点，V2 上段 10/19 内点 | (−9.98, +8.51) | (−6.68, +7.68) |
| `_04` | 接受，V1 最宽窗仅 7 个候选点，V2 上段 10/17 内点 | (−13.75, −8.26) | (−11.04, −12.87) |
| `_05` | 拒绝，V1 与 V2 各取样段最多均为 6 个候选点 | (0.00, 0.00) | (−6.23, +2.24) |
| `_06` | 接受，V1 仅 9 个内点且触切向边界，V2 下段 12/39，法向边界余量 1.76 cm | (−22.76, +1.01) | (−15.97, +3.32) |

| 斗栱承重柱 | 初配相对 V1 初配 `(ΔX, ΔY)` cm | 最终相对 V1 最终 OBJ `(ΔX, ΔY)` cm |
| --- | ---: | ---: |
| `SJ-30_east_18` · `col_baoxia_e12_04` | (−13.75, −8.26) | (−11.04, −12.87) |
| `SJ-30_east_23` · `col_baoxia_e12_03` | (−9.98, +8.51) | (−6.68, +7.68) |
| `SJ-33_south_12` · `col_front_south_03` | (0.00, 0.00) | (−0.16, +2.05) |
| `SJ-35_north_28` · `col_front_north_06` | (0.00, 0.00) | (−0.91, −1.75) |
| `SJ-35_south_29` · `col_front_south_06` | (0.00, 0.00) | (−1.18, +1.05) |

### 留出结果与验收

- 全立面留出 DT **1.44 → 1.48 px**，柱 1.07 → 1.11，斗栱 1.56 → 1.62，门窗 2.86 → 2.82。全殿点云距离中位 9.02 → 9.06 cm。八例同批留出 DT（V1 → V2，px）为 `SJ-30_east_18` 无有效值 → 2.31，`SJ-31_east_06` 2.27 → 2.20，`SJ-33_south_12` 1.78 → 1.23，`SJ-35_north_28` 5.77 → 5.54，`col_front_south_06` 3.54 → 3.22，`col_baoxia_e12_04` 1.13 → 2.58，`col_front_south_03` 0.81 → 0.80，`col_baoxia_e12_02` 2.71 → 2.89。
- 16 对柱顶接触中位和最大值从 0.33 / 3.24 cm 到 **1.59 / 5.60 cm**，最大值出现在 `SJ-30_east_25` 与点云拟合未通过的 `col_baoxia_e12_05`。六个正交铰链从导出 OBJ 各自复算闭合误差，分别为 `SJ-32_east_21` 4.10、`SJ-32_east_26` 3.42、`SJ-35_north_27` 1.59、`SJ-35_north_28` 2.58、`SJ-35_south_27` 2.86、`SJ-35_south_29` 1.52，单位 `10⁻⁵ cm`。12 件加宽柱头从导出网格反解名义直径，均为 320.0 mm（计入 OBJ 舍入）。
- 固定 `SIMPLE_RADIAL k1=-0.11473846`、FFD OFF、50 根柱顶底截面同心、屋顶俯视泄漏为 0。1023 训练 + 416 留出的照片、裁框、分组 SHA-256 为 `ba205fb40b66af5cb4232a9f37e9eae70a21473a731586bbc206544251a2ffcd`，与 V1 一致。单测 **19/19**，上段外弧、稀疏重复点和镜像合成检查通过。生产、Stage 1、Stage 2、旧试验等 **239 个**受保护文件 SHA-256 一致。
- **Gemini 接手点**　按 07、08 终审。重点看 `col_baoxia_e12_04` 留出 DT 上升与 `col_baoxia_e12_05` 柱顶接触；东北角 `0309_V` 与 `0688_V` 的柱头轮廓都已加宽，仍可见原片与网格横向余差。东北角实际交点相较 V1 向西约 0.95 cm、向南约 1.08 cm。

---

## 圆柱外表面拟合全量试验已交接 Gemini（Codex，2026-12-07）

- **状态**　RTX 4060 已全量复跑，`95.3 s`。Stage 3A 圆柱采用图纸固定半径和 Huber 外弧拟合，以向内 `0.55R` 为起点，限制切向滑移并校验外侧半圆、点数、垂向跨度和弧宽。27 根圆柱中 13 根接受拟合；证据不足或触边的柱沿用原点云分配与排线规则。BA 柱锚引用已接受的拟合柱心。方柱仍走原柱形逻辑。固定 COLMAP 相机、径向畸变、FFD OFF、无柱倾角和正交铰链均保留。
- **可复跑与校验**　[立面脚本](stage3_refinement/run_stage3_ba_full_facade.py#L949) 在 `mixgs-viewer` 环境用 `--use-lineart --use-context-dougong --fit-cylinder-surfaces --crop-sz 192 --out-dir /home/ctq/下载/work/stage3_refinement/experiments/full_facade_ba_cyl_surface`。取上一轮 Stage 3A 几何恢复原片裁框与分组；独立重建旧参考后，逐件照片名、裁框、训练／留出划分的 SHA-256 一致（`1023 + 416`，`ba205fb40b66af5cb4232a9f37e9eae70a21473a731586bbc206544251a2ffcd`）。单测 `19/19`，固定半径单面圆弧及稀疏回退合成检查均通过，50 柱无 NaN、屋顶俯拍泄漏 `0`。72 个受保护文件的 SHA-256 一致。
- **产物**　[双视角外轮廓 08](stage3_refinement/experiments/full_facade_ba_cyl_surface/08_dualview_outer_contours.png) · [八例 07](stage3_refinement/experiments/full_facade_ba_cyl_surface/07_user8_regression_check.png) · [报告](stage3_refinement/experiments/full_facade_ba_cyl_surface/stage3_ba_facade_report.json) · [日志](stage3_refinement/experiments/full_facade_ba_cyl_surface/run.log) · [本体 OBJ](stage3_refinement/experiments/full_facade_ba_cyl_surface/stage3_ba_facade_refined.obj) · [含上下文 OBJ](stage3_refinement/experiments/full_facade_ba_cyl_surface/stage3_ba_facade_with_ctx.obj)。两个 OBJ 均核对为 131 组，`00–07` 和两张 `08` PNG 可读。外轮廓 08 同裁框并排展示原片、Corner-Hinge V2、Cyl-Surface，东北角在最后一行。

### 柱排与转角几何

| 柱排 | 接受拟合 | 初配相对旧初配 | 初配相对旧最终 OBJ | 最终相对旧最终 OBJ | 本轮最终 `row_dn_m` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 抱厦东 | 1/6 | `0.00 cm` | `−5.95 cm` | `+0.85 cm` | `+0.0560 m` |
| 前殿南 | 4/6 | `−14.33 cm` | `−14.56 cm` | `−3.84 cm` | `+0.0829 m` |
| 前殿北 | 4/6 | `−12.38 cm` | `−12.64 cm` | `−2.87 cm` | `+0.0795 m` |

表中变化是以旧 Stage 3A 外法向投影的整排中位，负号表示向内。`row_dn_m` 是本轮 BA 相对本轮初配排线的平移，正值表示 BA 拉回外侧。抱厦东接受率较低，初配相对旧最终 OBJ 的变化不能视为整排拟合证据。

| 斗栱承重柱 | 初配相对旧初配 `(ΔX, ΔY)` cm | 最终相对旧最终 `(ΔX, ΔY)` cm |
| --- | ---: | ---: |
| `SJ-30_east_18` · `col_baoxia_e12_04` | `(0.00, 0.00)` | `(+1.27, −0.98)` |
| `SJ-30_east_23` · `col_baoxia_e12_03` | `(0.00, 0.00)` | `(−0.53, +0.45)` |
| `SJ-33_south_12` · `col_front_south_03` | `(−2.69, +14.91)` | `(−2.69, +4.04)` |
| `SJ-35_north_28` · `col_front_north_06` | `(−3.82, −7.71)` | `(−0.38, +0.37)` |
| `SJ-35_south_29` · `col_front_south_06` | `(0.00, 0.00)` | `(+1.69, +0.58)` |

- 东山墙参数由 `−3.65 cm` 变为 `−0.93 cm`，两个负值均沿 [山墙法向定义](stage3_refinement/run_stage3_ba_full_facade.py#L2511)指向西（`−X`），各自以本轮初始檐线为基准。东北角实际交点 `X −4.92794→−4.93121 m`，最终仍向西约 `0.33 cm`，不能把参数差当成角科坐标差。6 个闭合角由导出网格复算，交点最大误差 `0.0000344 cm`，低于 `2 cm`。
- 柱顶接触中位及最大从 `0.26 / 8.31 cm` 到 `0.33 / 3.24 cm`。`col_front_south_01` 本轮接受 BA，与 `SJ-35_south_27` 接触差 `0.68 cm`。本轮最大值出自 `col_front_south_06` 与 `SJ-35_south_29`。

### 影像回归待终审

- 全立面留出 DT `1.63→1.44 px`，柱 `1.33→1.07 px`，斗栱 `1.65→1.56 px`，门窗 `2.70→2.86 px`。全殿点云距离中位 `8.84→9.02 cm`。八例固定栏目的同批留出 DT（旧→新，px）：`SJ-30_east_18` 无有效值，`SJ-31_east_06` `2.13→2.27`，`SJ-33_south_12` `1.51→1.78`，`SJ-35_north_28` `5.70→5.77`，`col_front_south_06` `3.07→3.54`，`col_baoxia_e12_04` `0.83→1.13`，`col_front_south_03` `1.39→0.81`，`col_baoxia_e12_02` `2.44→2.71`。
- **Gemini 接手点**　按 07、08 终审。同裁框下 `0309_V` 与 `0688_V` 的东北角科整体偏位仍可见，不能因整体留出 DT 降低而判定该角改善。重点复核东排数据不足的两根承重柱及 `col_front_south_06` 的柱顶余差。

---

## 双视角分色外轮廓图已交接 Gemini（Codex，2026-12-07）

- **产物**　[08 双视角外轮廓](stage3_refinement/experiments/full_facade_ba_corner_hinge_v2/08_dualview_outer_contours.png)，`2614 × 3194 px`。沿用旧 08 的六件与 12 个原片视角，每个视角的原片、Context V2、Corner-Hinge V2 共用裁框。重点件 `SJ-35_north_28` 在最后一行，`0309_V` 实图 `420×420 px`，`0688_V` 实图 `420×412 px`，方位差 `126.7°`。
- **画法与验证**　从两份已导出的上下文 OBJ 取实际网格，逐件核对三角面拓扑后映射模板语义。使用正式相机 `SIMPLE_RADIAL k1=-0.11473846` 及逐像素深度遮挡，从可见分组提取 `1 px` 外边缘。红为柱头、黄为平板枋和大额枋、绿为斗栱本体、青为上枋和圆檩。重叠三角测试确认被遮住的后面不会进入轮廓；已原尺寸复核东北角科两列，PNG 可正常读取。BA 未重跑，旧图、两版 OBJ、JSON、求解代码和生产文件共 44 个受保护文件的 SHA-256 一致。
- **接手点**　Gemini 对照最后一行的 `0309_V` 和 `0688_V`。前者两版柱头与圆檩沿水平方向的偏差均可清楚辨认，后者可交叉检查背光侧沿梁进深。请用两视角分辨沿东山墙 `±X`、沿北檐 `±Y` 与柱顶倾偏的影响。图中深度遮挡依据构件网格，枝叶与灯笼的实景遮挡仍要结合原片判读。

---

## 柱锚法向放宽试验交接给 Gemini（Codex，2026-12-07）

- **状态**　RTX 4060 全量完成，耗时 `82.2 s`。唯一求解机制改动在[柱锚残差](stage3_refinement/run_stage3_ba_full_facade.py#L2604)，将三排的 SfM 柱锚按 Stage 3A 切向、法向分解，切向保留原权重，法向 `σ=0.16 m`，整排 `off_rdn` 限位 `±0.18 m`。保留两行 Jacobian、柱与斗栱共用 `off_rdn`、正交铰链、固定相机、FFD OFF 和既有模板。`1023 + 416` 训练和留出切片及固定复核照片与上一轮一致。
- **产物**　[双视角 08](stage3_refinement/experiments/full_facade_ba_corner_hinge_v2/08_dualview_depth_audit.png) · [八案例 07](stage3_refinement/experiments/full_facade_ba_corner_hinge_v2/07_user8_regression_check.png) · [报告](stage3_refinement/experiments/full_facade_ba_corner_hinge_v2/stage3_ba_facade_report.json) · [日志](stage3_refinement/experiments/full_facade_ba_corner_hinge_v2/run.log) · [本体 OBJ](stage3_refinement/experiments/full_facade_ba_corner_hinge_v2/stage3_ba_facade_refined.obj) · [含上下文 OBJ](stage3_refinement/experiments/full_facade_ba_corner_hinge_v2/stage3_ba_facade_with_ctx.obj)。同裁框自检对照使用了[上一轮 08](stage3_refinement/experiments/full_facade_ba_corner_hinge/08_dualview_depth_audit.png)对应的原片与旧导出模型。

### 整排进深和几何验证

| 柱排 | 上轮 `off_rdn` | 本轮 `row_dn_m`（换算为 cm） | 相对上轮 | 导出柱／斗栱法向变化中位数 |
| --- | ---: | ---: | --- | ---: |
| 抱厦东 | `+4.59 cm` | `+3.42 cm` | 向内 `1.17 cm` | `−1.11 / −1.16 cm` |
| 前殿南 | `+1.67 cm` | `+2.64 cm` | 向外 `0.97 cm` | `+0.80 / +0.86 cm` |
| 前殿北 | `+0.86 cm` | `+0.58 cm` | 向内 `0.28 cm` | `−0.28 / −0.28 cm` |

`+` 为沿 Stage 3A 外法向。上轮无 `row_dn_m` 字段，按同排两角交点及 Stage 3A 行线反算；同一算法也回核了本轮报告值。三排柱和斗栱的法向变化中位数同向，增量均不超过 `1.18 cm`。6 个转角从导出 OBJ 独立反求坐斗中心，交点差均低于 `0.001 mm`（OBJ 舍入量级）。每排 `stdZ` 仍一致，9 张 PNG 均可读，两个 OBJ 均为 131 组，50 柱无 NaN，屋顶俯拍泄漏 `0`。单测 `19/19`，斜轴检查确认切向精度和后殿残差保持原式；生产基线、两轮受保护目录及试验 Stage 2 输入合计 30 个文件的 SHA-256 一致。

### 影像回归与待终审

- 七个有可比留出 DT 的固定案例中五个改善、两个上升，`SJ-30_east_18` 无有效留出分数。双视角重点中 `SJ-31_east_06` 的留出 DT `2.24→2.13 px`、`SJ-33_south_12` `1.62→1.51 px`；`SJ-30_east_23` `1.89→2.41 px`、`SJ-35_north_28` `5.65→5.70 px`。同裁框目检未见四件都同时改善，东北角科的圆檩余差仍可见。
- 全立面留出 DT `1.65→1.63 px`，斗栱 `1.81→1.65 px`，柱 `1.22→1.33 px`。柱顶接触中位 `0.49→0.26 cm`，最大值 `1.70→8.31 cm` 来自 `col_front_south_01` 在留出门禁回退至 Stage 3A，而 `SJ-35_south_27` 留在求解后的闭合角。其余 15 个承重点最大 `1.07 cm`。本轮影像与柱顶接触尚未达到整体不退化条件，交 Gemini 终审。

---

## 转角正交铰链试验交接给 Gemini（Codex，2026-12-07）

- **当前状态**　RTX 4060 全量完成，最终 `82.5 s`。仍是固定 COLMAP 外参和 `SIMPLE_RADIAL`、FFD OFF、131 件立面。柱体没有新增倾角，训练/留出选图与 V2 逐项一致（`1023 + 416`）；两份导出各 131 组。原生产两文件及 V2 目录 12 个文件的 SHA-256 全部一致。现交 Gemini 逐图终审，影像项仍有未通过的回归。
- **产物**　[双视角 08](stage3_refinement/experiments/full_facade_ba_corner_hinge/08_dualview_depth_audit.png) · [八例同原片 07](stage3_refinement/experiments/full_facade_ba_corner_hinge/07_user8_regression_check.png) · [报告](stage3_refinement/experiments/full_facade_ba_corner_hinge/stage3_ba_facade_report.json) · [日志](stage3_refinement/experiments/full_facade_ba_corner_hinge/run.log) · [本体 OBJ](stage3_refinement/experiments/full_facade_ba_corner_hinge/stage3_ba_facade_refined.obj) · [上下文 OBJ](stage3_refinement/experiments/full_facade_ba_corner_hinge/stage3_ba_facade_with_ctx.obj)。`00–08` 九张 PNG 均通过读取校验。
- **机制和复跑**　[立面 BA](stage3_refinement/run_stage3_ba_full_facade.py#L2427) 按 Stage 3A 坐标自动配对。实际前殿东侧是 `SJ-35_north_28/south_29`，西侧是 `SJ-35_north_27/south_27`，南侧编号与原安排举例相反。两个山墙深度标量范围 `±0.20 m`，接入稀疏 Jacobian。仅用软残差的首轮最大差 `8.11 cm`，最终在求解 2D、SfM 和柱顶接触时直接使用相邻两檐线交点，保留 `/0.015` 的局部一致性残差。角科线稿倍率 `1.8`。最终继承 V2 排内相对标高，三组檐层仍整体求解，每件相对进深受 V2 偏离同排拟合线的范围约束。复跑用 `mixgs-viewer` 的 Python 执行立面 BA 脚本，加 `--use-lineart --use-context-dougong --crop-sz 192 --out-dir /home/ctq/下载/work/stage3_refinement/experiments/full_facade_ba_corner_hinge`。

### 几何和回归检查

- **闭合与共面通过**　从实际导出 OBJ 独立反求六角坐斗位置，全部与各自交点吻合到 OBJ 舍入精度，均低于 `2 cm`。五排的进深标准差均改善，范围从 V2 `0.249–1.105 cm` 降至 `0.052–0.196 cm`；每排 `stdZ` 与 V2 一致。柱顶接触最大值 `5.63→1.70 cm`。两套单测共 `19/19` 通过，50 柱无 NaN，求解视图屋顶俯拍泄漏 `0`。
- **影像回归有好有坏**　`SJ-35_north_28` 留出 DT `6.05→5.65 px`，0309/0688 的局部贴合有改善，双圆檩端与交叉梁仍有可见余差。07 的 `SJ-31_east_06`、`SJ-33_south_12`、`col_front_south_06`、`col_baoxia_e12_02` 的同批留出 DT 分别由 `1.94→2.24`、`1.11→1.62`、`2.93→3.34`、`2.65→2.77 px`；`SJ-30_east_18` 没有有效的独立 DT 分数。全殿 SfM 中位距离 `8.78→8.87 cm`，全立面留出 DT `1.58→1.65 px`。08 和 07 已逐例目检，建议结合局部线稿与原片确认，尚不能给出“其余七例全部不退化”的结论。

### 双视角原片

| 构件 | 固定原片 | 方位差与待复核 |
| --- | --- | --- |
| `SJ-30_east_18` | `0173_V` / `0154_V` | `11.3°`，第二张枝叶遮挡，不能充分验证进深。 |
| `SJ-30_east_23` | `0128_V` / `0176_V` | `37.4°`，第二张为拟合视图，核对梁边和柱帽。 |
| `SJ-31_east_06` | `0128_V` / `0174_V` | `28.2°`，较大方位差候选受枝叶遮挡；现用侧斜片是拟合视图。 |
| `SJ-32_east_26` | `0499_V` / `0176_V` | `177.7°`，第二张有灯笼遮挡，核对两侧梁端。 |
| `SJ-33_south_12` | `0473_V` / `0481_V` | `45.3°`，第二张为拟合视图，核对额枋和柱帽。 |
| `SJ-35_north_28` | `0309_V` / `0688_V` | `126.7°`，两张均未用于本构件拟合，优先核对双圆檩和交叉梁。 |

- **接手点**　Gemini 结合 07、08 终审双视角和七例回归，重点看角科端梁、遮挡件以及留出 DT 上升的四例。生产基线保留当前版本。

---

## 立面 BA Context V2 交接给 Gemini（Codex，2026-12-07）

- **状态**　已按 Gemini 安排完成四项修复和 RTX 4060 全量复跑，耗时 `105.1 s`。固定 COLMAP 相机外参、FFD 关闭，仅处理 131 件立面构件（50 柱、63 斗栱、18 门窗/披水）。Stage 2 生产清单、Stage 3 生产 OBJ 和上一轮 `full_facade_ba_context_dougong/` 的全部 10 个文件均通过前后 SHA-256 校验。现交 Gemini 逐图终审。
- **产物**　[试验目录](stage3_refinement/experiments/full_facade_ba_context_v2/) · [07 八案例同原片回归图](stage3_refinement/experiments/full_facade_ba_context_v2/07_user8_regression_check.png) · [06 四个指定斗栱的线稿对照在前四行](stage3_refinement/experiments/full_facade_ba_context_v2/06_dougong_context_5panel_zoom.png) · [逐件 JSON](stage3_refinement/experiments/full_facade_ba_context_v2/stage3_ba_facade_report.json) · [运行日志](stage3_refinement/experiments/full_facade_ba_context_v2/run.log) · [纯本体 OBJ](stage3_refinement/experiments/full_facade_ba_context_v2/stage3_ba_facade_refined.obj) · [含梁柱上下文 OBJ](stage3_refinement/experiments/full_facade_ba_context_v2/stage3_ba_facade_with_ctx.obj)。两份 OBJ 均核对为 131 组，8 张 PNG 均可读取。07 将旧版针孔、旧版径向校正和 V2 径向校正放在相同裁框中，八张照片均未用于对应构件的 BA 拟合。图 6 的 `0154_V` 从上轮 `02_columns_round.png` 核对取得。
- **代码与复跑**　[相机读取](stage3_refinement/run_local_sample_matching_test.py)、[共享投影](stage3_refinement/run_stage3_v10_2_facade_unified.py) 和 [立面 BA](stage3_refinement/run_stage3_ba_full_facade.py) 已接入径向校正、私有哑元与低段柱身聚类、梁柱加权和角科独立 `±0.12 m` 标高。低段稀疏峰按支撑量向 CAD 柱距收缩，受影响柱的 BA 锚定放宽至 `0.075 m`。六型均验证为本体 36、上梁 24、下梁 36 个采样点，柱头每视角 12 点，对应 Jacobian 行数同步。Stage 3A 改用斗栱本体采样，并为向下位移提高点云证据要求，抱厦东初配保住 `3.273 m`，最终三面均值 `3.276–3.282 m`。复跑用 `mixgs-viewer` 的 Python 执行立面 BA 脚本，参数 `--use-lineart --use-context-dougong --crop-sz 192 --out-dir /home/ctq/下载/work/stage3_refinement/experiments/full_facade_ba_context_v2`。
- **投影与回归验证**　`SIMPLE_RADIAL k1=-0.11473846`。`0466_V` 的 `col_front_south_03` 柱轴采样左移 `74.28–100.07 px`，同一帧 6,457 个 COLMAP 观测的重投影误差中位数 `40.87→0.71 px`。`test_bounded_scale_and_cad.py` 13/13、`test_column_nonregression.py` 6/6；50 柱 `any_nan=False`，屋顶俯拍泄漏 `0`，49/50 柱的 XY 中位邻点距离在 `20 cm` 内。全殿 SfM 中位为 `9.81→8.83→8.78 cm`，上一轮终值 `7.70 cm`。柱 XY P90 从上一轮 `7.35 cm` 增至 `12.34 cm`，应与本轮原片改善一并验收。

### Gemini 逐图终审

| 图 | 案例与同一原片 | Codex 自检 |
| --- | --- | --- |
| 1 | `SJ-30_east_18` · `0172_V` | 斗栱与红柱更接近居中，样本依赖同排约束和柱耦合，`0` 训练视图，仍须核对鼻端和横梁。 |
| 2 | `SJ-31_east_06` · `0128_V` | 抱厦梁线向实拍边缘抬回，核对平板枋与大额枋上下边。 |
| 3 | `SJ-33_south_12` · `0473_V` | 柱头与额枋贴合改善，核对下横梁两条边。 |
| 4 | `SJ-35_north_28` · `0309_V` | 坐斗底 `4.7792 m`，角科相对同行独立下调 `2.23 cm`。交叉梁和两端圆檩仍有局部错位。 |
| 5 | `col_front_south_06` · `0484_V` | 一整柱宽的右偏明显减小，绿框还有局部横向余差。 |
| 6 | `col_baoxia_e12_04` · `0154_V` | 相对 Stage 2 的最终 `ΔY` 从旧试验 `−18.61 cm` 改为 `+0.21 cm`，绿框回到红柱。 |
| 7 | `col_front_south_03` · `0466_V` | 绿框回到原片红柱，柱脚和柱帽边缘可逐像素复核。 |
| 8 | `col_baoxia_e12_02` · `0156_V` | 相对 Stage 2 的最终 `ΔY` 从 `−1.1291 m` 改为 `+0.0354 m`，回到被枝叶局部遮挡的红柱。 |

- **接手点**　Gemini 对照 06、07 终审八例，重点核对图 1 的独立照片证据、图 4 的交叉梁和图 5 的柱边余差，并结合整体 SfM 与柱位指标决定是否提升为生产基线。

---

## 本轮接手点

- **远程状态注意（2026-12-07）**：AutoDL `connect.bjb2.seetacloud.com:26813` 当前关闭。**本地已全部离线完成并验证 3 项核心升级**（原生产 [stage2_manifest.json](stage2_assembly/stage2_manifest.json) 与 [stage3_facade_refined.obj](stage3_refinement/stage3_facade_refined.obj) 暂保持未覆写）：
  1. **Stage 1 全套 17 个模型按 2018 官方图纸毫米重建**（[build_all_17_components.py](stage1_components/build_all_17_components.py) · [图纸叠图](stage1_components/stage1_17_cad_overlay_verify.png)）。
  2. **Stage 2 源头 4 项偏移 Bug + 门窗外表面齐平安装已修复并在本地跑通对照**（[run_stage2_pipeline.py](stage2_assembly/run_stage2_pipeline.py) → `stage2_assembly/experiments/stage2_fixed_local/`）：`160 → 158` 实例（去重 2 个重复 `SJ-32` 角科），**未跑 Stage 3 整殿初始 SfM 中位距离直接从 `20.6 → 13.6 cm`（`-34.0%`）**，斗栱 `20.9 → 9.9 cm`，柱最大误差 `73.4 → 28.9 cm`（`col_west_QZ14` 确认未缺失，已解救）。
  3. **Stage 3 v10.2 代码已接入 [bounded_scale_refiner.py](stage3_refinement/bounded_scale_refiner.py)**（[run_stage3_v10_2_facade_unified.py](stage3_refinement/run_stage3_v10_2_facade_unified.py)），本地 14 张原片抽样叠图已验证（[local_sample_matching_audit.png](stage3_refinement/experiments/local_sample_matching_audit.png)）。
  4. **已完成整殿立面 131 件“先点云匹配 → 紧贴表面 `track` 选图 → 固定相机结构化联合 BA”本地 CPU 全量实测并逐张肉眼自检**（[run_stage3_ba_full_facade.py](stage3_refinement/run_stage3_ba_full_facade.py)，输出至 `stage3_refinement/experiments/full_facade_ba_local/`，原生产文件未覆写，含 `--dense-ply` 与 GPU `--use-sam` 接口）：
     - **耗时 `100.5 s`**（`Stage 3A` 纯 3D 点云 `1.0 s` + 紧贴表面 `track` 选图与 `323` 张原片单次多线程解码 `52.7 s` + 稀疏雅可比 `383` 维 `trf+soft_l1` 联合 BA `41.1 s`；`/home/ctq/下载/考古/` 本地仅有稀疏 `sparse_enu`，无稠密 MVS `.ply`）。
     - **选图净化**：先用 Stage 3A 对齐网格再按紧贴表面距离（`r=0.14–0.18 m`）+ 斗栱屋瓦顶限（`z ≤ z_max + 0.06 m`）+ 檐下仰角（`elev ≤ -1°`）+ 暗绿柏树叶过滤选图，拦下 `160` 个屋瓦点与 `12` 张树叶切片，**屋顶俯拍泄漏 `0` 张**；可见覆盖 **`130/131`（99.2%）**，共 `1,001` 训练 + `407` 留出 = `1,408` 切片，中位 **`10+4` 视角**、方位角弧度 **`109.9°`**。
     - **三步定量指标（`Stage 2 → Stage 3A 点云 → Stage 3B 联合 BA`）**：整体 3D SfM 中位 **`9.8 → 7.7 → 7.1 cm`**；50 柱 1-to-1 匹配 **`44/50`**，`k=15` XY 中位/P90 **`6.7/13.3 → 2.9/7.1 → 3.2/7.3 cm`**（`≤20 cm = 49/50 = 98.0%`, `any_nan=False`）；63 斗栱 **`11.0 → 8.8 → 7.7 cm`**（`stdZ = 0.32–1.06 cm`，抱厦环檐联立 `east=3.157 / north=3.177 / south=3.165 m` 消除 `+30 cm` 跳变）；18 门窗/栏板/披水 **`14.7 → 11.8 → 12.5 cm`**；留出 2D DT：斗栱 `2.15 → 2.09 px`、门窗 `4.55 → 4.26 px`；柱顶承重接触误差中位/最大 **`2.3 / 11.1 cm`**；建筑偏航 **`+1.698°`**（`Δ=+0.003°`）；状态：`HIGH_BA=116, ROLLBACK_TO_3A=10, COUPLED_RESCUE=2, ROW_CONSENSUS_OCCLUDED=2, ACCEPTED_BA=1`。
     - **产物与 6 张已自检留出叠图**：[stage3_ba_facade_refined.obj](stage3_refinement/experiments/full_facade_ba_local/stage3_ba_facade_refined.obj)（`26.3 MB`）· [报告](stage3_refinement/experiments/full_facade_ba_local/stage3_ba_facade_report.json) · [00 关键件三步对比](stage3_refinement/experiments/full_facade_ba_local/00_key_cases_3step.png) · [01 方柱 23/23](stage3_refinement/experiments/full_facade_ba_local/01_columns_square.png) · [02 圆柱 27/27](stage3_refinement/experiments/full_facade_ba_local/02_columns_round.png) · [03 门窗披水 18/18](stage3_refinement/experiments/full_facade_ba_local/03_doors_windows_canopy.png) · [04 斗栱上 31](stage3_refinement/experiments/full_facade_ba_local/04_dougong_part1.png) · [05 斗栱下 31](stage3_refinement/experiments/full_facade_ba_local/05_dougong_part2.png)。
     - **诚实记录残余小项**：① `SJ-35_north_28` 主留出图 `0309_V.JPG` 三臂对准（`14.54→3.43 px, 8 cm`），但次图 `0152_V.JPG` 含黄褐色枯柏枝叶（`R≈G>B`）未触发绿叶阈值；② `SJ-32_east_21`（抱厦东北外角）为唯一 `0` 视图遮挡件，安全锁定在外墙角交点+环檐；③ `col_west_QZ12` 未匹配到红色 SfM 簇（回退 `3A` 行线 `12.2 cm`），`0429_V.JPG` 中处昏暗砖墙前，待人工复核实况；④ CPU 双边滤波 DT 致 `Z_ring`（`3.16 m`）与前殿南 `Z`（`4.64 m`）比 GPU SAM（`3.24 / 4.69 m`）略低 `5–8 cm`，且强先验 `w_prior_sc` 将全部 20 组尺度锁定在 `1.000`。
  5. **本地 RTX 4060 GPU `512×512` 线稿模型横向实测完成**（确认本机 `mixgs-viewer` 可直接调用 `RTX 4060 Laptop GPU`, `torch 2.5.1+cu124`；脚本 [compare_lineart_models.py](stage3_refinement/experiments/compare_lineart_models.py)，权重存 `stage3_refinement/experiments/lineart_weights/{MTEED,sk_model,sk_model2}.pth`）：
     - **对照图**：[RAW 原图版](stage3_refinement/experiments/lineart_models_compare_raw.png) · [暗部提亮版](stage3_refinement/experiments/lineart_models_compare_shadowlift.png)（6 个典型构件：`SJ-33/34/35`、`SJ-39` 顺/逆光、`SJ-26` 圆窗）。
     - **结论**：**`ControlNet Lineart Realistic`（`sk_model.pth`, `49.0 ms/张`，比旧 SAM `1,153 ms` 快 `23.5×`）完胜**——彻底擦白砖墙砖缝、保留 1 px 连续细线；`Lineart Coarse`（`sk_model2.pth`, `49.3 ms/张`）作粗阶段底图；`MTEED / Anyline` 砖缝过密淘汰。
  6. **已完成整殿立面 131 件 GPU `Lineart Realistic+Coarse @ 512px` + 3D Z-buffer 消隐联合 BA 全量实测并自检 6 张分表**（[run_stage3_ba_full_facade.py](stage3_refinement/run_stage3_ba_full_facade.py) `--use-lineart --crop-sz 192`，本机 **RTX 4060** 总耗时 **`194.4 s`**，已缓存全部 `1,654` 张线稿至 `stage3_refinement/experiments/lineart_cache_512/`，后续复跑约 `~55 s`；原生产文件未覆写）：
     - **核心改进（vs CPU 双边滤波版）**：① BA 精阶段残差 cost 降 **`32%`**（`4,106 → 2,796`，求解 `41.1 → 36.3 s`）；② 门窗/披水留出 2D DT 改善 **`-15.0%`**（`3.00 → 2.55 px @ 192px`，vs 双边 `-6.4%`：`4.55 → 4.26 px`），SfM `12.5 → 12.1 cm`（`SJ-21_east_03: 4.18→2.13 px`、逆光 `SJ-39_north_05: 3.63→2.73 px`、`SJ-31_north_15: 4.55→3.31 px`）；③ 未匹配内柱 `col_baoxia_e11_01` 拉回 **`34.5 → 20.2 cm`**（`4.87→2.73 px`，vs 双边 `27.2 cm`）；④ 柱顶承重接触中位 **`2.3 → 1.7 cm`**；⑤ 斗栱同排平整度 `stdZ` 收紧至 **`0.35–0.74 cm`**（抱厦三面环檐 `3.164 / 3.173 / 3.173 m` 差 `≤9 mm`）；⑥ 放宽 `4×` 尺度先验后 **12/13 型号 + 7/7 柱区自然收敛在 `0.990–1.000`**（印证 2018 官图 1:1 精度，无双边缩边假象），仅 `SJ-21 = 0.976` 通过联合留出门禁（`+0.446 px, -0.64 cm`）。
     - **其余指标**：`130/131` 可见（`1,425` 切片、中位 `10+4` 视角、`0` 屋瓦泄漏），整体 SfM 中位 `7.3 cm`（80 可见细节 `8.9 cm`、柱 XY `3.0 / P90 8.3 cm`、`49/50≤20 cm`、`any_nan=False`），状态 `HIGH_BA=114, ROLLBACK_TO_3A=13, COUPLED_RESCUE=2, ROW_CONSENSUS_OCCLUDED=2`。
     - **产物（`stage3_refinement/experiments/full_facade_ba_lineart/`）**：[OBJ 26.3 MB](stage3_refinement/experiments/full_facade_ba_lineart/stage3_ba_facade_refined.obj) · [报告](stage3_refinement/experiments/full_facade_ba_lineart/stage3_ba_facade_report.json) · [00 关键件 5 联图(含线稿叠绿线)](stage3_refinement/experiments/full_facade_ba_lineart/00_key_cases_3step.png) · [01 方柱 23/23](stage3_refinement/experiments/full_facade_ba_lineart/01_columns_square.png) · [02 圆柱 27/27](stage3_refinement/experiments/full_facade_ba_lineart/02_columns_round.png) · [03 门窗披水 18/18](stage3_refinement/experiments/full_facade_ba_lineart/03_doors_windows_canopy.png) · [04 斗栱上 31](stage3_refinement/experiments/full_facade_ba_lineart/04_dougong_part1.png) · [05 斗栱下 31](stage3_refinement/experiments/full_facade_ba_lineart/05_dougong_part2.png)。
     - **待用户拍板**：是否将该 `Lineart-BA` 产物提升替换生产基线，以及后续进入**屋顶精修**还是先做 **20–30 张人工描边真值评测 / 下游 3DGS 消融**。
  7. **外挑斗栱角语义过滤 + 1 px 消隐线稿 8 件小样验证通过（2026-12-07，RTX 4060，`17.7 s`）**（[test_dougong_nose_lineart.py](stage3_refinement/experiments/test_dougong_nose_lineart.py) · [5 联总图](stage3_refinement/experiments/dougong_nose_lineart_sample.png) · [2× 外挑角特写](stage3_refinement/experiments/dougong_nose_zoom_closeup.png) · [JSON](stage3_refinement/experiments/dougong_nose_lineart_sample.json)）：
     - 定位并修复旧版 `SJ-30_east` 掉低 `-11 cm` 的根因：`extract_3d_crease_samples` 按最长边截断 + `min_seg=0.035 m` 全采在了顶部 `0.815 m` 水平横梁（`fang_beam / yanlin_purlin`）上，丢弃了短曲边外挑角（`ang_beak / cloud_shuatou`）。
     - **待确认**：是否补偿柱心单侧外表面偏移（约 `-r/2` 内缩 `6–10 cm`）并放宽 `dn_row` 后复测这 8 件，再并入整殿 131 件。
  8. **均衡语义配额 + 去内部穿插边 + 局部零均值 4 方向 `Local-NCC` + 硬拓扑 8 件复测（2026-12-07，RTX 4060，`21.0 s`）**（[test_dougong_balanced_lineart.py](stage3_refinement/experiments/test_dougong_balanced_lineart.py) · [5 联总图](stage3_refinement/experiments/dougong_balanced_lineart_sample.png) · [2× 整斗栱特写](stage3_refinement/experiments/dougong_balanced_zoom_closeup.png) · [JSON](stage3_refinement/experiments/dougong_balanced_lineart_sample.json)）：
     - 相比上轮“仅外沿鼻尖”，**明显对齐数从 `2/8` 升至 `5/8`**（`SJ-30_east_18` 回到红柱正中、`east_23`、`SJ-31_east_06` 坐斗/昂嘴/六斗全扣实、`SJ-34_south_19` `4.657 m` 不再穿入红椽、`SJ-35_north_28` `4.872 m` 坐上角柱三臂对称、`29→8 cm`）；`SJ-32_east_26` 去 `corner_vase` 后 `ValNCC +0.07→+0.31, 22→9 cm`；剔除内部穿插假边 `38–190` 条/件；**`Local-NCC` 诚实抓出了退步的 `SJ-30_east_12`（`S2 +0.21 > NEW +0.10`）**。
     - **2× 双视角立体暴露出一个系统性几何偏置**：见下方第 9 项精确定位。
  9. **双视角立体三角化 + 8 件 Oracle 精确对齐验证（2026-12-07，破解全部根因）**（[oracle_exact_match_proof.py](stage3_refinement/experiments/oracle_exact_match_proof.py) · [5 联证明图](stage3_refinement/experiments/dougong_oracle_5panel_proof.png) · [16 视角双目 2× 特写](stage3_refinement/experiments/dougong_oracle_dualview_zoom.png) · [尺度扫描图](stage3_refinement/experiments/oracle_scale_sweep_all8.png)）：
     - **查出 4 个真实硬 Bug / 物理事实（解释了此前为何无论怎么调 BA 都对不上）**：
       1. **`zuodou_xy()` 偏置 `15.7 cm`**：原代码 `z ≤ z_min + 0.12 m` 误把 `ang_beak`（`z_min=0.082 m, y=+0.420 m`）算进坐斗底面，导致**所有 `SJ-30/31/32` 枢轴整体错位 `(-0.107+0.420)/2 = 0.1565 m`**（改为 `z ≤ z_min + 0.045 m` 立刻归零）。
       2. **`col_baoxia_e12_02` 在 `3A` 错配跳移 `-1.136 m`**：从 `-11.48` 跳到 `-12.62 m`，直接把 `SJ-30_east_12` 拖离真红柱。
       3. **实建斗栱尺寸显著小于 2018 大样图注记（此前缩放被锁在 `[0.90, 1.10]`！）**：`0128`（正东 25 m）+ `0176`（斜 48° 5.4 m）双目三角化 + 8 件尺度扫描证实：**抱厦 `SJ-30 / SJ-31 / SJ-32` 真实统一尺度仅约 `0.72–0.74×`**（如 `SJ-30` 宽 ~`60 cm` 而非图注 `81.5 cm`；且 `cloud_shuatou` 外挑略深 ~`4–5 cm`），真底高 **`Z ≈ 3.32–3.34 m`**，柱轴心较外表面 SfM 偏西内缩 **`~7–10 cm`**；**前殿 `SJ-34 / SJ-35` 真实尺度约 `0.85–0.92×`**（`Z ≈ 4.66 / 4.82 m`）。
       4. **为何稀疏 SfM 反而把模型拉歪**：`SJ-30_east_23` 双目完全对齐时（`s=0.73, Z=3.326`）SfM 是 `8.1 cm`，反而大于过大的 `s=1.00, Z=3.273`（`5.9 cm`）——因为过大且偏低的模型向下碰到了亮处彩画额枋的密集 SfM 点！
     - **下一步（待用户确认）**：将这 3 项通用修复（`zuodou_xy` `0.045 m`、修复 `col_baoxia_e12_02` 错配、放宽同型斗栱共享缩放至 `[0.65, 1.15]` + 允许 `s_depth` 独立微调）写成全自动管线并重跑全殿立面。
  10. **全部 6 个斗栱元件按 2018 官方大样图（含沿檐上下横梁与下方柱头上下文，去背面室内尾梁）重新建模并验收通过（2026-12-07）**（[build_all_17_components.py](stage1_components/build_all_17_components.py) · [验证脚本](stage1_components/verify_dougong_6_rebuilt.py) · [18 视角图纸叠图](stage1_components/stage1_dougong_6_rebuilt_3view_verify.png) · [18 视角 3D 图库](stage1_components/stage1_dougong_6_rebuilt_3d_gallery.png)）：
      - **核心结构升级**：本地原点 `(0,0,0)` 严格锚在坐斗底心（保证 Stage 2 `z + z_cad` 挂载高度不变）；新增 `ctx_*` 语义分组（`ctx_yanlin`, `ctx_dianban`, `ctx_fang_beam`, `ctx_pingbanfang`, `ctx_efang`, `ctx_column_stub`）并记录人工折断口 `cut_planes_m`（后续线稿匹配自动过滤人工截断边，保留真实通长梁线、柱边及 `SJ-35` 外露 S 形卷杀霸王拳端头）；同步双导出带上下文的 `SJ-XX.obj/.ply` 与纯本体 `SJ-XX_body.obj/.ply`，**按用户要求省略全部背面（`-Y` 室内侧）尾梁/抱头梁后段**。
      - **发现并修正 2018 图签互换与旧版几何偏差**：实拍 `0172_V.JPG` 证实抱厦柱头科 `SJ-30`（柱顶）实际对应 `page-11.png`（宽 `200 mm` 耍头 + `230 mm` 中心斗 + 宽 `110 mm` 昂嘴 + `Φ310 mm` 柱头，本体 `875×665×580`，全节点 `1208×665×1060 mm`），抱厦平身科 `SJ-31`（柱间）实际对应 `page-10.png`（薄 `60 mm` 耍头 + 无柱头，本体 `815×905×500`，全节点 `1208×905×1015 mm`）；`SJ-32` 抱厦角科按 `page-12.png` + `0499_V.JPG` 重建（含实拍确认存在的角部汤瓶 `corner_vase` 独立分组 + `Φ310 mm` 柱头，`1045×1045×1115 mm`，对称最大误差 **`0.000 mm`**）；前殿 `SJ-33/34/35` 修复旧版被压扁的圆檐檩为实尺 `Φ250 mm`（`z=320..570 mm`）+ `65 mm` 垫板 + `270×90 mm` 平板枋 + `115×180 mm` 大额枋 + 实测坐斗宽（`SJ-33` `330×215`、`SJ-34/35` `215×215`）+ 拱眼卷瓣 + `Φ230 mm` 柱头（`SJ-33/35`），`SJ-35` 含两端 S 形卷杀大额枋出头，对称最大误差 **`0.000 mm`**。
      - **单元测试**：`test_bounded_scale_and_cad.py` **`11/11` 通过**（`0.018 s`，零警告）。**待用户验收 6 件新版斗栱模型后再接入 Stage 2 / Stage 3 `Lineart` 联合匹配。**
  11. **新版带梁柱上下文斗栱接入整殿 131 件 `ControlNet Lineart @ 512px` 联合 BA 实测完成并逐张自检（2026-12-07，本地 RTX 4060，`151.2 s`，原生产文件未覆写）**（[run_stage3_ba_full_facade.py](stage3_refinement/run_stage3_ba_full_facade.py) `--use-lineart --use-context-dougong --crop-sz 192` → `stage3_refinement/experiments/full_facade_ba_context_dougong/`；注：用户提供的远程 `connect.nmb1.seetacloud.com:39180` 已核查为全新空容器 `TITAN Xp 12GB`，无原片与 SfM 数据，留作后续 3DGS 训练）：
      - **核心升级**：修复 `zuodou_xy()` `0.045 m` 枢轴偏置与柱网匈牙利匹配 `max_d=0.65 m`（彻底修复 `col_baoxia_e12_02` 错配，`12.8 → 8.0 cm`）；斗栱按 `cut_planes_m` 过滤人工折断口边，采用语义均衡采样（本体 48 + 上檩枋 16 + 下平板枋/额枋 24）+ `ctx_column_stub` 每视角 10 点解析圆柱切边残差；放宽斗栱同型缩放到 `[0.70, 1.12]`；双导出干净纯本体整殿 [stage3_ba_facade_refined.obj](stage3_refinement/experiments/full_facade_ba_context_dougong/stage3_ba_facade_refined.obj)（`27.1 MB`）与含上下文整殿 [stage3_ba_facade_with_ctx.obj](stage3_refinement/experiments/full_facade_ba_context_dougong/stage3_ba_facade_with_ctx.obj)。
      - **定量与肉眼实测**：`130/131` 可见（`1,009+415=1,424` 切片、`0` 屋瓦泄漏）；状态 **`HIGH_BA = 118`**（`ROLLBACK_TO_3A` 从 `13 → 7`）；柱顶承重接触中位/最大 **`0.9 / 6.6 cm`**（原 `1.7 / 11.1 cm`）；柱 XY `k=15` **`2.9 / P90 7.3 cm`**（`49/50 ≤ 20 cm`, `any_nan=False`）；同排平整度 `stdZ = 0.11–0.62 cm`（抱厦环檐 `3.205 / 3.209 / 3.213 m` 差 `≤8 mm`，前殿南 `4.650 m` / 北 `4.733 m`）；整体 SfM 中位 `9.8 → 8.2 → 7.7 cm`，留出 2D DT 斗栱 `2.10 → 2.03 px`、门窗 `3.00 → 2.50 px`；学习尺度自然收敛：`SJ-30=0.952, SJ-31=0.957, SJ-32=0.942, SJ-33/34/35=1.000`（图签互换修复后抱厦亦回到 ~95% 官图实尺！）。
      - **已自检 7 张留出叠图**：[06 6 型斗栱 2× 5 联放大图](stage3_refinement/experiments/full_facade_ba_context_dougong/06_dougong_context_5panel_zoom.png) · [00 关键件](stage3_refinement/experiments/full_facade_ba_context_dougong/00_key_cases_3step.png) · [01 方柱](stage3_refinement/experiments/full_facade_ba_context_dougong/01_columns_square.png) · [02 圆柱](stage3_refinement/experiments/full_facade_ba_context_dougong/02_columns_round.png) · [03 门窗披水](stage3_refinement/experiments/full_facade_ba_context_dougong/03_doors_windows_canopy.png) · [04 斗栱上](stage3_refinement/experiments/full_facade_ba_context_dougong/04_dougong_part1.png) · [05 斗栱下](stage3_refinement/experiments/full_facade_ba_context_dougong/05_dougong_part2.png) · [报告](stage3_refinement/experiments/full_facade_ba_context_dougong/stage3_ba_facade_report.json)。
      - **诚实记录残余小项**：抱厦东 `Z = 3.205 m` 在正视图 `0131_V` 上似略低约 `2–4 cm`（平板枋青线贴在白回纹带下沿），前殿北角 `SJ-35_north_28`（`4.736 m`）两圆檩端与实拍莲花檩头基本重合但略低约 `3–5 cm`；`SJ-31_east_14` 被古柏遮挡（仅 1 张遮挡图，安全锁在同排线上）。**待用户审阅 `06_dougong_context_5panel_zoom.png` 后确认是否微调/提升为生产基线并同步至远程服务器。**
- **待服务器恢复后一键执行**：上传 `stage1_components/models/`、`run_stage2_pipeline.py`、`bounded_scale_refiner.py`、`run_stage3_ba_full_facade.py`，以 `--use-sam` 跑通整殿立面并自检 6 张分表，经用户批准后替换生产文件并清理旧产物。

### Codex 接手点（2026-12-07）

- **Karpathy 技能已可用。** Codex 已识别 [$karpathy-guidelines](/home/ctq/.agents/skills/karpathy-guidelines/SKILL.md)。本地目录与上游 `multica-ai/andrej-karpathy-skills` 的 `main` 提交 `2c606141936f1eeef17fa3043a72095b4765b9c2` 均仅包含 `SKILL.md`，已逐字节确认一致。已满足安装请求，无待办。
- **MeshLab 已用软件渲染打开阶段 1 的全部 17 个构件 OBJ。** 同一 MeshLab 2025.07 窗口中每件各有一个临时 `.mlp` 项目，可在 `Windows` 菜单按编号切换。已目视核对 17 项菜单和 `SJ-39` 网格显示，日志有 17 次 OpenGL 4.5 初始化。临时项目、日志和核对截图在 `/tmp/meshlab-stage1-1agqkay6/`。启动时为 MeshLab 单次传入 `__GLX_VENDOR_LIBRARY_NAME=mesa LIBGL_ALWAYS_SOFTWARE=1`。
- **NVIDIA 硬件渲染待重启后复核。** 12 月 7 日更新后，用户态库和磁盘模块为 `595.112.07`，运行中的内核仍加载 `595.99.02`。失败的 MeshLab 进程已在 `/var/log/kern.log` 记录 `NVRM: API mismatch`。保存工作并重启后，复查 `nvidia-smi`、`glxinfo -B` 和双击 OBJ。

- **柱定位色差泛化已完成本地对照，试验单独保留。** 从 17 处几何支持的柱身及邻域样本自动选取 RGB 对比方向。照片分支用相同点集和视图重跑 v6.1。固定计算设置后，51 根柱和 4 个圆窗的 573 组构件与照片对照（含 218 组留出图）全部与原版一致，5 张独立描边的核对结果也一致。原版默认计算设置下重复运行会波动，复跑条件见报告的 `controlled_cpu_settings`。点云分支用 v10.1 的原匹配程序对照阶段 2 的 50 根柱，原色均匹配 41 根且柱位和匹配状态一致。两种 RGB 通道换色回放中，新方法仍匹配同样的 41 根，固定红度分支均匹配 0 根。换色试验覆盖点云和照片色差输入，真实跨建筑待验证。按用户要求，相同结果只保留独立试验，生产代码和现有模型保留原样。[试验入口](stage3_refinement/experiments/column_adaptive_color/run_adaptive_photo_alignment.py) · [逐项报告](stage3_refinement/experiments/column_adaptive_color/comparison_report.json)
- **斗栱立面识别的高度泛化已完成独立试验。** 实际入口是 [斗栱模板匹配](cad_3view_demo/run_generalized_hd_matching.py#L209)。新版扫描整张已标定立面的高度，用横向重复的斗栱纹样找出各层，再让同一位置的模板用原图墨线比对决定归属。南大寺东、南、北、西立面分别为 22、22、21、0，全部 65 个原有检测的位置、类别、方向和评分完全一致。用当前阶段 2 程序重新挂载，去重后 63 件的三维几何和 SfM 距离逐件一致。52 件有既有照片可复投影，像素位移为 0。其余 11 件的三维输入已逐件核对。保留生产脚本、匹配报告、阶段 2 清单和 v10 模型原样。[试验入口](cad_3view_demo/experiments/adaptive_bracket_rows/run_trial.py) · [逐项对照报告](cad_3view_demo/experiments/adaptive_bracket_rows/comparison_report.json)
- **重檐试验**：取南大寺东立面真实线稿和完整柱头支承区复制成上下两层，各 22 件。原版只找到下层 22 件，新方法找齐 44 件，位置、类别、方向与复制基准一致。此项是合成图验证，真实重檐建筑待实测。运行 `mixgs-viewer` 的 Python 对该试验目录进行 unittest discover，4 项通过，既有剖面测试 3 项通过。
- **剖面标定和斗栱进深传播已做独立对照，未替换生产。** 对原图核对后，以抱厦⑨–⑩和⑪–⑫的尺寸单独定比例，⑩–⑪回算为 4.136 m，对照图注 4.170 m，差 3.4 cm（旧值差约 13 cm）。完整控制点拟合用于实际搜索。平面图两端的 2–2 标记分别给出两条相同的短划，按本地 CAD 原点对应 Y 约 −1.06 至 −0.23 m，切面仍未取得唯一坐标。抱厦⑫轴的外檐承托线在剖面中可定位，坐斗接触测得约 4.075 m。它是剖面投影控制，南北立面的进深需要另外绑定。控制点由原图核对后录入。
- **传播试验结果。** 用剖面候选与多高度 SfM 证据绑定进深，只按相近深度、同檐层、同支承类型且两侧均有证据的邻件内插，角科需独立支承。逐件对照 65 件，59 件有 127 组既有原片参考，6 件照片证据不足。当前几何方法产生 4 个点云 P50/P90 均不变差的建议，但 SJ-31_east_06/11/13/15 各有原片指标变差。额外用首张照片选择调整幅度、保留其余视图验收后，没有建议获准写入。生产代码、模型和清单保留原样。7 项新测试及 3 项原剖面测试通过。[试验入口](stage3_refinement/experiments/section_supported_rows/run_trial.py) · [逐件报告](stage3_refinement/experiments/section_supported_rows/comparison_report.json)
- **接手点**：续核对 2–2 具体剖切位置和横向剖面的轴网对应，并结合两侧照片与可见 SfM 面验证实际坐斗接触。确证后再扩大到其他檐层及北、南侧，当前没有对尚未绑定的 43 件跨区传播。真实跨建筑验证仍待有配套平立剖和点云的第二案例。


## 已完成（2026-12-03，Gemini）

- **引擎 A — `v5.2` 无偏重提示 SAM 精修（屋顶孤立构件）**：[s3v5_exact_photo_match.py](line_enhanced_sfm/v2_structured/s3v5_exact_photo_match.py) · [test_s3v5_exact_photo_match.py](line_enhanced_sfm/v2_structured/test_s3v5_exact_photo_match.py)（5/5 通过）
  - 修复 `render_silhouette` 外扩膨胀 Bug（`dilate → 填洞 → 同半径 erode`，零偏置），加入构件族保特征参数化与 3D 遮挡剔除。
  - `rear_baoding`（通过）：留出图达 **`0.410→0.710` (`46 px`)**、**`0.485→0.810` (`19 px`)**、`0.454→0.601` (`59 px`)。[报告](line_enhanced_sfm/v2_structured/output/v5_2_exact_photo_match/v5_report.json) · [叠图](line_enhanced_sfm/v2_structured/output/v5_2_exact_photo_match/v5_photo_verification.png)
  - `rear_chiwen_north`（通过）：3/4 留出图显著改善（`81 / 70 / 133 px`）。
- **引擎 B — `v6.1` 零 SAM 内外材质对比度 + 8-方向边缘对齐（立面几何构件，~5 秒/构件）**：[s3v6_edge_alignment.py](line_enhanced_sfm/v2_structured/s3v6_edge_alignment.py) · [test_s3v6_edge_alignment.py](line_enhanced_sfm/v2_structured/test_s3v6_edge_alignment.py)（3/3 通过）
  - 解析投影圆柱左右切线母线、圆窗完整正圆外框+内部窗棂线稿，结合**内外红度对比度（打破砖缝/窗棂密集边缘陷阱，免疫空调管与前景红柱遮挡）**与 8-方向边缘距离场。[报告](line_enhanced_sfm/v2_structured/output/v6_1_oriented_edge_match/v6_report.json) · [叠图](line_enhanced_sfm/v2_structured/output/v6_1_oriented_edge_match/v6_edge_verification.png)
  - **`column_south_08`（全自动零标注通过）**：4 张自动留出图边缘命中率 `69% / 100% / 99% / 94%`（中位 `3.4–10.0 px`）；用独立人工描边真值 [column_south_08_photo_labels.json](line_enhanced_sfm/v2_structured/column_south_08_photo_labels.json) 交叉考核（零参与训练）：全部 5 张真值图大幅提升（`0432` IoU **`0.775→0.896`**, P90 `15.0 px`；`0124` `0.591→0.788`, **`8.5 px`**；留出 `0120/0123` `0.636→0.725 / 0.596→0.632`, `14.3 / 15.0 px`），3D 物理柱径 **`0.268 m`**（距近景实测真值 `0.281 m` 仅差 1.3 cm）。
  - **`circular_window_south_02`（全自动通过）**：完美正圆严丝合缝套住红木圆窗与青砖券拱交界，免疫前景红柱遮挡。
  - **`circular_window_south_00`（全自动通过）**：从初始偏出近 1 米的青砖墙精准拉回红木圆窗正中央，完全免疫下方白色空调管与前景红柱遮挡。
  - **`baoxia_3d_dougong_bay_03`**：已彻底剔除屋顶俯拍 `0140`，4 张正面图初始位置即已较准（留出中位 `4.2–9.4 px`，90%–96% 命中 15px 内），安全保留原几何。
- **全流程论文级技术白皮书（Word 文档 + 4 张 300 DPI 中文流程图）**：[济南清真南大寺_线稿辅助三维重建全流程白皮书.docx](济南清真南大寺_线稿辅助三维重建全流程白皮书.docx)（生成脚本：`docs/generate_flowcharts.py`、`docs/build_whitepaper_docx.py`），涵盖 8 章论文级大纲、小白速览与术语词典、4 张全流程高清图与 3 张真实精修对比图。
- 复跑命令（`mixgs-viewer` 环境）：
  - 单元测试：`python -m unittest discover -s line_enhanced_sfm/v2_structured -p "test_s3v*.py" -v`
  - 立面几何构件（零 SAM）：`python line_enhanced_sfm/v2_structured/s3v6_edge_alignment.py --output-dir <新目录>`
  - 屋顶孤立构件（无偏 SAM）：`python line_enhanced_sfm/v2_structured/s3v5_exact_photo_match.py --device cpu --output-dir <新目录>`

## 下一轮接手点

- 编写统一调度脚本，按构件族自动路由整殿 110 个构件：
  - `cylinder_column`（51 个）与 `planar_fenestration`（17 个）走 `v6.1`（零 SAM，预计总耗时 < 6 分钟）；
  - `elliptical_finial`（1 个）与 `volumetric_sculpture`（17 个，含鸱吻与脊兽）走 `v5.2` 无偏重提示 SAM；
  - `volumetric_dougong` / `planar_bracket` / `planar_wall` 走 `v6.1` 保守验证并检查整殿连接性。
- 补全 `circular_window_south_00` 在 Step 2 点云中因柱遮挡缺失的局部点云（用已精准对齐的正圆边界+对称窗棂补齐），合并生成最终整殿精修点云与 3DGS 线稿增强先验。

## 方法流程图（2026-12-04，Codex）

- [论文总图 PDF](docs/figures/reconstruction_method_framework.pdf) 与 [300 DPI PNG](docs/figures/reconstruction_method_framework.png) 已核验。图中保留构件先验与整殿自动线网的并行关系，训练和留出照片分别流向双引擎精修与独立验收。虚线标记线网到实例的衔接、整殿调度、SfM 融合与 3DGS 验证。[整殿线网报告](line_enhanced_sfm/v2_structured/output/auto_architectural_features/architectural_features_report.json)
- [图纸标定、语义先验与构件建模详图 PDF](docs/figures/calibration_component_modeling.pdf) 与 [300 DPI PNG](docs/figures/calibration_component_modeling.png) 已核验。图中说明前期大模型辅助读图，件型与区域固化为配置和代码，SfM 提供柱心和进深，程序建模时写入 RGB。用原先验验证了 7 路颜色粗分，按空间规则细分或归并为 8 个建模族、110 个实例。图中保留实测图纸和模型样例。
- [单构件多视图照片精修与留出验收详图 PDF](docs/figures/multiview_component_refinement.pdf) 与 [300 DPI PNG](docs/figures/multiview_component_refinement.png) 已核验。图中按已运行的 v5.2 剪影与 v6.1 方向边缘方法，画出投影选图、训练拟合、留出验收与保留原几何的条件。实测留出样例为宝顶 `0253`、宝顶 `0245`、南圆柱 `0269`、南圆窗 `0440`。第二格按批注换成轮廓更清晰的宝顶 `0245`，用原照片和已导出几何重绘，复算指标与 v5.2 原报告一致。渲染比对确认修改仅在第二格内。

## 新三阶段重构管线（2026-12-06，Gemini — 远程 RTX 4090 + 本地同步）

- **服务器工作区**：`ssh -p 26813 root@connect.bjb2.seetacloud.com` → `/root/autodl-tmp/nandasi_cad3d/`（RTX 4090 24GB，`mixgs` 环境，数据盘 38GB 空闲）。
- **【阶段 1 — 已批准通过】**：17 个外立面大样统一 3D 建模（已升级真实外花纹镂空浮雕、平滑多层倒角脊饰、S 形曲木撑筒瓦披水）+ 四张 2.8K 高清立面零误报匹配（本地 [stage1_components/](stage1_components/) 与服务器 `/root/autodl-tmp/nandasi_cad3d/stage1_components/` 同步）。
- **【阶段 2 — 已完成，待用户验收】**：远程 RTX 4090 服务器执行整殿结构重建与 35 万点 COLMAP SfM 配准，本地 [stage2_assembly/](stage2_assembly/) 与服务器 `/root/autodl-tmp/nandasi_cad3d/stage2_assembly/` 同步：
  - 脚本与清单：[run_stage2_pipeline.py](stage2_assembly/run_stage2_pipeline.py) · [stage2_manifest.json](stage2_assembly/stage2_manifest.json)
  - 整殿 3D 产物（RTK ENU/SfM 统一坐标系，共 **160 个 3D 实例**，整体到真实 SfM 点云中位距离 **`0.206 m`**）：本地 [stage2_hall_complete.ply](stage2_assembly/stage2_hall_complete.ply)（30.4 万点法向/RGB）· 服务器完整网格 `stage2_hall_complete.obj`（25.9 MB）
  - 柱体修正（核验平面图 `13.13.00.png`）：**23 根方柱**（后殿南 `QZ01~10` + 北 `QZ19~28` + 西 `QZ13/14@10°/15`）+ **27 根圆柱** + **50 个白色方形台墩**，[方柱/圆柱平面审计图](stage2_assembly/stage2_columns_plan_audit.png)
  - 屋顶与大样挂载：16 条 SfM 真实举折屋脊/垂脊/檐口线 + 94 个 3D 去重阶段 1 精模实例（含 8 处沿斜坡垂脊切向贴合的 `SJ-38` 垂兽），[四视角 SfM 叠合审计图](stage2_assembly/stage2_sfm_alignment_audit.png)
- **【阶段 3 v4 无偏全殿验证 + 接触图留一验证（LOO）— 已完成待验收】**：修复 v3 彩绘斗拱/内凹门窗误杀 + 去除幸存者偏差全量统计 + 接触图 LOO 留出实测：
  - 脚本与无偏报告：[run_stage3_v4_verified.py](stage3_refinement/run_stage3_v4_verified.py) · [stage3_v4_unbiased_report.json](stage3_refinement/stage3_v4_unbiased_report.json)
  - 最终分级置信度 3DGS 先验点云（`18 MB`）：本地 [stage3_hall_refined.ply](stage3_refinement/stage3_hall_refined.ply) · 服务器完整网格 `/root/autodl-tmp/nandasi_cad3d/stage3_refinement/stage3_hall_refined.obj`
  - **覆盖率跃升（146 个可精修构件）**：直接照片实测高置信通过 **`85/146 = 58.2%`**（`HIGH` 54 + `HIGH_ALREADY_ALIGNED` 31；斗拱实测通过率由 v3 的 3% 升至 `64.6%`，含传播达 `95.4%`）；叠加接触图传播 `24` 个，总计 **`109/146 = 74.7%`**；剩余真遮挡/屋脊孤立件 `37/146 = 25.3%`（降级 `w=0.45` 软先验）。
  - **无偏全可见指标（全部 105 个有清晰照构件，零幸存者偏差）**：中位误差 **`3.69 px → 2.87 px`**（~1.3 cm）、`≤5 px` 达标 **`72.4%`**、`≤8 px` 达标 **`87.6%`**、`P90 = 12.67 px`；82 个 `HIGH` 子集中位 **`2.32 px`**、`P90 = 4.61 px`。
  - **接触图 LOO 留出验证（27 个连通 HIGH 节点）**：蒙住自身照片精修、纯靠接触邻居传播，留出实测中位误差 **`3.28 px → 2.74 px`**（追回 Oracle `2.32 px` 误差改善的 **`56.3%`**），不退化率 **`88.9%`**（24/27）。
  - **已知短板（已透明汇报）**：屋顶孤立脊饰 SAM 仅 `3/11` 通过（灰脊兽背靠灰瓦导致 SAM 易吞并背景瓦面），其余 8 个已由门禁安全退回 Stage 2 SfM 屋脊先验（`w=0.45`）。
- **【阶段 3 v9 立面完整版 — 照片边界线稿 ↔ 三维消隐线稿（133 件，屋顶暂不动）】**：[run_stage3_v9_lineart_facade.py](stage3_refinement/run_stage3_v9_lineart_facade.py) · [stage3_v9_lineart_report.json](stage3_refinement/stage3_v9_lineart_report.json)
  - **已核对实现**：65 组斗栱先固定绕竖轴转 180° 修正朝向。斗栱、门窗和披水用 SAM ViT-B 掩膜边界与少量结构梯度构成照片线稿，在 COLMAP 共视筛选后的照片中匹配三维 Z-buffer 消隐线稿，以方向相关性、VGG-16 Conv3_3、SfM 距离共同评分。搜索实际为三向平移和有限等比缩放，旋转参数不参与迭代。柱体另走可见竖边、红度和 SfM 距离分支，柱高可先根据附近斗栱底面或红色 SfM 点更新。20 件同排斗栱传播是间接估计，和直接实测通过分列。
  - **定量实测（133 个主体立面件，零幸存者偏差）**：直接 RGB 实测通过 `81/133 (60.9%)`，含同排斗拱齐平传播 **`101/133 (75.9%)`**；全部 61 个可见细节件留出 **SAM 线稿相关性中位数从 `+0.076 → +0.285`（提升近 4 倍）**；全量 107 个可见件 3D SfM 中位距离 **`0.160m → 0.121m`**。
  - **已逐张肉眼自检的 5 张无遮挡验收分表 + 最新 Mesh（旧版已全部清理）**：
    - 最新立面 3D Mesh（25 MB，133 件，屋顶未含）：[stage3_facade_refined.obj](stage3_refinement/stage3_facade_refined.obj)
    - SAM 线稿原理对比图：[proto_lineart_match_check.png](stage3_refinement/proto_lineart_match_check.png)
    - [01 方柱 23/23 全中](stage3_refinement/all_components_audit/01_columns_square.png) · [02 圆柱 23 可见(跳过4遮挡)](stage3_refinement/all_components_audit/02_columns_round.png) · [03 门窗栏板披水 18/18](stage3_refinement/all_components_audit/03_doors_windows_canopy.png) · [04 斗拱上 17 可见](stage3_refinement/all_components_audit/04_dougong_part1.png) · [05 斗拱下 26 可见(前殿南12/12全上提对齐)](stage3_refinement/all_components_audit/05_dougong_part2.png)
  - **自检诚实列出的最后 4 处极少量尾巴**：`col_front_south_05`（底部被石碑遮挡偏左 ~40 cm）、`SJ-31_south_10`（略偏高到瓦沿）、`SJ-35_north_28`（暗角略偏右上）、`SJ-39_north_05`（逆光图已安全保原位未滑移）。待用户验收立面后再决定是否修这 4 个尾巴或开始攻克屋顶。
  - **本地状态复核（2026-12-06，Codex）**：v9 OBJ 实有 133 个分组，报告为 66 件接受更新、15 件原位已对齐、20 件同排传播、20 件待复核和 12 件遮挡。阶段 1 的 [SJ-39 披水模板](stage1_components/models/SJ-39/SJ-39.obj) 晚于当前阶段 2 和 v9 产物更新，未见下游重跑产物。12 月 4 日流程图仍对应此前 v5.2/v6.1 双引擎版本。（注：v9 产物已由下方 v10 替换。）

## v10 基线与柱位对照（2026-12-06，Codex）

- 现行立面 [v10 脚本](stage3_refinement/run_stage3_v10_facade_unified.py)、[OBJ](stage3_refinement/stage3_facade_refined.obj) 和 [原报告](stage3_refinement/stage3_v10_facade_report.json) 已核对。v10 融合重建的 SJ-39、像素遮挡掩膜和斗栱分排共面约束。原报告柱体三维距离聚合有 `NaN`，本轮未用它作验收。
- 固定 v10 柱高与截面，用本地 ENU SfM 的七个高度切片做无色柱位候选，再用另外的灰度视角检查双侧边线。50 柱生成候选，13 柱预选中 10 柱的 19 条原片横截线可手标两侧边界。纯 SfM 几何的原图像素中位误差 `38.05→28.47`，3 处改善、3 处退步、4 处判平，西侧 QZ17 明显错位。灰度验收后 10 处全在标注容差内，中位数 `38.05→38.05 px`。按用户要求未并入。阶段 2 / v10 原脚本、OBJ 和 v10 报告的 SHA-256 与试验前一致。远程服务器未通过本机的无交互认证，本轮是本地柱位对照，未重跑整殿。[试验报告](stage3_refinement/experiments/column_geometry_ab/comparison_report.json) · [原片对照](stage3_refinement/experiments/column_geometry_ab/geometry_only_overlay.png)
- [剖面读图原型](stage2_assembly/extract_section_constraints.py) 已在后殿和抱厦剖面提取 8 个轴号及 6 处支承边线。后殿三段轴距与图注最大偏差 3.3 cm，抱厦⑩–⑪约差 13 cm。需核准水平比例及平面图上的剖切线，再做构件绑定和传播对照。[剖面结果](stage2_assembly/section_constraints/section_constraints.json)

## 阶段 3 v10 实测与 `SJ-35_north_28` 根因诊断（2026-12-06，Gemini）

- **重建 `SJ-39` 披水模型**（[build_all_17_components.py](stage1_components/build_all_17_components.py#L570-L610) → [SJ-39.obj](stage1_components/models/SJ-39/SJ-39.obj)，`8,720` 面，`[1.45, 0.95, 1.325] m`）：收紧挂落横枋至垂柱内侧、抬高缩短曲木撑、补齐垂柱顶接檐缝隙与雀替/瓦当，已同步服务器。
- **阶段 3 v10 统一立面精修（133 件，RTX 4090 耗时 `199.0 s`，旧版 v1–v9 已清理）**：
  - 产物：[run_stage3_v10_facade_unified.py](stage3_refinement/run_stage3_v10_facade_unified.py) · [stage3_facade_refined.obj](stage3_refinement/stage3_facade_refined.obj) · [stage3_v10_facade_report.json](stage3_refinement/stage3_v10_facade_report.json) · [v10_hardcase_zoom_audit.png](stage3_refinement/v10_hardcase_zoom_audit.png) · [all_components_audit/](stage3_refinement/all_components_audit/)（`01~05` 五张 track 共视分表，已逐张自检）。
  - 实测：`HIGH=81, ROW_CONSENSUS=13, ROW_CONSENSUS_OCCLUDED=22, NEEDS_REVIEW=13, TRUE_OCCLUDED=4`；50 柱独立 `k=15` 红色 SfM XY 距离中位 **`12.0 → 2.9 cm`**（P90 `91.9 → 11.1 cm`，`≤20 cm = 47/50`，41 柱 1-to-1 匹配；原报告 `red_sfm_med_m` 因圆柱仅顶底端盖有顶点而输出 `NaN`，待 v10.1 改为沿柱轴插值修复）；5/5 排斗栱齐平通过（`std_Z = 0.69~1.69 cm`）；`SJ-39` 外拉对齐（`north_05` `+42.7 cm`, `sfm=6.0 cm`；`south_03` `+26.7 cm`, `sfm=5.6 cm`）；可见细节留出 SAM 线稿相关性中位 **`0.112 → 0.237`**。
- **`SJ-35_north_28`（前殿东北角科）双视角对齐验证与方法缺陷**（[sj35_north28_diag.png](stage3_refinement/sj35_north28_diag.png)）：
  - **已对准**：将坐斗底心锚定到角柱 `col_front_north_06` 顶心 `[-4.855, 5.449]`（原偏离 **`83.5 cm`**）、`z_bot ≈ 4.84~4.90 m`、绕 Z 旋转 **`yaw_delta = -90°`** 后，在 `0688_V.JPG`（`az=161°`）与 `0312_V.JPG`（`az=37°`，夹角 `124°`）双视角下三向出挑臂（北、东北 45°、东）方向与柱顶落位均吻合（微调可见 `z` 仍可上探数厘米）。
  - **暴露的 4 项通用缺陷（待用户确认后并入 v10.1）**：
    1. `get_facade_axes()` 写死轴对齐 `X/Y=const`，忽略建筑 `1.45°` 偏航（14.4 m 墙两端产生 `±20 cm` 进深漂移），应由下方 SfM 柱列直线拟合 `(p0, t_dir, n_dir)`；
    2. 缺少柱-斗栱结构拓扑锚定（角科 `SJ-32/35`、柱头科 `SJ-30/33` 锚定柱顶心，平身科 `SJ-31/34` 约束在相邻柱顶连线上）；
    3. 角科缺少 `{0°, ±90°, 180°}` 外向 45° 角平分线朝向判别，且 Stage 1 的 `SJ-35` 网格（[build_all_17_components.py](stage1_components/build_all_17_components.py#L669-L693)）带单向通长 `yanlin_purlin` 且呈手性（缺对称第二正出耍头），建议同步改为对称角科；
    4. `HIGH` 门禁被单视角平行线假高分欺骗（`SJ-35_north_28` 的 `val_lineart: 0.051→0.362`，但 `sfm_med: 0.194→0.207 m` 反而恶化且偏离柱心 `83.5 cm`）。
  - **其余待并入小项**：`col_west_QZ14` 人工复核、`('east','baoxia')` 抱厦东排 `Z_row` 随拟合斜柱线复核、清理临时诊断图 `sj35_north28_diag.png`。

## 阶段 3 v10.1 运行自检与三项尺度/偏移审计（2026-12-07，Gemini）

- **对称角科模板重建**（[build_all_17_components.py](stage1_components/build_all_17_components.py#L648-L709)，已在服务器导出至 `models/{SJ-32,SJ-35}/`，待开机后同步回本地）：`SJ-35`（`488` 面，`0.786×0.786×0.365 m`，对称误差 `0.0 mm`）、`SJ-32`（`1,568` 面，`0.976×0.976×0.755 m`，中位对称误差 `0.0 mm`）。
- **Stage 3 v10.1 已跑完并逐张肉眼自检**（[run_stage3_v10_1_facade_unified.py](stage3_refinement/run_stage3_v10_1_facade_unified.py) · [stage3_v10_1_facade_report.json](stage3_refinement/stage3_v10_1_facade_report.json)，RTX 4090 `245.3 s`）：
  - **关键指标**：`HIGH=94, HIGH_SFM_MATCHED=4, ROW_CONSENSUS=17, ROW_CONSENSUS_OCCLUDED=12, NEEDS_REVIEW=5, TRUE_OCCLUDED=1`；50 柱 `any_nan=False`（XY k=15 中位 `2.9 cm`, P90 `11.1 cm`, `≤20 cm = 94.0%`, 3D 柱轴中位 `8.6 cm`）；可见细节 `n=71` 留出 SAM 线稿 `0.171 → 0.232`、SfM 中位 `12.0 → 11.2 cm`；全部 4 个前殿角科 `SJ-35` 均 `HIGH`（`sfm = 7~11 cm`，`SJ-35_north_28` 在 `0688/0312/0310` 三视角对准且 `0°` 象限得分 `0.458` 领先）；[05_dougong_part2.png](stage3_refinement/all_components_audit/05_dougong_part2.png) 27/27 全对准；抱厦南侧 4 件拉回 `0.94 m`（`SJ-32_south_28` `la=0.68, sfm=10 cm`）。
  - **自检暴露的 2 个待修项**：① `('north','baoxia')` 仅 2 票逆光投票致 `Z_row=3.527 m`（比相连的 `east 3.237 / south 3.208 m` 偏高 ~`30 cm`）并触发 `SJ-32_north_26` `anchor_dist=18.0 cm`；应加同层环檐联立共识。② `SJ-32_east_21/26` 与 `SJ-32_north_26/south_28` 为同角重复投影，前者锚在内缩端柱致偏内 ~`50 cm`（`sfm=25/20 cm`，已被三重门禁拦下为 `ROW_CONSENSUS`）。
  - **待同步/清理**：待服务器开机后同步 `stage3_facade_refined.obj`（v10.1）与 `SJ-32/35` 模型到本地，清理旧版 v10 报告/图与 `sj35_north28_diag.png`。
- **三项根因体检结论**：
  1. **缩放能力**：`v9/v10/v10.1` 细节件与柱径均锁死 `scale=1.0`（仅柱高自适应拉伸）；此前 `v6.1`（`s3v6_edge_alignment.py`）支持 `log_sr/log_sz/log_su/log_sv` 缩放，但未接入 `v10.1`。
  2. **立面→SfM 偏移**：全局尺度准确（前/后殿南北宽比 `1.0001 / 0.9978`，前殿东西比 `0.9981 / 1.0024`，偏航差 `0.15°`）；大偏移源于 4 个 Stage 2 写死错误：① `front_xs` 混用轴线与柱位（偏 `0.35~0.96 m`）及 `west_spec` 错位（偏 `1.06~1.39 m`，且 `QZ11–12` 实测 `6.14 m` 缺配/错位、`QZ14` 处无红柱）；② 抱厦南北侧斗栱误用前殿 `Y=±10.72`（悬空 `0.79~0.94 m`）；③ `X_BAOX_E=41.35` 未同步 `x_baox=40.89`（偏出 `0.46~0.63 m`）、`SJ-39` 写死 `Y_WALL±0.50`（缩进 `0.26~0.42 m`）；④ `tz=-0.78` 偏低 `0.10~0.24 m`。
  3. **构件尺寸合理性**：核对 2018 官方实测大样图（`cad_3view_demo/details/page-03,04,06,08,10,11,13,15,19.png`）与 `final_south.png`，主尺寸均忠实图纸毫米注记（`SJ-24` `6.01 m`、`SJ-28` `6.22 m` 为内廊通高门洞；`SJ-26` 外砖券 `3.48 m`、内木框 `2.56 m` 与 `v6.1` 实测 `2.42 m` 差 `6%`，叠图显大系 `0.72 m` 全墙厚砖筒斜视+缺前景柱遮挡所致）。
- **本地官图重建与无服务器缩放测试（2026-12-07，Gemini，`mixgs-viewer` 环境）**：
  - **官图精确重建（17/17 完成，`stage1_components/models/` 已更新）**：修复 `_cloud_shuatou_profile` 硬编码 `446 mm` 自交/进深膨胀 Bug（`SJ-34` `0.892 → 0.600 m`）、补齐平起脚弧券与顶高（`SJ-23: 2.93×0.72×2.86`, `SJ-24: 5.37×0.72×6.01`, `SJ-25: 2.22×0.72×3.91 m`）、收齐 `SJ-26/27` 木框净口 `2.12 m`、裁剪 `SJ-30/31/33/34` 檩枋出头至官图精准宽度（`0.815/0.875/0.670/0.670 m`）、对称非手性角科（`SJ-35: 0.67×0.67×0.365 m, p99=0.0 mm`；`SJ-32: 1.045×1.045×0.755 m` 改方坐斗 `215×215` + 24 边宝瓶, `med=0.0 mm, p99=6.88 mm`）、还原 `SJ-39` 官图精确尺寸 `1.545×1.160×1.515 m`。[3D 总览](stage1_components/stage1_17_models_3d_gallery.png) · [图纸叠图](stage1_components/stage1_17_cad_overlay_verify.png)
  - **单元测试**：`test_bounded_scale_and_cad.py` **`10/10` 通过**（`0.023 s`：14 件立面官图毫米验收、角科对称性、合成 `1.06×` 缩放恢复、噪声/异常值拒退回 `1.000`、圆/方柱 `±12%` 半径拟合与硬夹紧、抱厦北环檐共识 `3.527 → 3.237 m` 修复）。
  - **本地 `344,794` 点真实 ENU SfM 对照**（[local_scale_cad_test_report.json](stage3_refinement/experiments/local_scale_cad_test_report.json)，原 `v10` OBJ 未改）：① 同型缩放 `[0.90, 1.10]` 中 **8/11 型号自动保持 `1.000`**（印证官图 1:1 尺寸准确），旧 `SJ-24` 自动要求放大 `1.02×`（`-2.0 cm`），`SJ-21` `0.94×`（`-1.2 cm`），`SJ-30` 因邻近横梁干扰被拉到 `1.10×` 但 `m2s` 反增 `0.3 cm`；② 官图新模原地替换对比：`SJ-24` `-1.4 cm`、`SJ-25` `-0.6 cm`、`SJ-34`（23 件）`-0.8 cm`（`SJ-39` 因新旧纵心偏移 `11 cm` 需重跑进深锚定）；③ 柱径测试发现**纯 3D 稀疏 SfM 存在单侧可见偏置**（径向中位低估 `15~20%`；改用沿墙切向 `p95-p5` 后 `rear_south` 从 `0.232 m` 恢复到 **`0.272 m`** 贴合真值 `0.281 m`，但光滑圆柱仍欠采样切边）。**结论**：后续接入 GPU 精修时，缩放与柱径必须由 **2D 多视角轮廓/线稿 + 3D SfM 联合门禁**驱动，不可单靠纯 3D 稀疏 SfM。
  - **Stage 2 源头修复 + `v10.2` 接线 + 本地 14 张真实原片抽样匹配（2026-12-07，Gemini）**：
    - [run_stage2_pipeline.py](stage2_assembly/run_stage2_pipeline.py) 修复：① `west_spec` 改按 [fp_west_band.png](stage2_assembly/fp_west_band.png) 对称 8 柱（`-10.85, -7.98, -4.90, -1.75, 1.50, 4.77, 7.98, 10.92`，解救原被 `QZ13` 顶替而孤立的 `QZ14`）；② `front_xs` 改按南立面实测外廊 6 柱 `[19.70, 22.32, 24.95, 28.96, 31.52, 34.24]`；③ `_snap_wall_peak` 实测抱厦南北砖墙 `Y_cad = -9.80 / +9.95`（原挂 `±10.72`）、同步 `X_BAOX_E = 40.89`（原 `41.35`）、`SJ-39` 贴墙 `±0.58 m`、`SJ-32` 去重外墙角（`160 → 158`）；④ 门窗中面相对外墙面内缩 `0.32 m`（令 `720 mm` 厚砖券外表面齐平砖墙，不再探出走廊 `36 cm`）；⑤ 统一斗栱立面标高基准 `+0.14 m`（不抬高地墩）。
    - 本地对照输出（`stage2_assembly/experiments/stage2_fixed_local/`，未覆写基线）：整殿 SfM 中位 **`20.6 → 13.6 cm`**（`-34.0%`），柱中位 `20.8 → 14.8 cm`（最大 `73.4 → 28.9 cm`），斗栱 **`20.9 → 9.9 cm`**。[新版柱网图](stage2_assembly/experiments/stage2_fixed_local/stage2_columns_plan_audit.png)
    - [run_stage3_v10_2_facade_unified.py](stage3_refinement/run_stage3_v10_2_facade_unified.py) 已接入环檐共识、`SJ-32` 外墙角优先、联合 2D/3D 受限同型缩放 `[0.90, 1.10]` 及 2D 多视角垂直切线柱径 `±12%`（语法已过）。
    - 本地 14 张原片抽样匹配（[run_local_sample_matching_test.py](stage3_refinement/run_local_sample_matching_test.py) · [叠图](stage3_refinement/experiments/local_sample_matching_audit.png) · [报告](stage3_refinement/experiments/local_sample_matching_report.json)）：`col_west_QZ14` **`1.0 cm`**（`d: 34→32.0 cm`）、`col_west_QZ13` **`1.4 cm`**、`col_front_south_05` **`1.5 cm`**（`32.0 cm`）、`col_south_QZ08` **`0.6 cm`**（`28.0 cm`, 距 `v6.1` 真值 `28.1 cm` 仅 `1 mm`）；`SJ-23` **`10.0 cm`**、`SJ-24` **`14.4 cm`**、`SJ-25` **`7.4 cm`**、`SJ-26` **`4.4 cm`**、`SJ-34` **`6.8 cm`**、`SJ-35_north_28` **`9.0 / 10.0 cm`**（`0688 / 0312` 双视角全 3 臂对称）、`SJ-32_east_26` **`15.5 cm`**、`SJ-31_north_15` **`20.2 cm`**（环檐 `Z=3.23 m`）、`SJ-39_south_03` **`5.0 cm`**。
  - **本地 CPU 结构约束多视角联合 BA 原型（2026-12-07，Gemini）**：[proto_structure_ba_local.py](stage3_refinement/proto_structure_ba_local.py) · [proto_structure_ba_audit.png](stage3_refinement/experiments/proto_structure_ba_audit.png) · [proto_structure_ba_report.json](stage3_refinement/experiments/proto_structure_ba_report.json)
    - 固定 COLMAP 相机，在前殿南 28 个耦合构件（6 柱 + 18 斗栱 + 3 门窗 + 1 披水，`88` 连续自由度）上用稀疏雅可比 `trf + soft_l1` + 3 级粗到细 4-方向 DT（`σ=10→5→2 px`）联合求解；按图名分批单次读盘 `69` 张原片生成 `381` 张掩膜切片（`train=4/10/10, val=3/4/4`, 中位方位角 **`141.1°`**；檐下斗栱强制 `elev ≤ -1°` 彻底剔除 `0136_V.JPG` 等屋顶俯拍），总求解仅 **`11.5 s`**。
    - 留出实测（初值 → 独立 BA → 联合 BA）：柱 SfM `4.0→1.9/2.3 cm`、斗栱 SfM `7.1→6.8→6.6 cm`、门窗/披水 SfM `10.4→9.2→9.4 cm`、门窗留出 DT `4.69→4.34→4.03 px`、柱留出 DT `2.71→1.91/2.41 px`、斗栱 `stdZ` `5.33→5.26→0.61 cm`、柱顶最大错位 `30.6→33.7→0.2 cm`；联合尺度 `col_s_r=0.988`, `SJ-33:0.998, SJ-34:0.937, SJ-35:0.938, SJ-23:0.983, SJ-24:1.010, SJ-39:0.992`。
    - 双向耦合盲柱消融：`col_front_south_03` 偏置 `+35 cm`（总误差 `39.5 cm`）并删除全部自身 SfM 与柱照片，仅靠上方 `SJ-33_south_12` 反向拉拽恢复至 **`7.4 cm`（追回 `81.3%`）**。注：CPU 双边滤波 DT 在彩画斗栱处仍有微弱纹理牵引（`dg DT 2.68→2.83 px`, `Z_row=4.628 m` vs GPU SAM `4.693 m`），正式整殿 BA 在 GPU 上将底图换为预提 SAM 语义边界图即可消除。
  - **待服务器恢复后执行**：上传新版 `stage1_components/models/`、`run_stage2_pipeline.py`、`bounded_scale_refiner.py`、`run_stage3_v10_2_facade_unified.py`，重跑 Stage 2 + Stage 3 `v10.2` 并同步回本地，清理旧产物。
