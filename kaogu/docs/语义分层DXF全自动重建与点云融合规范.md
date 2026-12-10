# 基于语义分层 `.dxf` 的全自动古建三维重建与点云融合规范

> 本文参照已跑通的 [精修点云全流程详解.md](精修点云全流程详解.md)，给出**“输入改为语义分层 `.dxf`（大样图 + 平面图 + 立面图）”**后的**100% 可泛化、全自动流程规范**。
> 只要按本文规则准备任意一座古建筑的分层 `.dxf` 与实拍 COLMAP 场景，即可**绕过所有手工抄图与硬编码坐标**，全自动走完 **Stage 1 造件 → Stage 2 装配 → Stage 3 照片线稿精修与裁剪 → Stage 4 点云融合 → Stage 5 自动验收**。

---

## 一、全流程总览：从“人工/大模型读图”升级为“全自动流水线”

```mermaid
flowchart TD
    IN["标准输入包：details/*.dxf + plan.dxf + elev_*.dxf + 实拍照片 + COLMAP sparse_enu"]
    S1["Stage 1 全自动造件：ezdxf 读大样三视图图层 → 正交拉伸求交/圆柱识别 → 生成标准 .obj + .json"]
    S2["Stage 2 全自动装配：ezdxf 读 plan.dxf (柱/墙/檐线) + elev_*.dxf (标高/落位) → 自动挂靠进深 + Umeyama 自动解 CAD→ENU"]
    S3["Stage 3 直接复用现有精修：SIMPLE_RADIAL 投影 + ControlNet Lineart BA + 裸柱外表面拟合 + 锁图纸进深 + 中点裁梁去重"]
    S4["Stage 4 直接复用现有点云融合：C++ 7 cm 挖旧噪点 + 面积加权采样 + Embree 射线消隐 + 多视角三重过滤着色"]
    S5["Stage 5 直接复用现有验收：导出展示 PLY + 训练 COLMAP 套件 + 双向 track / SHA-256 校验 + 三图目检"]
    IN --> S1 --> S2 --> S3 --> S4 --> S5
```

**核心变化一句话**：
- **Stage 1（大样造件）和 Stage 2（平面/立面装配与配准）**从“读扫描 PNG + 人工/大模型写参数”彻底升级为**纯确定性 `ezdxf` 自动解析**；
- **Stage 3、Stage 4、Stage 5（占整条链路 80% 工作量）**与当前南大寺已跑通代码**接口 100% 兼容，直接原样复用**。

---

## 二、标准输入目录与 `.dxf` 语义分层绘图铁律

将一座新建筑的所有图纸放进同一个目录 `dxf_pack/`，统一采用 **AutoCAD R2000+ ASCII `.dxf`**，单位严格为 **1:1 真实毫米（`$INSUNITS = 4`）**，所有文字与尺寸标注统一放进 `DIM_TEXT` 图层（程序自动忽略）。

```text
dxf_pack/
├── building_meta.json          # 极简配置（仅 2–4 对同名角点 + 建筑名称 + 采样预算）
├── plan.dxf                    # 建筑首层/柱网平面图（1:1 mm）
├── elev_east.dxf               # 东立面图（1:1 mm）
├── elev_south.dxf              # 南立面图（1:1 mm）
├── elev_north.dxf              # 北立面图（1:1 mm）
├── elev_west.dxf               # 西立面图（1:1 mm）
└── details/                    # 标准构件三视图大样（每类零件 1 个文件）
    ├── SJ-30.dxf
    ├── SJ-31.dxf
    ├── SJ-32.dxf
    └── ...
```

---

### 2.1 构件大样图规范：`details/<CID>.dxf`（对应 Stage 1）

每个零件（斗栱、门、窗、栏杆、披水等）画在一个 `.dxf` 文件里，包含严格**“长对正、高平齐”**的正视 `(X, Z)`、侧视 `(Y, Z)`、俯视 `(X, Y)` 三视图。

| 图层名（Layer） | 允许的 DXF 实体 | 含义与程序自动解析规则 |
| :--- | :--- | :--- |
| `ORIGIN` | 3 个十字 `LINE` 或 `POINT` | 标定三个视图里的本地原点 `(0, 0, 0)`（斗栱统一锚在**坐斗底心**，门窗锚在外表面底心）。 |
| `VIEW_BOX` | 3 个闭合矩形 `LWPOLYLINE`（附文字或固定排布：左上侧视、右上正视、右下俯视） | 划定三视图各自区域边界，程序无需人工标定像素框。 |
| `BODY_<part>` | 闭合 `LWPOLYLINE` / `CIRCLE` | 构件本体零件（如 `BODY_zuodou`, `BODY_ang_beak`, `BODY_cloud_shuatou`, `BODY_gong`, `BODY_shibadou`）。程序按图层名在两个正交视图求交/拉伸成 3D，导出为 `.obj` 中的 `g <part>`。 |
| `CTX_<part>` | 闭合 `LWPOLYLINE` / `CIRCLE` | 上下文梁柱（如 `CTX_yanlin`, `CTX_pingbanfang`, `CTX_efang`, `CTX_column_stub`）。`CIRCLE` 直接识别为精确圆柱并按另一视图长度拉伸。 |
| `CUT_PLANE` | 直线 `LINE` | 标出图纸上横梁/柱头两端的人工折断口；程序自动写入 `<CID>.json` 的 `cut_planes_m`，供 Stage 3 对齐时自动忽略假边。 |
| `*_MIRROR_45` / `*_MIRROR_X` | 同上（图层后缀） | 对称角科（如 `SJ-32 / SJ-35`）只需画一侧，程序自动执行严格数学镜像并翻转三角形绕序，保证 `0.000 mm` 对称误差。 |
| `DIM_TEXT` | `TEXT` / `MTEXT` / `DIMENSION` | 给人看的所有标注与说明，解析器一键跳过。 |

---

### 2.2 平面图规范：`plan.dxf`（对应 Stage 2 柱网、墙面与进深基准）

> 参考已生成的实测示例：[nandasi_50_columns_plan.dxf](examples/dxf_columns_demo/nandasi_50_columns_plan.dxf) 与 [预览图](examples/dxf_columns_demo/nandasi_50_columns_dxf_preview.png)。

| 图层名（Layer） | 允许的 DXF 实体 | 程序自动解析出的三维数据 |
| :--- | :--- | :--- |
| `AXIS_GRID` | 直线 `LINE` + 轴号 `TEXT`（如 `①–⑫`、`A–H`） | 建立平面与立面之间的共享轴线坐标索引，自动对齐四面立面图的水平原点。 |
| `COL_ROUND` | `CIRCLE` | 自动提取每根圆柱的精确圆心 `(cx, cy)` 与半径 `R`（直接传给 `make_cyl_mesh`）。 |
| `COL_SQUARE` | 闭合 4 顶点 `LWPOLYLINE` | 自动算出中心 `(cx, cy)`、边长 `W` 与旋转角 `yaw`（含如 `QZ14` 的 `10°` 偏转，直接传给 `make_box_mesh`）。 |
| `PLINTH` | 闭合 `LWPOLYLINE` | 自动匹配最近柱心，得到每根柱的石柱础台墩尺寸。 |
| `WALL_OUTER` | 折线 `LWPOLYLINE` / `LINE`（标注朝外法向或外闭合轮廓） | 定义各立面砖墙的**精确外表面进深平面**，供门窗/栏杆/披水全自动外表面齐平挂靠。 |
| `EAVE_LINE` | 直线 `LINE`（按排命名或自动聚类：东/南/北/西檐线） | 定义各排斗栱的**图纸精确进深平面**与相邻转角交点，直接替代手工标定进深与 6 角闭合线。 |
| `CONTROL_PTS` | 3–4 个 `POINT`（带编号 `P1..P4`） | 建筑外廓角点，与 `building_meta.json` 中对应的 SfM 角点配对，全自动计算 `CAD → ENU` 刚体变换。 |

---

### 2.3 四面立面图规范：`elev_{east,south,north,west}.dxf`（对应 Stage 2 标高与沿墙落位）

彻底替代旧版的“立面 PNG 模板匹配 + 手工标定 `ELEV_HD_CAL`”：

| 图层名（Layer） | 允许的 DXF 实体 | 程序自动解析出的三维数据 |
| :--- | :--- | :--- |
| `AXIS_REF` | 竖直 `LINE`（附轴号，与 `plan.dxf` 一致） | 自动把立面图的水平坐标对齐到平面图 `X` 或 `Y` 轴，**无需任何像素比例尺标定**（单位本身就是 1:1 mm）。 |
| `DATUM_Z0` | 1 条水平 `LINE` | 标定建筑 `±0.000` 基准地平线，立面图上任意点的真实高度即为 `Z = y - y_datum`。 |
| `COL_TOP_LINE` | 分区水平 `LINE` 或每柱顶短线 | 自动给平面图里解析出的每根柱分配精确柱高 `z1`（不再手写 `4.45 / 4.65 / 3.99 m`）。 |
| `INST_<CID>` | 块插入点 `INSERT` / `POINT` 或闭合定位框 `LWPOLYLINE` | 直接读取每件斗栱/披水/栏杆的构件型号 `<CID>`、沿墙水平坐标 `h_cad` 与坐斗底/底边高度 `z_cad`（**零模板匹配误差、零漏检**）。 |
| `WALL_OPENING_<CID>` | 闭合矩形/圆形 `LWPOLYLINE` / `CIRCLE` | 直接读取每件门窗的型号、中心、宽高与底标高，自动吸附到 `plan.dxf` 同侧 `WALL_OUTER` 外表面。 |

---

## 三、全自动 5 阶段流水线（逐阶段对照现有代码）

### Stage 1：大样 `.dxf` → 标准 3D 构件库（100% 自动）
1. **解析**：用 `ezdxf` 读取 `details/<CID>.dxf`，按 `ORIGIN` 与 `VIEW_BOX` 将每个图层的 2D 实体转到以坐斗底为 `(0, 0, 0)` 的毫米坐标系，自动忽略 `DIM_TEXT`。
2. **自动转 3D 网格**：
   - `CIRCLE`（如 `CTX_yanlin`、`CTX_column_stub`）：直接读取圆心与半径，按另一正交视图的跨度拉伸为标准圆柱网格；
   - 闭合 `LWPOLYLINE`（如 `BODY_zuodou`、`BODY_ang_beak`、`BODY_cloud_shuatou`、`CTX_efang`）：同图层跨正/侧/俯三视图做**正交拉伸求交**（或直接沿厚度视图精确拉伸），生成闭合三角网格并按图层名写入 `g <part>`；
   - 带 `_MIRROR_45` / `_MIRROR_X` 后缀的图层：自动执行严格数学镜像并翻转三角形绕序；
   - `CUT_PLANE` 图层直线：自动转换为 `<CID>.json` 中的 `cut_planes_m`。
3. **输出（与现有 Stage 1 接口 100% 一致）**：
   - `stage1_components/models/<CID>/{<CID>.obj, <CID>_body.obj, <CID>.ply, <CID>.json}` + `stage1_catalog.json`；
   - 自动调用现有 [verify_dougong_6_rebuilt.py](../stage1_components/verify_dougong_6_rebuilt.py) 做三视图正交叠图自检。

---

### Stage 2：平面 + 立面 `.dxf` → 整殿 ENU 初始装配（100% 自动）
1. **解析柱网、墙面与檐线**：
   - 读 `plan.dxf` 的 `COL_ROUND` / `COL_SQUARE` / `PLINTH` 自动生成全部立柱与台墩，结合 `elev_*.dxf` 的 `COL_TOP_LINE` 自动赋柱高；
   - 读 `WALL_OUTER` 与 `EAVE_LINE` 得到全部墙面外表面与各排檐线进深方程。
2. **自动挂靠全部立面构件（零硬编码规则）**：
   - 读四面 `elev_*.dxf` 的 `INST_<CID>` 与 `WALL_OPENING_<CID>`，借助 `AXIS_REF` 和 `DATUM_Z0` 直接换算得到精确的 `(沿墙位置, Z 标高)`；
   - **自动补全第三维进深**：斗栱自动吸附到同侧 `EAVE_LINE`（转角斗栱自动落在相邻两 `EAVE_LINE` 交点，自动去重）；门窗/栏杆/披水自动吸附到同侧 `WALL_OUTER` 外表面齐平；
   - 所有构件按所在立面法向自动赋标准朝向 `yaw`。
3. **自动求解全局 `CAD → ENU` 刚体变换**：
   - 读取 `plan.dxf` 的 `CONTROL_PTS`（`P1..P4`）与 `building_meta.json` 中对应的 SfM 角点坐标，用 **Umeyama / Kabsch 4-DoF 刚体配准（`tx, ty, tz, yaw`, `scale=1.0`）**自动解出 `CAD_TO_ENU`（告别手调常数！），一键将整殿 131 件变换到 COLMAP `sparse_enu` 坐标系。
4. **输出（与现有 Stage 2 接口 100% 一致）**：
   - `stage2_manifest.json` + 点云初始距离自检报告，直接喂给 Stage 3。

---

### Stage 3：多视角照片线稿精修 + 梁柱裁剪（直接复用现有管线）
从这一步开始，**完全复用南大寺已跑通的通用代码**，不需要为新建筑改写核心算法：
1. **相机畸变投影**：直接读取 COLMAP `cameras.bin`（`SIMPLE_RADIAL`），复用 [run_stage3_v10_2_facade_unified.py](../stage3_refinement/run_stage3_v10_2_facade_unified.py)；
2. **选图净化 + `ControlNet Lineart` 线稿提取 + 圆柱外表面拟合联合 BA**：复用 [run_stage3_ba_full_facade.py](../stage3_refinement/run_stage3_ba_full_facade.py)（`--use-lineart --use-context-dougong --fit-cylinder-surfaces --cylinder-surface-v3`）；
3. **图纸进深锁定 + 线稿精调上下/沿墙**：直接以 Stage 2 从 `plan.dxf` 读出的精确 `EAVE_LINE` / `WALL_OUTER` 作为进深强锁定，只用多视角 Lineart 消隐细线精调高度 `Z` 与沿墙切向（复用 [openings.py](../stage3_refinement/experiments/facade_131_lineart_review/openings.py) 与 [check_lineart.py](../stage3_refinement/experiments/v3_depth_tuned_east_17_19_lineart/check_lineart.py) 思路）；
4. **梁柱重合裁剪 + 全立面四列总检**：直接调用 [trim.py](../stage3_refinement/experiments/facade_131_lineart_review/trim.py)（按相邻斗栱中点平面自动裁梁 + 按柱顶平面自动去柱头重叠）和 [plates.py](../stage3_refinement/experiments/facade_131_lineart_review/plates.py) 生成全构件四列线稿总检网页，输出最终验收的 `stage3_ba_facade_with_ctx.obj`。

---

### Stage 4 & Stage 5：点云融合 + 自动化验收（100% 原样复用）
直接将 Stage 3 验收的 `stage3_ba_facade_with_ctx.obj` 与 COLMAP `sparse_enu` 喂给现有 [pointcloud_fusion_enu/fuse.py](../stage3_refinement/experiments/pointcloud_fusion_enu/fuse.py)：
1. **恒等对齐 + C++ 7 cm 替换带挖除旧噪点**（[mesh_distance.cpp](../stage3_refinement/experiments/pointcloud_fusion_enu/mesh_distance.cpp)）；
2. **网格法向修复 + 面积加权重心采样**（[surface.py](../stage3_refinement/experiments/pointcloud_fusion_enu/surface.py)）；
3. **Embree 射线消隐 + 分层精选 CAD 表面点**（[colorize.py](../stage3_refinement/experiments/pointcloud_fusion_enu/colorize.py)）；
4. **多视角原片真实 RGB 着色（树叶/高光/人车三重过滤 + 同构件近邻补色）**（[colorize.py](../stage3_refinement/experiments/pointcloud_fusion_enu/colorize.py)）；
5. **合并导出展示 PLY + 原径向/去畸变双套 COLMAP + `cad_point_mask.npy`**（[colmap_fusion.py](../stage3_refinement/experiments/pointcloud_fusion_enu/colmap_fusion.py)）；
6. **自动校验（双向 track / 0 悬空引用 / 0 NaN / SHA-256）+ 三组视觉验收图渲染**（[verify.py](../stage3_refinement/experiments/pointcloud_fusion_enu/verify.py) · [review.py](../stage3_refinement/experiments/pointcloud_fusion_enu/review.py)）。

---

## 四、新规范 vs 南大寺原跑通版：逐环节自动化对照

| 阶段 | 南大寺原跑通版（只有扫描 PNG 图纸） | 语义分层 `.dxf` 规范版 | 改造成本 |
| :--- | :--- | :--- | :--- |
| **Stage 1：大样图 → 3D 零件** | 多模态大模型读图 + 写 `UnifiedMesh` 代码 + 叠图闭环 | `ezdxf` 读 `details/*.dxf` 自动正交求交/圆柱拉伸 | 仅需写 1 个通用 `dxf_detail_to_obj.py`（~250 行） |
| **Stage 2：柱网/墙面/进深/立面落位** | 大模型+人工抄 50 根柱清单 + OpenCV 模板匹配 + 手标 `ELEV_HD_CAL` / `CAD_TO_ENU` | `ezdxf` 读 `plan.dxf` + `elev_*.dxf` + Umeyama 自动解刚体配准 | 仅需写 1 个通用 `dxf_assemble_stage2.py`（~300 行） |
| **Stage 3：照片线稿精修 + 梁柱裁剪** | 畸变投影 + Lineart BA + 裸柱外弧拟合 + 中点裁梁 + 四列总检 | **100% 原样复用** | **0 改动** |
| **Stage 4：点云融合与多视角着色** | C++ 7 cm 挖噪 + Embree 消隐 + 454 图三重过滤着色 + 双形态导出 | **100% 原样复用** | **0 改动** |
| **Stage 5：自动化体检与视觉验收** | 双向 track / 0 悬空引用 / SHA-256 + 三图渲染 | **100% 原样复用** | **0 改动** |

---

## 五、极简 `building_meta.json` 模板（换新建筑唯一需填写的配置）

```json
{
  "building_name": "new_ancient_hall",
  "dxf_units": "mm",
  "control_points_enu_m": {
    "P1": [-4.93,  5.43, 0.0],
    "P2": [-4.29, -16.32, 0.0],
    "P3": [-19.32,  4.97, 0.0],
    "P4": [-18.68, -16.71, 0.0]
  },
  "colmap_sparse_dir": "/path/to/sparse_enu",
  "photos_dir": "/path/to/images",
  "person_vehicle_mask_dir": "/path/to/masks",
  "fusion_point_targets": {
    "dougong": 280000,
    "columns": 115000,
    "openings": 76000
  },
  "replacement_band_m": 0.07
}
```
