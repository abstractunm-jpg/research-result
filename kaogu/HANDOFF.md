# 济南清真南大寺重建交接

Codex 和 Gemini 共用本目录。先读当前任务并核对进程和产物，结束时用结论、证据和接手点更新本页。旧记录与原链接见[完整历史归档](HANDOFF.history-2026-12-07.md)。

## 精修点云效用验证 · 原版 1600 配置待审阅（2026-12-10）

- 用户指定与 12 月 2 日原版 3DGS、12 月 5 日原版 MixGS 和 UrbanGS 分别对照。复用数据盘的原版 1,110 张 1600×1159 去畸变图和 PINHOLE 相机，`resolution: 1`。核对三个原版相机记录一致，旧版 1600 场景与增强 SfM 的 1,110 个位姿逐字节一致。A 组原 SfM 752,038 点，B 组精修融合 1,182,187 点。
- [三项配置审阅稿](docs/精修点云_原版1600三项对照配置.yaml)先列原版实跑配置，再列新 A/B 配置。原版人车掩码用于 COLMAP 特征提取，训练监督分别为普通 RGB（3DGS、MixGS）和带天空掩码的 RGB（UrbanGS）。用户复核人车掩码后，新 A 与 B 均上同一份掩码。3DGS 和 MixGS 只屏蔽人车，UrbanGS 屏蔽人车和天空，原版 0.05 的天空不透明度项用单独天空标签。已核对所用 1,110 张原图均有人车掩码文件，待按原版 1600 去畸变和裁切生成训练掩码并核验旧天空掩码。仍用 3DGS 30,000 步、MixGS 250,000 步且第 50,000 步开始联合优化、UrbanGS 全局 80,000 步加局部 20,000 步。MixGS 两组分别接本轮带同掩码的 A、B 组 3DGS 初始化。用户要审阅配置，尚未启动训练。
- 三套旧模型作历史参考，精修收益以新 A/B 的同掩码实验为准。全量划分评估训练视图。256 张主体清晰图均参与过精修取色。独立新视角另用未参与 SfM 建模、精修对齐、取色和训练的照片。重点对比匹配相机和同裁框的斗栱、柱头、门窗细节。
- 用户要求清理 12 月 8 日和 12 月 10 日两轮模型。已从本地交付目录及查看器目录按模型 SHA-256 核对后移走 17 个点云、权重及 checkpoint 文件，合计 4.66 GB，均在回收站。12 月 8 日的查看器 MixGS 目录原先已入回收站。两个日期的配置、清单和日志保留，三套原版基线核对存在。
- 第四项[纯 A3 150K 配置审阅稿](docs/精修点云_纯A3_150K对照配置.yaml)已列入总计划。原始、精修两组分别接本轮同组带人车掩码的 3DGS 30K PLY，共用 1,110 张 1600×1159 和相同人车掩码。复用 Saint Joseph 归档的 25K 联合优化、50–100K GS2 生长以及原学习率曲线。已解析两份 YAML，逐项核对归档优化参数及两个输入点云的点数与 SHA-256。代码基于 `/home/ctq/work/autodl-MixGS-B7` 纯 A3 提交 `1f76dde56ffd0a5c50023fb216c6e566fb459fb0`，归档未记录历史实跑提交。正式运行前待审阅、生成 1600 人车掩码、做好 RGB 与 GS2 残差的掩码接入、生成两组 3DGS 种子后锁定共用哈希范围。尚未启动训练。
- 五项审阅清单按 3DGS B、MixGS B、UrbanGS B、纯 A3 A、纯 A3 B 展开，前三种方法的同设置原始 A 对照仍在总计划。逐项比对确认 3DGS 的训练参数及 MixGS、UrbanGS 的优化与渲染参数沿用原版，纯 A3 的优化和 GS2 生长参数与归档一致。两份 YAML 可读取，A/B 点云路径和校验值一致。训练仍待配置审阅。
- 公平性复核已逐张读取 1,110 张训练 JPEG 的尺寸，均为 1600×1159，与三个南大寺原版的相机档案匹配；原始与精修场景的 1,110 帧外参逐字节匹配，1,110 张原始人车掩码均为 5280×3956。航次数 298／156／656 已复核。两份审阅稿已补实际加载与留出验收条件，训练参数未更动。重点待验证 1600 张量与掩码，UrbanGS 全局及局部阶段需拆开 RGB 和天空掩码，记录实际读取的点云哈希以防旧 PLY 被优先加载，纯 A3 需锁定双组共享哈希范围并核验显存。尚未启动训练。

---

## MixGS 250K 与 UrbanGS 重跑 · 本地模型已回收（2026-12-10）

- 新实例 `autodl-container-yap3s68ncb-62612753`，SSH 端口 `15364`。两套都用 1,182,187 点的增强 ENU SfM 和同一批 1,110 张 1320×989 训练图，含 454 张航拍和 656 张街景。两套配置均为 `eval=False`，全部图像进入训练集。按用户澄清，MixGS 250,000 步只用人车掩码，重新训练 MixGS，热启动复用上一轮由相同增强 SfM 和人车掩码训练的 30,000 步 3DGS。UrbanGS 用人车加天空掩码，按原航次区分航拍与街景，沿用全局 80,000 步加局部 20,000 步。
- 用户给的 `.济南清真南大寺_UrbanGS准备/` 及 `combined.tar.zst` 未找到可与增强 ENU 训练帧匹配的天空掩码。已用实例内原有的 SegFormer 检查点为全部 1,110 张去畸变图重新生成天空掩码，和原人车掩码取有效区交集供 UrbanGS。MixGS 继续直接读原人车掩码。
- 远端根目录 `/root/autodl-tmp/jn-nandasi-fair-dec10`。1,110 张合并掩码已核对生成，651 帧检测到天空。MixGS 07:50 完成 250,000 步，UrbanGS 09:10 完成全局 80,000 步和局部 20,000 步。远端校验通过，09:10 写入 `VERIFIED_SHUTDOWN_REQUESTED`。下午下载时控制台显示 975 机已在无卡模式运行。脚本副本在 [重跑实验](stage3_refinement/experiments/remote_training_fair_dec10/)。
- 按用户最新请求，从服务器 `results/` 下载到 [本地模型目录](</media/ctq/44D6FA6CD6FA5E1C/济南清真南大寺_3DGS与PGSR/2026-12-10_ENU_MixGS250K与UrbanGS>)。19 个文件均通过 SHA-256 校验，含最终点云、MixGS 解码器与检查点、UrbanGS 四个 MLP 权重、配置和训练日志。复读 PLY，MixGS 为 506,306 个点、UrbanGS 为 292,814 个点，三维坐标均有限。交付约 1.36 GB，已同步到本地模型盘。
- 用户询问 UrbanGS 清晰度是否来自输入分辨率。复核两套导出相机记录，1,110 个文件名与 2640×1978 原始训练输入尺寸逐一一致，配置均 `resolution: 2`，实际均为 1320×989。12 月 8 日上一轮交付的 3DGS、MixGS 和 UrbanGS 配置也均为 `resolution: 2`。当前实验的局部精修与天空掩码都存在差异，尚无同视角、同输出尺寸的受控对照来单独归因。
- 再往前的 12 月 5 日训练，两套归档各含 1,110 个 1600×1159 相机，两份训练配置均为 `resolution: 1`，实际训练尺寸都是 1600×1159。[旧 MixGS 配置](</media/ctq/44D6FA6CD6FA5E1C/济南清真南大寺_MixGS/output.yaml>) · [旧 UrbanGS 配置](</media/ctq/44D6FA6CD6FA5E1C/济南清真南大寺_UrbanGS/config.yaml>)。
- 12 月 2 日归档的原 SfM 3DGS 基线也按 1600×1159 训练 30,000 步，`resolution: 1`。12 月 8 日增强 SfM 3DGS 基线以 1320×989 训练 30,000 步，供 12 月 10 日 MixGS 热启动。[原 3DGS 交付说明](</media/ctq/44D6FA6CD6FA5E1C/济南清真南大寺_3DGS与PGSR/README.md>)。

---

## RTX 4090 三套人车掩码训练 · 本地模型已回收（12 月 8 日批次）

- 三套均用 1,182,187 个 ENU 初始点、1,110 张 1320×989 训练图及人车掩码。450 张有排除像素。UrbanGS 原加载器已核对航次 009（298 张）、010（156 张）为航拍，011（656 张）为街景。
- 3DGS 完成 30,000 步，PLY 有 2,337,179 个高斯。MixGS 完成 150,000 步，PLY 有 506,306 个高斯。UrbanGS 于 06:09 完成全局 80,000 步和局部 20,000 步，PLY 有 295,058 个高斯。UrbanGS 短测缺少局部阶段所需的 PSNR 样本，修复为全局末步总会记录每个相机的掩码 PSNR，短测已跑通，正式全局 80,000 步的采样时点沿用原配方。
- [本地模型目录](</media/ctq/44D6FA6CD6FA5E1C/济南清真南大寺_3DGS与PGSR/2026-12-08_ENU人车掩码_三套模型>)共 26 个交付文件、3.62 GB，均通过 [SHA-256 校验](</media/ctq/44D6FA6CD6FA5E1C/济南清真南大寺_3DGS与PGSR/2026-12-08_ENU人车掩码_三套模型/SHA256SUMS>)，三套 PLY 坐标有限，7 个配套检查点和权重文件齐全。[本地验证结果](</media/ctq/44D6FA6CD6FA5E1C/济南清真南大寺_3DGS与PGSR/2026-12-08_ENU人车掩码_三套模型/local_verification.json>) · [训练日志](</media/ctq/44D6FA6CD6FA5E1C/济南清真南大寺_3DGS与PGSR/2026-12-08_ENU人车掩码_三套模型/logs>) · [数据清单与脚本](stage3_refinement/experiments/remote_training_enu_masked/)。
- 下载校验并同步到盘后，从 [AutoDL 容器实例列表](https://www.autodl.com/console/instance/list) 关停北京 B 区 321 机 `c25d449539-5e9a0747`，06:12 确认网页显示「已关机」。本地交付服务正常结束，最终状态 `DOWNLOADED_VERIFIED_WEB_SHUTDOWN`。三模型任务已完成。

---

## 131 件立面与 COLMAP ENU 点云融合 · 已导出（2026-12-08）

- 以全立面含上下文 OBJ 和原 COLMAP ENU 相机为准，三维变换为恒等。原始 752,038 点，按最近三角面距离严格替换 7 cm 内的 40,851 点。保留 711,187 点，原 ID、坐标、RGB 和 track 逐字节一致。新增斗栱 280,000 点、柱 115,000 点、门窗栏杆披水 76,000 点，合计 1,182,187 点。
- 454 张原片用于多视角颜色转移，468,060 个 CAD 点从原片直接取色（99.38%），其余 2,940 点用同构件最近有效颜色补齐。遮挡角科 `SJ-32_east_21` 留有 1,548 个未确认视角的朝外点。总量按约定上限控制，三类 CAD 点的最近邻间距中位数为 9.86／19.27／34.40 mm。0171 灯笼边缘仍见少量反投影叠点，现场遮挡使用原稀疏观测估计。
- [454 张取色原片完整文件名](stage3_refinement/experiments/pointcloud_fusion_enu/主体增强视角_454张.txt)已按融合报告原顺序导出，每行一个完整 JPG 文件名。无重复，原片及去畸变训练图均逐一核对存在。航次 009／010／011 分别为 118／67／269 张。
- [增强主体大面积可见的 256 张原片](stage3_refinement/experiments/pointcloud_fusion_enu/增强主体大面积可见视角_256张.txt)从 454 张中筛得。用 131 件本体、原径向相机及网格和稀疏前景遮挡估计增强构件投影覆盖，初筛保留 290 张。再查看原片缩略图，裁掉仅露屋顶或檐边、偏到画面边缘或遮挡过重的视角，补回两张主体完整的低覆盖航拍。航次 009／010／011 为 10／43／203 张。完整文件名无重复，原片及去畸变图逐一核对存在，顺序沿用 454 张底表。
- [未拍到增强主体的 24 张原片](stage3_refinement/experiments/pointcloud_fusion_enu/未拍到增强主体_24张.txt)按原径向相机视锥与扩大的主体包围盒筛选，再逐张查看缩略图。航次 009／010／011 分别取 6／4／14 张，均核对原片与去畸变图存在，未与取色或立面可见核验视角重合。
- 原径向包 `colmap_fused_enu` 保留 SIMPLE_RADIAL 和原相机位姿，清理 203,634 条被替换点的 2D 观测。去畸变训练副本 `mixgs_pinhole_enu` 提供 1,110 张 2640×1978 图像及 SIMPLE_PINHOLE 相机，沿用 ENU 位置和全部点 ID。两套双向 track、PLY、CAD 掩码均读回一致，悬空引用与非有限值均为 0。MixGS 已实读图像并在 RTX 4060 上成功初始化 1,182,187 个高斯。19 项旧单测通过，2,929 个受保护路径的 SHA-256 一致。
- [展示 PLY](stage3_refinement/experiments/pointcloud_fusion_enu/facade_fused_colored.ply) · [原径向 COLMAP 套件](stage3_refinement/experiments/pointcloud_fusion_enu/colmap_fused_enu/) · [MixGS／3DGS 训练根目录](stage3_refinement/experiments/pointcloud_fusion_enu/mixgs_pinhole_enu/) · [四视角](stage3_refinement/experiments/pointcloud_fusion_enu/fusion_overview_renders.png) · [接缝对照](stage3_refinement/experiments/pointcloud_fusion_enu/fusion_closeup_seams.png) · [原片反投影](stage3_refinement/experiments/pointcloud_fusion_enu/fusion_reproj_check.png) · [报告](stage3_refinement/experiments/pointcloud_fusion_enu/pointcloud_fusion_report.json) · [输入 SHA-256](stage3_refinement/experiments/pointcloud_fusion_enu/source_integrity.sha256)。待 Gemini 与用户看图验收。

---

## 131 件立面线稿总检与 18 件门窗类精修 · 已导出（2026-12-08）

- 用户指出旧图密集。新版每件独立四列、每栏长边 360 px，底稿和新版使用同一裁框。模型线用消隐后的外轮廓和少量结构边，圆窗只画外环，最后一列给原片上的轮廓。18 件门窗、栏杆和披水各放两个视角。北抱厦角科 `SJ-32_east_21` 因遮挡使用同尺度端视。
- 门窗进深按平面、4-4 剖面的 720 mm 墙厚与现场砖墙点云标定，栏杆按抱厦⑫轴的相邻实柱和栏板点云，两个披水以背面接墙。再解沿墙与标高。35 张复核图在 208 px 长边的线稿边距中位数 3.09→2.91 px，复核图也用于限制精修幅度。北圆窗 `SJ-26_north_07` 与南披水 `SJ-39_south_03` 的复核均值分别 7.55→7.70、2.72→3.36 px。南披水按墙面内收 30.68 cm，待用实拍检查接墙细节。
- 63 件斗栱本体、50 根柱与上一版双视角线稿复修 OBJ 逐顶点逐面一致。斗栱总检第二列取原版 V3 作历史对照，第三、四列取上一版验收位置。含上下文模型按 62 个相邻中点裁梁，六角用相交排的互补裁剪面，裁去 17 个上下文柱头与实柱重合区。相邻梁段轴向重合为 0（数值误差低于 0.001 mm）。两份 OBJ 各 131 组，131 个单件 PNG、3 张总览、网页链接、19 项单测和 726 个受保护文件路径 SHA-256 已核对。相机 SIMPLE_RADIAL，k1 为 −0.11473846，FFD 关闭，屋顶俯拍泄漏为 0。
- [131 件总检](stage3_refinement/experiments/facade_131_lineart_review/index.html) · [18 件门窗类总览](stage3_refinement/experiments/facade_131_lineart_review/overview_openings_18.png) · [50 根柱总览](stage3_refinement/experiments/facade_131_lineart_review/overview_columns_50.png) · [63 件斗栱总览](stage3_refinement/experiments/facade_131_lineart_review/overview_dougong_63_types.png) · [本体 OBJ](stage3_refinement/experiments/facade_131_lineart_review/stage3_ba_facade_refined.obj) · [含上下文 OBJ](stage3_refinement/experiments/facade_131_lineart_review/stage3_ba_facade_with_ctx.obj) · [报告](stage3_refinement/experiments/facade_131_lineart_review/facade_131_lineart_report.json) · [日志](stage3_refinement/experiments/facade_131_lineart_review/run.log)。

---

## 抱厦东 17／19 双视角线稿复修 · 已导出（2026-12-08）

- 以 `v3_depth_tuned_east_right` 的两份 OBJ 为底。以 0170／0171 同裁框 ControlNet Lineart 和 Z-buffer 消隐的 1 px 模型细线对照，锁定抱厦东进深，只解沿檐向北与抬高。下枋底边按彩画梁本体下沿，花牙子与树干排除在取线范围外。
- `SJ-31_east_17` 向北 9.34 cm、抬高 4.69 cm。两视角出头均右移 12.5 px、分别上移 1.4／0.5 px，梁身下边平均距离从 7.60／8.78 降到 0.81／0.43 px。`SJ-31_east_19` 向北 0.91 cm、抬高 0.71 cm。两视角出头右移 1.3／1.2 px、上移 0.5／0.6 px，梁身下边从 1.99／0.70 到 1.13／0.69 px。19 的斗栱内部细线仍有约 4.5–4.8 px 余差，待 Gemini 和用户看第四列复核，尤其是出头和昂嘴的轮廓。
- [四行四列线稿检验](stage3_refinement/experiments/v3_depth_tuned_east_17_19_lineart/east_17_19_lineart_check.png) · [报告](stage3_refinement/experiments/v3_depth_tuned_east_17_19_lineart/east_17_19_lineart_report.json) · [含上下文 OBJ](stage3_refinement/experiments/v3_depth_tuned_east_17_19_lineart/stage3_ba_facade_with_ctx.obj) · [本体 OBJ](stage3_refinement/experiments/v3_depth_tuned_east_17_19_lineart/stage3_ba_facade_refined.obj)。复读两份 OBJ 各 131 组，129 组逐顶点逐面一致，复修两件组内全部面索引一致，进深误差低于 0.006 mm。四图投影均向右上，19 项单测及 720 个受保护旧文件路径 SHA-256 通过。

---

## 抱厦东 17／19 再向右 · 已导出（2026-12-08）

- 以上一版四件抬高向右的 OBJ 为底，`SJ-31_east_17`／`SJ-31_east_19` 沿檐向北再移 1.92／2.01 cm，标高和进深沿用底稿。出头在两件主图 0171／0170 各右移 3.0 px，另一视角各右移 2.7／3.3 px。待用户看右栏确认幅度。
- [双视角三栏对照](stage3_refinement/experiments/v3_depth_tuned_east_right/east_17_19_right.png) · [含上下文 OBJ](stage3_refinement/experiments/v3_depth_tuned_east_right/stage3_ba_facade_with_ctx.obj) · [本体 OBJ](stage3_refinement/experiments/v3_depth_tuned_east_right/stage3_ba_facade_refined.obj) · [位移报告](stage3_refinement/experiments/v3_depth_tuned_east_right/east_right_report.json)。复读两份 OBJ 均为 131 组，其中 129 组与底稿逐顶点一致，全体顶点标高和面索引一致。5 张 PNG、19 项单测及 710 个旧文件路径的 SHA-256 已核对。

---

## 四件抬高向右 · 已导出（2026-12-08）

- 用户要求四件都抬高、向右。以上轮四件复修版为底，按主视图 0171／0170／0315／0320 的画面右上调整。未给定具体幅度，主图以出头投影右移 4 px、上移 6 px 为本次步长。进深沿用四件复修版。
- SJ-31_east_17／19 抬高 4.37／4.41 cm，向北沿檐 3.72／2.88 cm。SJ-33_north_08／09 抬高 8.09／8.87 cm，向西沿檐 7.61／9.83 cm。前殿北两柱头同步位移，保持 Φ230 mm，柱脚高程沿用上一版。八张原片投影复核均向右上。
- [四件前后总图](stage3_refinement/experiments/v3_depth_tuned_four_up_right/four_up_right.png) · [双视角](stage3_refinement/experiments/v3_depth_tuned_four_up_right/four_up_right_dualview.png) · [验收报告](stage3_refinement/experiments/v3_depth_tuned_four_up_right/up_right_report.json) · [含上下文 OBJ](stage3_refinement/experiments/v3_depth_tuned_four_up_right/stage3_ba_facade_with_ctx.obj) · [本体 OBJ](stage3_refinement/experiments/v3_depth_tuned_four_up_right/stage3_ba_facade_refined.obj)。两份各 131 组，125 组与底稿逐顶点一致，10 张 PNG、19 项单测、695 个受保护旧文件路径哈希通过。

---

## 四件截图复修 · 已导出（2026-12-08）

用户指出抱厦东 SJ-31_east_17／19、前殿北 SJ-33_north_08／09 的叠图仍偏。本轮用上一版逐件打磨 OBJ 复修。抱厦东两件以出头、昂嘴和下枋同时对图，保持该排锁定深度。前殿北两件在正反角度用红柱中心与斗栱出头一起定位，两根柱同步居中并按 Φ230 mm 检查。北侧两处局部回调后仍在原 V3 檐线内侧约 4.7／6.0 cm。

| 复修件 | 相对上一版进深 cm | 沿檐 cm | 高度 cm |
| --- | ---: | ---: | ---: |
| SJ-31_east_17 | 0.0 | −0.9 | −5.3 |
| SJ-31_east_19 | 0.0 | +13.0 | −1.8 |
| SJ-33_north_08 | +5.7 | −1.6 | −7.2 |
| SJ-33_north_09 | +4.4 | +0.5 | −8.0 |

- 北侧柱轴裁图平均差 13.37→2.36、10.67→3.97 px，两根柱顶居中及竖向接触偏差均小于 0.004 mm。未用来取点的原留出照片 DT 为 1.47→0.87、1.32→1.18 px。抱厦东指定图用于定位，原留出 0170 不再独立计分。未用来取点的 0169 补查中，east_17 为 2.32→2.00 px，east_19 在枝干遮挡下为 1.71→2.56 px，终审重点看较清楚的 0170／0171。
- [四件同裁框](stage3_refinement/experiments/v3_depth_tuned_four_review/four_piece_comparison.png) · [四件双视角](stage3_refinement/experiments/v3_depth_tuned_four_review/four_piece_dualview.png) · [验收报告](stage3_refinement/experiments/v3_depth_tuned_four_review/four_piece_alignment_report.json)。0170 的 east_17 三栏里，两版轮廓对同一树干范围使用相同遮挡。
- [本体 OBJ](stage3_refinement/experiments/v3_depth_tuned_four_review/stage3_ba_facade_refined.obj) · [含上下文 OBJ](stage3_refinement/experiments/v3_depth_tuned_four_review/stage3_ba_facade_with_ctx.obj)。两份各 131 组，125 组与上一版逐顶点逐面一致。原 1023＋416 裁框哈希一致，屋顶视角超限 0，19 项单测、10 张 PNG 和 674 个旧文件路径 SHA-256 已核对。

---

## V3 进深精修版 · 10 项逐件打磨已导出（2026-12-08）

- 以上轮为底。31 件普通斗栱逐件用实拍取点，抱厦东 16 件与前殿北 15 件均沿各排锁定进深移动。0177 的 SJ-31_east_16 按南角到柱头的实体顺序归回绿色斗栱。0326 的 SJ-34_north_16 归到西角与邻柱之间的第二个普通槽位。复读 OBJ 后两排最小相邻槽距为 48.6／66.6 cm，顺序稳定。SJ-31_east_22 的目标有枝叶遮挡，按同排顺序和 0171 的可见部分核对。
- 抱厦东南角 SJ-32_east_26、前殿东北角 SJ-35_north_28 及 col_front_north_06 复用已验收手工版，两份 OBJ 均逐顶点、逐面相等。前殿南两角各以三视角实测檩端沿檐校正，相连角柱按坐斗居中，顶环收至 Φ230 mm。四处角科是局部校正点，整排深度仍取上轮的 0／−36.68／−46.39／−1.00／−10.38 cm；本版保留局部实拍对齐形成的角部偏移。
- 下表是重点件相对上轮的变化。法向正值朝外，抱厦东沿檐正值朝北，前殿沿檐正值朝东。完整 63 件及相关柱位差见报告。

| 实例 | Δ进深 cm | Δ沿檐 cm | Δ高度 cm |
| --- | ---: | ---: | ---: |
| SJ-31_east_10 | 0 | +4.99 | 0 |
| SJ-31_east_11 | 0 | −6.02 | 0 |
| SJ-31_east_14 | 0 | −22.17 | 0 |
| SJ-31_east_15 | 0 | −4.01 | 0 |
| SJ-31_east_16 | 0 | −47.30 | 0 |
| SJ-31_east_17 | 0 | −41.53 | +2.00 |
| SJ-31_east_19 | 0 | −39.91 | +2.00 |
| SJ-32_east_26 | −5.83 | −23.91 | −10.32 |
| SJ-33_north_08 | 0 | −1.83 | 0 |
| SJ-33_north_09 | 0 | −6.34 | 0 |
| SJ-34_north_16 | 0 | +10.86 | 0 |
| SJ-35_north_28 | −0.62 | +3.04 | −1.15 |
| SJ-35_south_27 | +3.63 | −15.88 | −0.04 |
| SJ-35_south_29 | −0.32 | −15.50 | +0.14 |

- **复核**　同批 1023＋416 原裁框 SHA-256 一致，排除新手动取点的同件照片后，122 件同可见采样的留出 DT 中位 1.53→1.55 px，54 件斗栱 1.67→1.63 px。南角定点帧檩端差分别 23.26→1.05、20.87→1.40 px，西南角独立留出 1.26→2.37 px，需结合 0467 和另一角度验收。柱顶水平最大差 6.33→1.69 cm，两南角水平和竖直接触差均小于 0.02 mm。复读 OBJ 的屋顶视角超限为 0，19 项单测通过，597 个旧文件路径 SHA-256 一致。
- [10 项重点总览](stage3_refinement/experiments/v3_depth_tuned_polish/user10_polish_review.png) · [63 件三栏对照](stage3_refinement/experiments/v3_depth_tuned_polish/index.html) · [槽位和南角复核](stage3_refinement/experiments/v3_depth_tuned_polish/slot_corner_checks.png) · [验收报告](stage3_refinement/experiments/v3_depth_tuned_polish/v3_depth_tuned_polish_report.json) · [运行日志](stage3_refinement/experiments/v3_depth_tuned_polish/run.log)。
- [本体 OBJ](stage3_refinement/experiments/v3_depth_tuned_polish/stage3_ba_facade_refined.obj) · [含上下文 OBJ](stage3_refinement/experiments/v3_depth_tuned_polish/stage3_ba_facade_with_ctx.obj)。两份各 131 组，均有 89 组与上一版逐顶点、逐面一致。65 张 PNG 和 63 个单件网页图均已核对，待 Gemini 逐图验收。

---

## V3 分排进深精修 · 已导出，待 Gemini 终审（2026-12-08）

- 以 V3 为底稿，取消抱厦东和前殿南外推。各排法向在下表值锁定，柱头按原版 Φ230／Φ310 mm。抱厦南北沿檐和标高用原训练视图里的出头与回纹梁取点复核，前殿北普通斗栱用原训练 Lineart 精调。抱厦东普通斗栱和承重柱逐顶点与 V3 一致，两抱厦角科随相邻内缩的檐线闭合，标高沿用 V3。

| 檐排 | 相对 V3 法向 cm | 普通斗栱 Z cm | 沿檐绝对变化中位／最大 cm |
| --- | ---: | ---: | ---: |
| 抱厦东 | 0.00 | 0.00 | 0.00／0.00 |
| 抱厦南 | −36.68 | −10.68 | 8.31／12.61 |
| 抱厦北 | −46.39 | +6.34 | 22.95／23.97 |
| 前殿南 | −1.00 | −2.90 | 0.00／0.00 |
| 前殿北 | −10.38 | +0.50 | 0.50／4.50 |

- **前殿南定深**　初次以全图特征差合并打分选了 0 cm，用户指出错误。改用两处南角科各三视角重建同一檩端中心。西南角 SJ-35_south_27 的法向／沿檐／高度相对 V3 为 +2.63／−15.88／−2.94 cm，东南角 SJ-35_south_29 为 −1.32／−15.50／−2.76 cm。按禁止外推的要求，采用东南角支持的 −1 cm 整排内缩，Z 取两角均值后下调 2.9 cm。0467 的沿檐差仍可见，南排沿檐维持 V3 山墙交点。南柱同步更新，控制片不计独立留出分数。
- **留出 DT 与几何**　保持 1023＋416 原裁框 SHA-256，实际用原训练的 153 张构件裁片。定深和指定复核照片排除在训练和独立计分外，复读 OBJ 的屋顶俯视泄漏为 0。125 件同可见点中位 DT 为 1.47／1.67／1.53 px（V3／上一版／本轮），57 件斗栱为 1.57／1.70／1.59 px。SJ-31_south_13 为 0.93／0.89／0.52，SJ-31_north_11 为 1.69／3.89／3.72，SJ-35_south_27 为 1.60／2.24／2.54（0467 本身已用于定深）。柱顶接触中位／最大维持 1.01／6.33 cm，六角最大闭合差 0.007 mm，18 个柱头原径复测通过。
- [63 件三栏](stage3_refinement/experiments/v3_depth_tuned_final/index.html) · [前殿南扫深度](stage3_refinement/experiments/v3_depth_tuned_final/front_south_depth_sweep.png) · [前殿南最终叠图](stage3_refinement/experiments/v3_depth_tuned_final/front_south_controls.png) · [墙排取点](stage3_refinement/experiments/v3_depth_tuned_final/wall_detail_anchors.png) · [六类总览](stage3_refinement/experiments/v3_depth_tuned_final/six_type_overview.png) · [六件双视角](stage3_refinement/experiments/v3_depth_tuned_final/08_dualview_outer_contours.png)。
- [本体 OBJ](stage3_refinement/experiments/v3_depth_tuned_final/stage3_ba_facade_refined.obj) · [含上下文 OBJ](stage3_refinement/experiments/v3_depth_tuned_final/stage3_ba_facade_with_ctx.obj) · [验收报告](stage3_refinement/experiments/v3_depth_tuned_final/v3_depth_tuned_report.json) · [日志](stage3_refinement/experiments/v3_depth_tuned_final/run.log)。两份各 131 组，与 V3 逐顶点一致的组数均为 76。69 张 PNG、63 个单件链接、19 项单测和 505 个受保护路径的 SHA-256 已核对。终审重点复查 0467 的沿檐余差、北侧墙排和 0309 前殿北东角。

---

## 基于 V3 的图纸进深修正 · 已导出，待 Gemini 终审（2026-12-08）

- 以原版 V3 的 131 组为底稿做纯几何平移，照片只用于对照和留出评分。所有顶点 Z 逐值一致，57 件普通斗栱沿檐变化小于 0.004 mm。18 根配套圆柱随各自檐排法向同步平移，50 个其他组逐顶点、逐面与 V3 一致。
- 从抱厦 ⑪／⑫ 两排 B/D/E/G 八根柱反算原刚体配准剩余平移，CAD 坐标分量为 X +15.48 cm、Y −2.01 cm。仍沿用原偏航，按各排 V3 法向换算下表净值，正数朝外。

| 檐排 | 图纸坐斗／柱中心线 | 标注依据 | 净法向 cm |
| --- | ---: | --- | ---: |
| 抱厦东 | X +40.7250 m | ①–⑫ 轴距，抱厦 2-2 剖面 ⑪–⑫ 为 1360 mm | +4.28 |
| 抱厦南 | Y −9.3525 m | 3-3 檐檩间距 18.705 m，A–H 轴距 18.580 m，共外挑 125 mm，按两侧各 62.5 mm | −36.68 |
| 抱厦北 | Y +9.3525 m | 同一组 3-3 檐檩尺寸链 | −46.39 |
| 前殿南 | Y −10.86 m | 4-4 的 1970 mm 轴到台基尺寸定尺，平面量得柱心在 A 轴外约 1.57 m | +11.09 |
| 前殿北 | Y +10.85 m | 同一标注定尺，平面量得柱心在 H 轴外约 1.56 m | −10.38 |

- 六角闭合最大 0.006 mm。两处抱厦角科由东檐和返檐两条线共同确定，沿东立面分别随南、北返檐移动约 36.7、46.4 cm。前殿四角沿本排变化不超过 0.30 mm。原 16 对柱顶接触中位 1.01→1.01 cm、最大 6.33→6.36 cm，重点件 SJ-30_east_12 仍为 1.54 cm。6 个 Φ310 mm、12 个 Φ230 mm 柱头均复测通过。
- 原 1023＋416 裁框哈希一致，屋顶泄漏 0，无 BA 重跑。126 件在同一组可见样本上中位 DT 1.46→1.67 px，58 件可配对斗栱 1.58→1.69 px。重点件 SJ-31_north_15 为 4.45→1.13 px、SJ-31_north_18 为 4.21→1.35 px、SJ-32_east_26 为 3.27→2.02 px，SJ-31_east_16/20/22 均有不同程度上升。SJ-30_east_12 用原片及柱顶接触复核，留出缺少共同有效轮廓样本。
- [63 件逐件对照](stage3_refinement/experiments/v3_cad_depth_adjusted/index.html) · [用户重点件](stage3_refinement/experiments/v3_cad_depth_adjusted/key_cases.png) · [六类总览](stage3_refinement/experiments/v3_cad_depth_adjusted/six_type_overview.png) · [六件双视角](stage3_refinement/experiments/v3_cad_depth_adjusted/08_dualview_outer_contours.png) · [图纸尺寸依据](stage3_refinement/experiments/v3_cad_depth_adjusted/drawing_dimension_evidence.png) · [逐排计算与验收 JSON](stage3_refinement/experiments/v3_cad_depth_adjusted/cad_depth_adjustment_report.json)。62 件同裁框，遮挡件显示同尺度端视。
- [本体 OBJ](stage3_refinement/experiments/v3_cad_depth_adjusted/stage3_ba_facade_refined.obj) · [含上下文 OBJ](stage3_refinement/experiments/v3_cad_depth_adjusted/stage3_ba_facade_with_ctx.obj) · [日志](stage3_refinement/experiments/v3_cad_depth_adjusted/run.log)。67 张 PNG 与 63 个单件链接已校验，单测 19/19，431 个受保护路径的 SHA-256 一致。Gemini 复核重点是 0499 转角、抱厦东三件和前殿南北两排的深度取舍。

---

## 锁图纸进深 + 照片精修 · 63 件已交付，待 Gemini 终审（2026-12-08）

- 按用户确认的融合方案，从 63 个图纸坐斗底起步。用固定 CAD→ENU 配准硬锁五排进深及前殿 ⑤／⑨ 山墙轴线，Lineart 只拟合五排高度和逐件沿檐位置。六角固定在两轴交点，两处遮挡件维持图纸平面与整排高度。配套的 18 根圆柱同步落在坐斗轴下，6 个抱厦柱头 Φ310 mm、12 个前殿柱头 Φ230 mm。
- [63 件逐件对照](stage3_refinement/experiments/full_facade_ba_cad_depth_fusion/index.html) · [重点件](stage3_refinement/experiments/full_facade_ba_cad_depth_fusion/00_key_cases_3step.png) · [六类总览](stage3_refinement/experiments/full_facade_ba_cad_depth_fusion/six_type_overview.png) · [六件双视角](stage3_refinement/experiments/full_facade_ba_cad_depth_fusion/08_dualview_outer_contours.png) · [八例固定裁框](stage3_refinement/experiments/full_facade_ba_cad_depth_fusion/07_user8_regression_check.png)。62 件三联图共用原片裁框，遮挡件用同尺度模型端视。
- [逐件及验收 JSON](stage3_refinement/experiments/full_facade_ba_cad_depth_fusion/stage3_ba_facade_report.json) · [运行日志](stage3_refinement/experiments/full_facade_ba_cad_depth_fusion/run.log) · [本体 OBJ](stage3_refinement/experiments/full_facade_ba_cad_depth_fusion/stage3_ba_facade_refined.obj) · [含上下文 OBJ](stage3_refinement/experiments/full_facade_ba_cad_depth_fusion/stage3_ba_facade_with_ctx.obj)。两份各 131 组，50 个非配套构件与 V3 逐顶点、逐面一致。

| 檐排 | 高度变化 cm | 沿檐绝对变化中位／最大 cm |
| --- | ---: | ---: |
| 抱厦东 | +0.23 | 0.23／1.67 |
| 抱厦南 | +0.80 | 0.25／0.58 |
| 抱厦北 | +0.58 | 1.83／1.84 |
| 前殿南 | +0.21 | 0.28／0.66 |
| 前殿北 | +6.22 | 5.44／25.00 |

- **留出验证**　同批 1023＋416 窗口及 SHA-256 一致。422 个有效斗栱训练窗参与本轮求解，0309／0688／0499 全程排除于训练，屋顶俯拍泄漏 0。固定 SIMPLE_RADIAL `k1=-0.11473846`、FFD OFF。全立面 129 件配对中位 DT（V3／纯图纸／融合）1.54／1.67／1.63 px，斗栱 61 件为 1.80／1.93／1.88 px。同一批可见采样点上，纯图纸到融合 2.05→1.88 px。八例逐项见 JSON。原单测 19/19、348 个受保护路径哈希一致，73 张图和网页均已核对。
- **几何验收**　复读 OBJ，五排进深距图纸最大 0.010 mm，18 对柱头水平接触差最大 0.007 mm，竖向为 0，六角闭合最大 0.004 mm，均为导出舍入量级。抱厦北、南侧排相对旧 BA 的进深中位分别内收 50.5、44.8 cm，与图纸轴锁一致。
- **终审要看**　0309 前殿北东角比手工版仍低 3.1 cm，ENU X、Y 分别差 −18.9、−6.0 cm，原因之一是 ⑨ 山墙硬锁，经图或照片核准前保持此约束。0499 抱厦角科对手工版的 ΔXYZ 为 −3.7／+31.1／+16.3 cm，保留原片供判断。`SJ-34_north_14` 沿檐触及 +25 cm 上限。融合版对纯图纸留出改善，整体仍落后 V3，供终审比图取舍。

---

## 63 件斗栱图纸三维落位 · 已交付（2026-12-08）

- 按平面、东南北立面、剖面及大样重新落位 SJ-30–35，坐斗底为原点，使用项目固定 CAD→ENU 配准。抱厦 ⑫/A、⑫/H 两角科使用三向数字尺寸链，图纸 XYZ 分别为 (40.725, −9.290, +4.135) m、(40.725, +9.290, +4.080) m。其余 61 件至少一轴用尺寸标定后的图面量读。前殿外廊按平面同排柱中心线读进深，抱厦侧排采用 A/H 轴深度。Z 按坐斗接触面取值。
- [立面取点](stage3_refinement/experiments/dougong_elevation_xyz/elevation_pick_points.png) · [六类总览](stage3_refinement/experiments/dougong_elevation_xyz/six_type_xyz_overview.png) · [63 件逐件对照](stage3_refinement/experiments/dougong_elevation_xyz/index.html) · [坐标与逐轴证据](stage3_refinement/experiments/dougong_elevation_xyz/cad_elevation_dougong_xyz.json)。62 件同裁框显示原片、图纸落位、现有模型，遮挡件 `SJ-32_east_21` 给同尺度模型端视。照片只参与对照。
- [含上下文 OBJ](stage3_refinement/experiments/dougong_elevation_xyz/facade_dougong_drawing_with_ctx.obj) · [本体 OBJ](stage3_refinement/experiments/dougong_elevation_xyz/facade_dougong_drawing_body.obj)。复读两份各 131 组，63 个坐斗底与清单相符，68 个非斗栱组逐顶点、逐面一致。63 张单件图、两张总图和索引链接已验证。275 个原受保护文件和本轮 10 个直接输入 SHA-256 一致。
- 叠图可见图纸直接落位与照片的差异。0309 的前殿北东角 `SJ-35_north_28` 图纸量读坐斗底 +5.464 m，比现有手工模型低 9.3 cm，两只檩端仍低于原片对应部位。抱厦侧排与现有模型的横向差最大约 0.51 m，按 A/H 轴深度的取法列在清单内。若接做融合，先核对抱厦侧排承托深度与全局 CAD→ENU 配准。

## 63 件斗栱圆檩标高对照 · 已交付

- [六类代表件总览](stage3_refinement/experiments/dougong_purlin_comparison/six_type_overview.png) · [63 件逐件图索引](stage3_refinement/experiments/dougong_purlin_comparison/index.html) · [测量 JSON](stage3_refinement/experiments/dougong_purlin_comparison/purlin_measurements.json)。按前一张 0309 示例绘制，原片侧用青线定位圆檩，端视侧从现有 OBJ 读取檩顶、轴心、檩底和坐斗底。
- 复跑原选图保持 1023 + 416 和原切片 SHA-256，62 件有原片，遮挡件 `SJ-32_east_21` 只列模型端视和尺寸。两处局部手工校准沿用，其余取 V3。抱厦 SJ-30–32 为 Φ240 / 檩底距坐斗底 515 mm，前殿 SJ-33–35 为 Φ250 / 320 mm。63 张单件图、总览和索引链接已核对，来源模型与求解代码 SHA-256 一致。
- 对照图的「图纸标高」指把 OBJ 的 Z 值换到图纸零点（ENU +0.780 m）。61 件位置来自 V3，另两件以图纸轴线和尺寸给初值后用照片手调。这批对照没有逐件按图纸标注重建三维坐标。

## 两处角科手动校准 · 已导出

- [图纸轴线与尺寸链](stage3_refinement/experiments/manual_corner_alignment/cad_corner_initialization.png) 标明北立面 ①–⑨、东立面 A–H 和平面图两个柱心。用三向图纸和大样给初值与柱径。旧版 Stage 2 主要使用立面匹配框及吸附后的柱排或墙线。
- [0499 标高复核后的三联图](stage3_refinement/experiments/manual_corner_alignment/cad_seed_height_corrected_triptych_0499.png) 使用 ⑫/A 柱轴与同一批原片裁框。A 侧柱上皮原印 +3.045 m，与同侧两条尺寸链不符；两条链均推得 +4.045 m，加大样中的 90 mm 得坐斗底 +4.135 m（ENU +3.355 m），与 3-3 剖面的 4.650 − 0.515 一致。R 在裁图里比瓶肚低约 8 px。右图沿用已经校准的 OBJ。[标高原图对照](stage3_refinement/experiments/manual_corner_alignment/cad_elevation_height_evidence_0499.png) · [旧三联图](stage3_refinement/experiments/manual_corner_alignment/cad_seed_photo_triptych_0499.png)（旧图把 H 侧 +3.990 m 柱上皮直接当作 A 侧坐斗底，R 低约 48 px）。
- `SJ-35_north_28` 用 `0309_V` 两只圆檩端心及 `0688_V` 可见端心校准；三点平均原片误差 60.6→6.2 px。相邻整柱的柱头收至图纸 Φ230 mm，柱脚沿用 V3 截面与柱脚位置，上端与角科共心。抱厦 `SJ-32_east_26` 柱头按 Φ310 mm，`0499_V` 的 R 点落在用户标出的瓶肚中心，瓶脚按近邻 SfM 深度与檩枋上面核对。瓶嘴和另一侧轮廓仍受简化网格及遮挡影响。
- [手工校准原片／前后对照](stage3_refinement/experiments/manual_corner_alignment/manual_corner_comparison.png) · [标注及误差 JSON](stage3_refinement/experiments/manual_corner_alignment/manual_corner_alignment_report.json) · [含上下文 OBJ](stage3_refinement/experiments/manual_corner_alignment/stage3_ba_facade_with_ctx.obj) · [本体 OBJ](stage3_refinement/experiments/manual_corner_alignment/stage3_ba_facade_refined.obj)。两份各 131 组，复读核对其余 128 组几何逐项一致，267 个受保护文件 SHA-256 一致。两处局部位置独立修正，V3 的全局檐线闭合需在下一轮使用这些控制点另行评估。
- [131 件立面构件高度清查](stage3_refinement/experiments/manual_corner_alignment/facade_component_height_audit.json) 逐件记录 Stage 2 初值来源、Stage 2／V3／手工版 OBJ 的 ENU 高程范围，以及已核实的图纸标记。覆盖 50 柱、63 斗栱、18 件门窗栏杆和披水。斗栱和门窗的 Stage 2 高度来自立面匹配框，斗栱统一补偿 +0.14 m；柱顶按区给定。当前手工版仍是两角科加一根相连柱。
- [SJ-35 构件面复核](stage3_refinement/experiments/manual_corner_alignment/sj35_height_reference_check.png) 中，前殿 2-2 剖面的 5.775 m 尚未落实到北外廊该角科的具体构件面，4-4 图的 +5.545 m 明确是抱头梁下皮。[0309／0688 试算图](stage3_refinement/experiments/manual_corner_alignment/cad_height_candidate_triptych_0309_0688.png) 已标为假设：只有 5.775 m 对应同件檩底时，扣大样的 0.320 m 才得到坐斗底 +5.455 m，暂停作为图纸控制值。照片校准的 +5.55651 m 是 OBJ 坐斗底原点（ENU +4.77651 m）的换算值，两者的约 10 cm 差值不能作为实物高差。已校正 131 件清查中的这一条；下轮优先实测同视角的檩端中心或坐斗底，再核对剖切线。275 个受保护文件 SHA-256 一致。
- 直接复读已对齐的 OBJ，`SJ-35_north_28` 两根顶部圆檩均为 Φ250 mm，建模段长 775 mm。图纸坐标檩底／轴心／檩顶依次为 +5.87651／+6.00151／+6.12651 m（ENU 分别 +5.09651／+5.22151／+5.34651 m），檩底比坐斗底高 320 mm。同面条件下，模型檩底比 5.775 m 高 101.51 mm；实际剖面对应面仍待确认。
- [0309 顶部圆檩定位与端面标高图](stage3_refinement/experiments/manual_corner_alignment/sj35_aligned_purlin_height_diagram.png) 左侧在原片圈出实物，右侧用已校准 OBJ 的端面标出梁顶、轴心、梁底与坐斗底，+5.775 m 单独作待核参照线。

## 圆柱外表面拟合 V3 · 已交 Gemini 终审（2026-12-07）

- **完成**　基于 V1 复跑 91.5 s，恢复 `SJ-33/35` 图纸 Φ230 mm 柱头，移除 V2 上段自由 2D 拟合。抱厦东以 ENU +X 为外侧，锁定 V1 初配 Y 贯穿初配及 BA。三排曲面拟合柱法向锚 `σ=0.04 m`。东山墙仅解除两角科的东西强耦合，保持南北向柱顶残差和六角闭合。
- **产物**　[08 双视角外轮廓](stage3_refinement/experiments/full_facade_ba_cyl_surface_v3/08_dualview_outer_contours.png) · [07 八例](stage3_refinement/experiments/full_facade_ba_cyl_surface_v3/07_user8_regression_check.png) · [报告 JSON](stage3_refinement/experiments/full_facade_ba_cyl_surface_v3/stage3_ba_facade_report.json) · [日志](stage3_refinement/experiments/full_facade_ba_cyl_surface_v3/run.log) · [本体 OBJ](stage3_refinement/experiments/full_facade_ba_cyl_surface_v3/stage3_ba_facade_refined.obj) · [含上下文 OBJ](stage3_refinement/experiments/full_facade_ba_cyl_surface_v3/stage3_ba_facade_with_ctx.obj)。00–07 与两张 08 可读，两份 OBJ 各 131 组。外轮廓 08 沿用 V1 六件 12 个裁框，原片／V1／V3 并列，约 2 px 亮色实线。
- **三排位移**　抱厦东 40 个中段外弧点共享 `dn_east=-0.05056 m`，其中 `_01` 贡献 24 点，六柱初配 Y 差为零，导出相对锁定 Y 的差低于 0.01 mm。按 V1 外法向，抱厦东／前殿南／前殿北初配中位差（cm）为 −5.05／0.00／0.00，最终为 **−6.81／−1.13／−1.63**。`row_dn_m`（V1 → V3）分别为 +0.0560→+0.0412、+0.0829→+0.0762、+0.0795→+0.0640。
- **抱厦东六柱最终 ENU ΔXY（V3 相对 V1，cm）**　`_01` (−6.22, −0.16)，`_02` (−6.54, −0.10)，`_03` (−6.94, −0.19)，`_04` (−7.01, −2.47)，`_05` (−7.41, +3.99)，`_06` (−6.68, −0.04)。这些 Y 差来自 V1 最终柱位与锁定的 V1 初配 Y 之差。
- **前殿东山墙**　以半径和局部 XY 限域内 `z≥3.2 m` 的红点坐标中位作为柱顶参考，北、南分别 11 和 72 点，估计 X 为 −4.818 / −4.222 m。共享檐线初值较原 Stage 3A 东移 7.98 cm，BA 相对该初值回移 6.48 cm。最终 `SJ-35_north_28`、`SJ-35_south_29` 较 V1 实际东移 **2.50 / 2.39 cm**。
- **东北角四张训练图**　ENU 方位角从正东逆时针计，`0153_V` −29.9°、`0292_V` +32.4°、`0293_V` +33.7°、`0312_V` +36.9°。每向东 1 cm 的裁图位移约 0.44–0.70 px，水平响应有正有负，四机位都在东侧，代替不了西侧视角。`0309_V`、`0688_V` 已核对为目标件专用视觉留出。
- **留出 DT（V1 → V3，px）**　全立面 **1.44→1.55**，柱 1.07→1.09，斗栱 1.56→1.80，门窗 2.86→2.73。八例为 `SJ-30_east_18` 无有效值→2.40，`SJ-31_east_06` 2.27→2.43，`SJ-33_south_12` 1.78→1.11，`SJ-35_north_28` 5.77→5.53，`col_front_south_06` 3.54→2.94，`col_baoxia_e12_04` 1.13→1.89，`col_front_south_03` 0.81→0.88，`col_baoxia_e12_02` 2.71→0.95。全立面点云中位 9.02→9.60 cm。
- **接触与闭合**　16 对柱顶接触中位／最大从 0.33/3.24 到 **1.01/6.33 cm**，最大值出现在南东角 `SJ-35_south_29`，实际接触 ΔXY 为 (+5.37,+3.36) cm。六角复算误差（单位 10⁻⁵ cm）依次为 `SJ-32_east_21` 0.64、`SJ-32_east_26` 1.80、`SJ-35_north_27` 1.86、`SJ-35_north_28` 1.92、`SJ-35_south_27` 2.72、`SJ-35_south_29` 2.86。
- **验证与接手**　同批 1023 + 416 切片 SHA-256 `ba205fb40b66af5cb4232a9f37e9eae70a21473a731586bbc206544251a2ffcd`。固定 `SIMPLE_RADIAL k1=-0.11473846`、FFD OFF、50 柱垂直，12 个前殿柱头复核 Φ230 mm。单测 **19/19**、共享一维拟合合成检查通过，**251 个**受保护文件 SHA-256 相同。Gemini 重点看东北角两原片中仍可见的轮廓余差、南东角接触、抱厦东 `_04` 留出退步。

## 工作入口

- [立面 BA](stage3_refinement/run_stage3_ba_full_facade.py) 使用本地 `mixgs-viewer`、`--use-lineart --use-context-dougong --fit-cylinder-surfaces --cylinder-surface-v3 --crop-sz 192`，消费 [Stage 2 本地修正版](stage2_assembly/experiments/stage2_fixed_local/)。生产 [Stage 2 清单](stage2_assembly/stage2_manifest.json)、[Stage 3 OBJ](stage3_refinement/stage3_facade_refined.obj)、[Stage 1 资产](stage1_components/models/)及旧试验目录受保护。
- [V1 参考报告](stage3_refinement/experiments/full_facade_ba_cyl_surface/stage3_ba_facade_report.json) · [V1 双视角外轮廓](stage3_refinement/experiments/full_facade_ba_cyl_surface/08_dualview_outer_contours.png) · [Corner-Hinge V2](stage3_refinement/experiments/full_facade_ba_corner_hinge_v2/) · [Context V2](stage3_refinement/experiments/full_facade_ba_context_v2/)。
- 本地 RTX 4060 可运行 PyTorch/Lineart。旧交接记录了 MeshLab 的 NVIDIA 驱动版本不匹配，重启后待复核。服务器、屋顶、剖面、白皮书和图纸等分支见历史归档。
