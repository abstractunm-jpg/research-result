# CAD-to-3D Architectural Geometric Prior & SfM Verification Pipeline (LLM / Agent Technical Specification)

> **Audience**: This document is a structured, machine-readable technical specification designed for LLMs, research coding agents, and downstream 3DGS / 2DGS / ControlNet refinement pipelines.  
> **Human-oriented Chinese guide**: See [README_ZH.md](README_ZH.md).

---

## 1. Problem Formulation & Core Paradigm

Given:
1. A set of **multi-scale 2D orthographic architectural drawings** $\mathcal{D} = \{I_{\text{south}}, I_{\text{north}}, I_{\text{east}}, I_{\text{west}}, I_{\text{sec22}}, \dots\}$ (plans, elevations, cross-sections containing annotation clutter and non-trivial drawing-vs-reality geometric discrepancies of $0.2\text{--}1.1\text{ m}$), and
2. A **metric ENU 3D real-world surface cloud** $\mathcal{P}_{\text{real}} = \mathcal{P}_{\text{SfM}} \cup \mathcal{P}_{\text{3DGS}}^{\text{opaque}}$ reconstructed from outdoor UAV/terrestrial imagery (which suffers from deep under-eave occlusions, missing soffits/colonnades, and blurry high-frequency roof ornaments),

this pipeline produces a **metric-aligned, SfM-verified, confidence-tagged 3D geometric prior** $\mathcal{G}_{\text{prior}} = \{(\mathbf{x}_i, \mathbf{c}_i, s_i, w_i)\}$ **without assuming 1:1 global geometric perfection between the 2D drawings and the physical building**.

### Key Architectural Principles
1. **Plinth-Locked RTK Gravity-Vertical 5-DoF Global Registration** (`pitch = roll = 0`): Locks `tz` directly to the physical plinth top (`Z_cad = 0.000`, preventing thick roof-tile anchors from pulling `tz` upward) and avoids tilt drift caused by asymmetric foliage or roof spires.
2. **Data-Driven 3-Layer Facade Depth Separation + Per-Opening Local Snapping**: Automatically detects from $\mathcal{P}_{\text{real}}$ the distinct physical planes of (i) outer veranda columns, (ii) outer masonry wall face, and (iii) recessed wooden doors/windows directly from dark-red wood RGB clusters (measured inset $\approx 0.29\text{--}0.35\text{ m}$), followed by per-opening local $(\Delta d, \Delta z)$ snapping in Operator 4.
3. **Four Standardized 2D-to-3D Volumetric Lifting Operators**: Converts 2D raster linework into closed 3D volumetric surfaces (revolution solids, 2-view visual hulls, ridge-relative inflated sculptures, and multi-layer facades).
4. **3-State SfM/3DGS Geometric Verification Gate**: Classifies every predicted 3D prior point into `VERIFIED_INLIER`, `OCCLUDED_COMPLETION`, or `CONFLICT_OUTLIER`, automatically pruning drawing errors wherever real SfM/3DGS has contradicting evidence while preserving true occluded under-eave completions.

---

## 2. System Architecture & Dataflow

```mermaid
flowchart LR
    subgraph Inputs
        CFG["scene_config.json<br/>(drawing calib, text boxes,<br/>fenestration bands, thresholds)"]
        IMG["2D Orthographic Drawings<br/>(Elevations + Sections)"]
        ENU["Real ENU Point Clouds<br/>(SfM + Opaque 3DGS Centers)"]
    end

    subgraph Stage1["Stage 1: Global 5-DoF RTK-ICP"]
        CLEAN["Text-Box Masking &<br/>Binary Ink Extraction"]
        FOL["Foliage RGB Filter<br/>+ 85%-Trimmed 5-DoF ICP<br/>(tx, ty, tz, yaw, scale)"]
    end

    subgraph Stage2["Stage 2: Auto 3-Layer Facade Detection"]
        HIST["1D Spatial Density Modes<br/>& Column Peak Finding"]
        LAYERS["Detected Planes:<br/>y_col, y_wall, y_fen (inset 0.5m)<br/>+ Exact Column X/Y Centers"]
    end

    subgraph Stage3["Stage 3: 4 Volumetric Lifting Operators"]
        OP1["Op1: 3D Surface of Revolution<br/>(Baoding, Pendant Columns, Columns)"]
        OP2["Op2: 2-View Visual Hull Carving<br/>V = M_YZ ∧ M_XZ (3D Dougong, Chiwen)"]
        OP3["Op3: Real-Ridge Fitting +<br/>Ridge-Relative 3D Inflation<br/>z_3d = Z_real(t) + (z_cad - Z_cad(t))"]
        OP4["Op4: 3-Layer Facade Projection<br/>+ Swept Under-Eave Soffits"]
    end

    subgraph Stage4["Stage 4: 3-State SfM Verification"]
        HASH["Spatial Hash Query<br/>(d_i = NN dist, rho_i = local density)"]
        GATE{"Classification Gate"}
        V_IN["VERIFIED_INLIER<br/>d_i <= 0.22m (w=1.0)"]
        V_OC["OCCLUDED_COMPLETION<br/>rho_i < 6 (w=0.6)"]
        V_CF["CONFLICT_OUTLIER<br/>rho_i >= 6 & d_i > 0.38m (PRUNED)"]
    end

    subgraph Outputs
        OUT1["verified_3d_prior.ply (ENU)"]
        OUT2["verification_confidence_map.ply"]
        OUT3["verification_report.json"]
        OUT4["pipeline_verification_sheet.png"]
    end

    CFG --> CLEAN & FOL & OP4 & GATE
    IMG --> CLEAN --> OP1 & OP2 & OP3 & OP4
    ENU --> FOL --> HIST --> LAYERS --> OP1 & OP2 & OP3 & OP4
    OP1 & OP2 & OP3 & OP4 --> HASH --> GATE
    GATE --> V_IN & V_OC --> OUT1 & OUT2 & OUT3 & OUT4
    GATE --> V_CF --> OUT2 & OUT3
```

---

## 3. Coordinate Systems & Transformations

1. **CAD Local Metric Frame** $(x_c, y_c, z_c)$ in meters:
   - $x_c$: West $\to$ East (`0.0` at West wall axis `(1)`).
   - $y_c$: South $\to$ North (`0.0` at building longitudinal centerline).
   - $z_c$: Upward (`0.0` at plinth top `±0.000`).
2. **2D Drawing Pixel-to-Meter Calibration**:
   $$h_m = \text{sign}_h \cdot \frac{u - u_0}{\text{scale}_h}, \qquad z_m = \frac{v_0 - v}{\text{scale}_v}$$
3. **CAD Local $\leftrightarrow$ WGS84 Local ENU** (`tx, ty, tz, yaw, scale`; `pitch = roll = 0`):
   $$\begin{bmatrix} x_e \\ y_e \end{bmatrix} = s \begin{bmatrix} \cos\psi & -\sin\psi \\ \sin\psi & \cos\psi \end{bmatrix} \begin{bmatrix} x_c - p_x \\ y_c - p_y \end{bmatrix} + \begin{bmatrix} t_x \\ t_y \end{bmatrix}, \qquad z_e = s \cdot z_c + t_z$$
   COLMAP camera projection convention: $\mathbf{x}_{\text{cam}} = \mathbf{R}\mathbf{x}_{\text{enu}} + \mathbf{t}$.

---

## 4. Mathematical Specification of the 4 Lifting Operators & Verification Gate

### Operator 1: Axisymmetric 3D Surface of Revolution (`op1_surface_of_revolution`)
- **Target components**: `Baoding` (spherical urn finial), hanging lotus pendant columns (`垂莲柱`), column shafts/bases.
- **Method**: Close 1px gaps on ink crop $\to$ flood-fill exterior background to obtain solid silhouette $M$ $\to$ extract half-width $r(z_k) = \frac{1}{2}(c_{\max}(z_k) - c_{\min}(z_k) + 1) / \text{scale}_h$ $\to$ revolve $360^\circ$ around $(c_x, c_y)$.

### Operator 2: 2-View Orthographic Visual Hull Carving (`op2_visual_hull_2view`)
- **Target components**: Multi-tier cantilevered `Dougong` brackets (`East(Y,Z) ∩ Sec22_Baoxia(X,Z)`), `Chiwen` ridge ornaments (`West(Y,Z) ∩ Sec22_Hou(X,Z)`).
- **Method**: On a 3D voxel grid of resolution $v \approx 0.032\text{--}0.04\text{ m}$,
  $$V(x, y, z) = M_{YZ}\big(\Pi_{YZ}(x,y,z)\big) \;\land\; M_{XZ}\big(\Pi_{XZ}(x,y,z)\big)$$
  For hanging brackets with inter-bracket air gaps under a continuous beam, enable `flood_bottom=True` so exterior flood-fill enters from both top and bottom borders. Extract 6-connected boundary surface voxels only.

### Operator 3: Real-Surface Ridge Fitting + Ridge-Relative 3D Inflation (`op3_ridge_relative_inflate`)
- **Target components**: Diagonal hip/qiang ridge sculptures (`垂兽` & `仙人走兽`).
- **Motivation**: Measured CAD drawings frequently exhibit $0.5\text{--}1.1\text{ m}$ roof curvature sag discrepancies relative to physical heritage roofs.
- **Method**:
  1. Fit real ridge curve $Z_{\text{real}}(t)$ directly from non-foliage $\mathcal{P}_{\text{real}}$ along the 3D ridge trajectory $\mathbf{r}_{xy}(t)$.
  2. Compute 2D interior distance transform $d(u, v) = \text{DT}(\neg M)$ on the closed CAD ornament silhouette.
  3. Inflate perpendicular to the ridge tangent: $\pm h_{\max}\sqrt{\hat{d}(2 - \hat{d})}$, and transfer vertically onto the real roof:
     $$z_{\text{3D}} = Z_{\text{real}}(t) + \big(z_{\text{CAD}} - Z_{\text{CAD}}(t)\big)$$

### Operator 4: 3-Layer Depth-Separated Facade Projection (`op4_depth_separated_facade`)
- **Target components**: Outer brick walls (`y_wall`) vs. recessed wooden doors/windows (`y_fen = y_wall ± recess_depth_m`).
- **Method**: Mask out foreground column strips (`|h - h_col| < hw`), then route ink pixels inside `fenestration_openings_cad` boxes to `fen_coord` (inset $0.50\text{ m}$) and remaining masonry pixels to `wall_coord`.

### Stage 3.5 & Stage 3.6: Part-Wise Local Raw-SfM Registration + Multi-View Photo-Edge Rollback Gate
Because heritage timber structures exhibit non-rigid inter-part deformation, the pipeline decomposes the building into **114 independent architectural parts** and runs bounded local 3-DoF $(\Delta x, \Delta y, \Delta z)$ 75%-trimmed ICP strictly against raw SfM points (Stage 3.5), while separating concentric circular windows into outer masonry rings (`wall_coord`) vs. inner wooden rims (`fen_coord`). Because sparse skyline ornaments (e.g., `rear_baoding`, `rear_chiwen`) can be pulled toward dense underlying ridge tiles by pure point-cloud ICP, **Stage 3.6 (`stage3_6_photo_edge_gate_and_refine`)** projects each candidate shift onto calibrated multi-view COLMAP photos, automatically **rolls back** any SfM shift that degrades photo silhouette/edge alignment, refines bounded 3-DoF on the multi-view photo objective, and renders held-out reprojection overlays (`photo_reproj_verification.png`).

### Stage 4: Honest Raw-SfM Geometric Verification (`stage4_sfm_verify_and_prune`)
Reports strict **raw-SfM-only** metrics (`raw_sfm_median_cm`, `raw_sfm_p90_cm`, `raw_sfm_pct_5cm`, `raw_sfm_pct_10cm`, `raw_sfm_pct_22cm`) alongside per-part registration shifts in `verification_report.json`. For each predicted 3D point $\mathbf{p}_i$ (with nearest-neighbor distance $d_i$ to raw SfM and local real point count $\rho_i$ within radius $r_{\text{occ}} = 0.40\text{ m}$):
- **`VERIFIED_INLIER`** ($d_i \le 0.22\text{ m}$): Keep, confidence $w_i = 1.0$ (Green).
- **`OCCLUDED_COMPLETION`** ($d_i > 0.22\text{ m} \land \rho_i < 6$): Keep, visibility-gated completion confidence $w_i = 0.6$ (Cyan).
- **`CONFLICT_OUTLIER`** ($\rho_i \ge 6 \land d_i > 0.38\text{ m}$): **Prune** ($w_i = 0.0$, Red).

---

## 5. CLI Interface, File Structure & Downstream 3DGS Integration Contract

### Directory Layout
```text
/home/ctq/下载/work/cad_to_3d_paradigm/
├── scene_config.json                  # Declarative scene, drawing calibration & threshold config
├── run_pipeline.py                    # Zero-external-dependency Python 3 + PIL automated pipeline
├── README_ZH.md                       # Chinese user guide with flowcharts
├── README_EN.md                       # This LLM technical specification
└── output/
    ├── verified_3d_prior.ply          # Conflict-pruned ENU 3D geometric prior (binary PLY)
    ├── verification_confidence_map.ply# 3-state color-coded verification map (Green/Cyan/Red)
    ├── merged_sfm_plus_verified_prior.ply
    ├── merged_3dgs_plus_verified_prior.ply
    ├── verification_report.json       # Quantitative per-component metrics + solved 5-DoF & layers
    └── pipeline_verification_sheet.png
```

### Execution
```bash
python3 /home/ctq/下载/work/cad_to_3d_paradigm/run_pipeline.py \
    --config /home/ctq/下载/work/cad_to_3d_paradigm/scene_config.json
```

### Downstream Integration Patterns for Agents
1. **3DGS / 2DGS Occlusion Seeding**: Load `verified_3d_prior.ply` and `verification_confidence_map.ply`; seed new 2D/3D Gaussians specifically at `OCCLUDED_COMPLETION` (Cyan) points (under-eave soffits, recessed window lattices, tree-occluded Dougong) to resolve cold-start holes without perturbing well-observed roof regions.
2. **Line-Conditioned Diffusion / ControlNet Refinement**: Project `verified_3d_prior.ply` (or `VERIFIED_INLIER` edges) through any COLMAP PINHOLE camera (`x_cam = R @ x_enu + t`) using 3DGS depth Z-buffering to synthesize pixel-aligned 2D line/structure conditioning maps for targeted deblurring or normal prediction, then back-propagate into `3dgs/point_cloud/iteration_30000/point_cloud.ply`.
3. **Extending to New Fine Components** (e.g., `垂莲柱` pendant columns or custom carved brackets): Add the component's `(h_range, z_range)` crop to `scene_config.json`, invoke `op1_surface_of_revolution` (axisymmetric) or `op2_visual_hull_2view` (orthogonal pair), and pass the resulting points into `stage4_sfm_verify_and_prune()` to obtain automatic SfM validation.
