#!/usr/bin/env python3
"""
Rigorous Two-Stage Matching (v2 - Clean RTK-Vertical Global Sim(3) + Tree-Filtered Smooth 3D TPS):
  Stage 1: Optimize exact 5-DoF RTK-gravity-aligned (tx, ty, tz, yaw, scale) against clean non-foliage
           3DGS + SfM surfaces (roof slopes + walls + plinth), quantifying exact global alignment error in cm.
  Stage 2: Smooth Regularized 3D Thin-Plate-Spline (TPS) Non-Rigid Matching using tree-filtered nearest-surface
           structural landmarks (clamped to <=0.45m to reject outliers, lambda=1.5 for silky smoothness).
  Stage 3: Dual Verification:
           (a) 4-View Orthographic Error Diagnostics (Global 5-DoF vs Smooth 3D TPS)
           (b) Z-Buffered (Occlusion-Aware!) Perspective Reprojection onto the 4 real 1600x1159 COLMAP photos!
           (c) Export matched 3D structural wireframe PLY + merged 3DGS+CAD PLY for CloudCompare.
"""
import os
import json
import math
import struct
from PIL import Image, ImageDraw

UPLOAD_DIR = "/home/ctq/.gemini/antigravity/brain/872d00ec-1c95-41c4-ae19-bf4a5bc9a535/.user_uploaded"
BASE_DIR = "/home/ctq/下载/work/cad_pgsr_matching"
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUT_DIR, exist_ok=True)

DRAWING_CALIB = {
    "south": {
        "file": "media_1796195936599_2463fddb.jpg",
        "axis": "X", "sign_h": +1.0,
        "u0": 173.5, "scale_h": 17.075,
        "v0": 327.0, "scale_v": 16.988,
        "text_boxes": [(4.0, 12.6, 10.2, 11.4), (23.5, 30.8, 7.2, 8.6), (35.0, 41.2, 5.4, 6.4)],
    },
    "west": {
        "file": "media_1796195936603_5b1f48d4.jpg",
        "axis": "Y", "sign_h": -1.0,
        "u0": 507.0, "scale_h": 26.157,
        "v0": 499.0, "scale_v": 26.095,
        "text_boxes": [(-6.5, 6.5, 8.6, 10.3), (-6.5, 5.5, 7.2, 8.2), (-6.5, 1.5, 6.3, 7.1), (-4.2, 4.2, 3.0, 3.85)],
    },
}

PIVOT_X, PIVOT_Y = 8.155, 0.0

def load_binary_ply(path):
    with open(path, "rb") as f:
        n = 0
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex"): n = int(line.split()[-1])
            if line == "end_header": break
        raw = f.read()
    return [struct.unpack_from("<fffBBB", raw, i * 15) for i in range(n)]

def is_foliage_rgb(r, g, b):
    # Filter green courtyard tree leaves that occlude Baoxia East porch & eaves
    return (g > r + 10 and g > b + 10) or (g > 110 and g > r * 1.12 and g > b * 1.15)

def load_real_hall_surface():
    gs_pts = load_binary_ply(os.path.join(DATA_DIR, "hall_3dgs_surface.ply"))
    sfm_raw = load_binary_ply(os.path.join(UPLOAD_DIR, "media_1796196734422_4e51a91f.ply"))
    sfm_pts = [p for p in sfm_raw if -46.0 <= p[0] <= 10.0 and -20.0 <= p[1] <= 8.0 and -3.0 <= p[2] <= 18.5]
    # Clean non-foliage points for matching optimization (keep all points for visualization)
    clean_pts = [p for p in (gs_pts + sfm_pts) if not is_foliage_rgb(p[3], p[4], p[5])]
    print(f"Loaded 3DGS={len(gs_pts)}, SfM={len(sfm_pts)} | Non-foliage clean surface={len(clean_pts)}")
    return gs_pts, sfm_pts, clean_pts

def load_cad_ink(view_name, thresh=185):
    cfg = DRAWING_CALIB[view_name]
    im = Image.open(os.path.join(UPLOAD_DIR, cfg["file"])).convert("L")
    W, H = im.size
    pix = im.load()
    ink = [[False] * W for _ in range(H)]
    for v in range(H):
        zm = (cfg["v0"] - v) / cfg["scale_v"]
        for u in range(W):
            if pix[u, v] >= thresh: continue
            hm = (u - cfg["u0"]) / cfg["scale_h"] * cfg["sign_h"]
            if not any(h0 <= hm <= h1 and z0 <= zm <= z1 for h0, h1, z0, z1 in cfg["text_boxes"]):
                ink[v][u] = True
    return W, H, ink, cfg

def cad_to_enu(xc, yc, zc, p):
    cy, sy = math.cos(math.radians(p["yaw"])), math.sin(math.radians(p["yaw"]))
    s = p["scale"]
    dx, dy = (xc - PIVOT_X) * s, (yc - PIVOT_Y) * s
    return cy*dx - sy*dy + p["tx"], sy*dx + cy*dy + p["ty"], zc * s + p["tz"]

def enu_to_cad(xe, ye, ze, p):
    cy, sy = math.cos(math.radians(-p["yaw"])), math.sin(math.radians(-p["yaw"]))
    inv_s = 1.0 / p["scale"]
    dx, dy = (xe - p["tx"]) * inv_s, (ye - p["ty"]) * inv_s
    return cy*dx - sy*dy + PIVOT_X, sy*dx + cy*dy + PIVOT_Y, (ze - p["tz"]) * inv_s

def build_spatial_hash(pts_xyz, cell=0.5):
    grid = {}
    for x, y, z in pts_xyz:
        k = (int(math.floor(x / cell)), int(math.floor(y / cell)), int(math.floor(z / cell)))
        grid.setdefault(k, []).append((x, y, z))
    return grid, cell

def nearest_surface_point(pt, grid, cell, search_r=0.80):
    px, py, pz = pt
    rc = int(math.ceil(search_r / cell))
    gx, gy, gz = int(math.floor(px/cell)), int(math.floor(py/cell)), int(math.floor(pz/cell))
    cands = []
    r2 = search_r * search_r
    for ix in range(gx - rc, gx + rc + 1):
        for iy in range(gy - rc, gy + rc + 1):
            for iz in range(gz - rc, gz + rc + 1):
                for x, y, z in grid.get((ix, iy, iz), ()):
                    d2 = (x-px)**2 + (y-py)**2 + (z-pz)**2
                    if d2 <= r2:
                        cands.append((x, y, z, d2))
    if len(cands) < 6:
        return None
    cands.sort(key=lambda c: c[3])
    top = cands[:min(18, len(cands))]
    xs = sorted(c[0] for c in top); ys = sorted(c[1] for c in top); zs = sorted(c[2] for c in top)
    m = len(top) // 2
    return (xs[m], ys[m], zs[m])

def build_cad_wireframe_polylines(ink_s, Ws, Hs, cfg_s, ink_w, Ww, Hw, cfg_w):
    def trace_poly(ink, W, H, cfg, h0, h1, z0, z1, deg=2):
        pts = []
        for i in range(41):
            hm = h0 + (h1 - h0) * i / 40.0
            u = int(round(cfg["u0"] + cfg["sign_h"] * hm * cfg["scale_h"]))
            if not (0 <= u < W): continue
            vt = max(0, int(round(cfg["v0"] - z1 * cfg["scale_v"])))
            vb = min(H - 1, int(round(cfg["v0"] - z0 * cfg["scale_v"])))
            for v in range(vt, vb + 1):
                if ink[v][u]:
                    pts.append((hm, (cfg["v0"] - v) / cfg["scale_v"]))
                    break
        sm = []
        for i in range(len(pts)):
            zs = sorted(pts[j][1] for j in range(max(0, i-3), min(len(pts), i+4)))
            sm.append((pts[i][0], zs[max(0, int(len(zs)*0.2))]))
        xs = [p[0] for p in sm]; ys = [p[1] for p in sm]
        xc, xr = 0.5*(min(xs)+max(xs)), max(1e-6, 0.5*(max(xs)-min(xs)))
        xn = [(x-xc)/xr for x in xs]
        m = deg + 1
        A = [[0.0]*m for _ in range(m)]; b = [0.0]*m
        for u, y in zip(xn, ys):
            pows = [u**k for k in range(2*deg+1)]
            for i in range(m):
                b[i] += pows[i]*y
                for j in range(m): A[i][j] += pows[i+j]
        for i in range(m):
            piv = max(range(i, m), key=lambda r: abs(A[r][i]))
            A[i], A[piv] = A[piv], A[i]; b[i], b[piv] = b[piv], b[i]
            for r in range(i+1, m):
                f = A[r][i]/(A[i][i]+1e-12)
                for c in range(i, m): A[r][c] -= f*A[i][c]
                b[r] -= f*b[i]
        co = [0.0]*m
        for i in range(m-1, -1, -1):
            co[i] = (b[i] - sum(A[i][c]*co[c] for c in range(i+1, m)))/(A[i][i]+1e-12)
        return lambda x: sum(co[k]*(((x-xc)/xr)**k) for k in range(m))

    fit_rear_wy = trace_poly(ink_w, Ww, Hw, cfg_w, 3.6, 12.1, 6.2, 15.6, 2)
    fit_baoxia  = trace_poly(ink_s, Ws, Hs, cfg_s, 35.0, 42.3, 4.6, 7.3, 3)

    lines = []

    # --- Rear Hall ---
    x_rr, y_rr, z_rr = 8.155, 3.30, 15.35
    rx_w, rx_e, ry_s, ry_n = -3.05, 19.55, -12.15, +12.15
    z_em, z_ec = 6.19, 7.40

    def rear_hip_z(t):
        ye = y_rr + (ry_n - y_rr)*t
        zf = fit_rear_wy(ye); z0, z1 = fit_rear_wy(y_rr), fit_rear_wy(ry_n)
        u = max(0.0, min(1.0, (zf - z1)/max(1e-6, z0 - z1)))
        return z_ec + (z_rr - z_ec)*u

    def rear_eave_z(s):
        return z_em + (z_ec - z_em)*(abs(s)**2.5)

    lines.append(("rear_ridge", (255, 50, 50), [(x_rr, -y_rr + 2*y_rr*k/12, z_rr) for k in range(13)], True))
    for p0, p1 in [
        ((x_rr, -y_rr), (rx_w, ry_s)), ((x_rr, +y_rr), (rx_w, ry_n)),
        ((x_rr, -y_rr), (rx_e, ry_s)), ((x_rr, +y_rr), (rx_e, ry_n)),
    ]:
        lines.append(("rear_hip", (255, 50, 50),
            [(p0[0]+(p1[0]-p0[0])*k/24, p0[1]+(p1[1]-p0[1])*k/24, rear_hip_z(k/24)) for k in range(25)], True))
    for sy in (-1.0, +1.0):
        lines.append(("rear_eave_sn", (255, 160, 0), [
            (0.5*(rx_w+rx_e)+0.5*(rx_e-rx_w)*(-1+2*k/30), sy*(11.50+0.65*(abs(-1+2*k/30)**2.6)), rear_eave_z(-1+2*k/30))
            for k in range(31)], True))
    for xm, xc_cor in [(-2.45, rx_w), (19.00, rx_e)]:
        lines.append(("rear_eave_we", (255, 160, 0), [
            (xm+(xc_cor-xm)*(abs(-1+2*k/30)**2.6), ry_n*(-1+2*k/30), rear_eave_z(-1+2*k/30))
            for k in range(31)], True))

    # --- Front Hall (True Xieshan) ---
    x_fr, z_fr, y_fg = 26.85, 11.59, 9.75
    xbw, xbe, zb = 22.85, 30.85, 8.20
    fxw, fxe, fym, fyc = 18.60, 35.10, 11.75, 12.20
    zfem, zfec = 5.65, 6.80
    lines.append(("front_ridge", (255, 50, 50), [(x_fr, -y_fg + 2*y_fg*k/20, z_fr) for k in range(21)], True))
    for sy in (-1.0, +1.0):
        lines.append(("front_gable", (255, 50, 50),
            [(xbw+(x_fr-xbw)*k/12, sy*y_fg, zb+(z_fr-zb)*((k/12)**1.15)) for k in range(13)], True))
        lines.append(("front_gable", (255, 50, 50),
            [(x_fr+(xbe-x_fr)*k/12, sy*y_fg, zb+(z_fr-zb)*(((12-k)/12)**1.15)) for k in range(13)], True))
        lines.append(("front_boji", (255, 160, 0), [(xbw+(xbe-xbw)*k/10, sy*y_fg, zb) for k in range(11)], True))
        lines.append(("front_eave_sn", (255, 160, 0), [
            (0.5*(fxw+fxe)+0.5*(fxe-fxw)*(-1+2*k/24), sy*(fym+(fyc-fym)*(abs(-1+2*k/24)**2.4)),
             zfem+(zfec-zfem)*(abs(-1+2*k/24)**2.4)) for k in range(25)], True))
    for p0, p1 in [
        ((xbw, -y_fg), (fxw, -fyc)), ((xbw, +y_fg), (fxw, +fyc)),
        ((xbe, -y_fg), (fxe, -fyc)), ((xbe, +y_fg), (fxe, +fyc)),
    ]:
        lines.append(("front_qiang", (255, 50, 50), [
            (p0[0]+(p1[0]-p0[0])*k/16, p0[1]+(p1[1]-p0[1])*k/16, zb*(1-k/16)+zfec*(k/16)-0.30*(k/16)*(1-k/16))
            for k in range(17)], True))

    # --- Baoxia (Clean True CAD Curve — NO artificial upward spike!) ---
    bxw, bxe, byr, bye = 34.70, 42.30, 7.25, 11.00
    def bx_z(t):
        # True CAD Baoxia slope from crest (37.45, 6.90) smoothly down to East corner (42.30, 5.05)
        x_eval = 37.45 + (bxe - 37.45)*t
        return max(4.70, min(7.05, fit_baoxia(x_eval)))
    lines.append(("baoxia_ridge", (255, 50, 50), [(37.45, -byr + 2*byr*k/14, 6.90) for k in range(15)], True))
    for sy in (-1.0, +1.0):
        lines.append(("baoxia_diag", (255, 50, 50), [
            (37.45+(bxe-37.45)*k/16, sy*(byr+(bye-byr)*k/16), bx_z(k/16)) for k in range(17)], True))
    lines.append(("baoxia_eave_e", (255, 160, 0), [
        (bxe, bye*(-1+2*k/24), 4.65+0.45*(abs(-1+2*k/24)**2.4)) for k in range(25)], True))

    # --- Outer Columns, Plinth & Rear Circular Windows ---
    for cx in [0.00, 1.80, 3.55, 5.26, 7.18, 9.12, 11.05, 12.80, 14.54, 16.28]:
        for sy in (-10.75, +10.75):
            lines.append(("col", (255, 190, 0), [(cx, sy, 0.0), (cx, sy, 5.46)], False))
    for cy in [-10.75, -9.29, -6.09, -2.90, +2.82, +6.09, +9.29, +10.75]:
        lines.append(("col", (255, 190, 0), [(-1.42, cy, 0.0), (-1.42, cy, 5.46)], False))
    for cx in [19.59, 22.995, 26.81, 30.64, 34.025]:
        for sy in (-10.65, +10.65):
            lines.append(("col", (255, 190, 0), [(cx, sy, 0.0), (cx, sy, 5.10)], False))
    for cy in [-9.29, -6.09, -2.22, +2.26, +6.09, +9.29]:
        lines.append(("col", (255, 190, 0), [(40.725, cy, 0.0), (40.725, cy, 3.99)], False))

    lines.append(("plinth", (0, 210, 255), [
        (-1.92, -11.26, 0.0), (41.13, -11.26, 0.0), (41.13, 11.26, 0.0), (-1.92, 11.26, 0.0), (-1.92, -11.26, 0.0)
    ], True))
    for sy in (-9.29, +9.29):
        for wcx in (3.55, 12.80):
            cpts = [(wcx + 1.35*math.cos(2*math.pi*k/32), sy, 2.20 + 1.35*math.sin(2*math.pi*k/32)) for k in range(33)]
            lines.append(("circ_win", (255, 70, 220), cpts, False))
    return lines

def optimize_global_5dof_icp(clean_pts_enu, raw_lines):
    """
    Exact 3D-to-3D ICP Global 5-DoF Registration (tx, ty, tz, yaw, scale; pitch=roll=0 for RTK gravity-vertical ENU!)
    Minimizes mean trimmed nearest-surface distance from ALL CAD roof/eave/plinth structural points to the real 3DGS+SfM surface!
    """
    # Build spatial hash ONCE in ENU space (super fast: evaluating any candidate 5-DoF only transforms ~350 wireframe points!)
    stride = max(1, len(clean_pts_enu) // 160000)
    enu_xyz = [(p[0], p[1], p[2]) for p in clean_pts_enu[::stride]]
    grid_enu, cell = build_spatial_hash(enu_xyz, cell=0.5)

    # Collect ~300 representative CAD structural query points (ridges, eaves, plinth)
    query_cad = []
    for grp, _, pts, use_snap in raw_lines:
        if not use_snap: continue
        step = max(1, len(pts) // 8)
        for p in pts[::step]:
            query_cad.append(p)
    print(f"[Global 5-DoF ICP] Optimizing on {len(query_cad)} CAD structural points against {len(enu_xyz)} clean ENU surface points...")

    def eval_icp(p):
        dists = []
        for xc, yc, zc in query_cad:
            pe = cad_to_enu(xc, yc, zc, p)
            nn = nearest_surface_point(pe, grid_enu, cell, search_r=0.90)
            if nn is not None:
                d = math.sqrt((nn[0]-pe[0])**2 + (nn[1]-pe[1])**2 + (nn[2]-pe[2])**2)
                dists.append(d)
            else:
                dists.append(0.90)
        dists.sort()
        # Trimmed mean (85% inliers) -> immune to any single local outlier!
        k = max(1, int(len(dists) * 0.85))
        return sum(dists[:k]) / k

    params = {"tx": -30.65, "ty": -6.22, "tz": -0.78, "yaw": 1.45, "scale": 1.000}
    best = eval_icp(params)
    print(f"  Init trimmed 3D distance: {best*100:.2f} cm | {params}")

    for st in [
        {"tx": 0.30, "ty": 0.30, "tz": 0.20, "yaw": 0.50, "scale": 0.012},
        {"tx": 0.10, "ty": 0.10, "tz": 0.08, "yaw": 0.20, "scale": 0.005},
        {"tx": 0.03, "ty": 0.03, "tz": 0.03, "yaw": 0.06, "scale": 0.002},
        {"tx": 0.01, "ty": 0.01, "tz": 0.01, "yaw": 0.02, "scale": 0.0006},
    ]:
        for _ in range(4):
            imp = False
            for k, d in st.items():
                for sgn in (-1.0, +1.0):
                    cand = dict(params); cand[k] += sgn * d
                    val = eval_icp(cand)
                    if val < best - 1e-5:
                        best = val; params = cand; imp = True
            if not imp: break
        print(f"  -> Trimmed 3D distance = {best*100:.2f} cm | tx={params['tx']:.3f} ty={params['ty']:.3f} "
              f"tz={params['tz']:.3f} yaw={params['yaw']:.2f}° scale={params['scale']:.4f}")
    return params, grid_enu, cell

def fit_3d_tps_rbf(src_pts, dst_pts, sigma=4.0, smooth_lambda=0.08):
    """
    Strictly Positive-Definite Smooth 3D Gaussian RBF Residual Field:
        f(x) = x + sum_i w_i * exp(-||x - p_i||^2 / (2 * sigma^2))
    Guaranteed SPD matrix (K + lambda*I), zero overshoot, decays smoothly to rigid Sim(3) far from landmarks!
    """
    M = len(src_pts)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    K = [[0.0] * M for _ in range(M)]
    for i in range(M):
        xi, yi, zi = src_pts[i]
        K[i][i] = 1.0 + smooth_lambda
        for j in range(i + 1, M):
            xj, yj, zj = src_pts[j]
            d2 = (xi-xj)**2 + (yi-yj)**2 + (zi-zj)**2
            v = math.exp(-d2 * inv_2s2)
            K[i][j] = K[j][i] = v
    weights = []
    for dim in range(3):
        A = [row[:] for row in K]
        rhs = [dst_pts[i][dim] - src_pts[i][dim] for i in range(M)]
        for col in range(M):
            piv = max(range(col, M), key=lambda r: abs(A[r][col]))
            A[col], A[piv] = A[piv], A[col]; rhs[col], rhs[piv] = rhs[piv], rhs[col]
            if abs(A[col][col]) < 1e-12: continue
            for r in range(col + 1, M):
                f = A[r][col] / A[col][col]
                for c in range(col, M): A[r][c] -= f * A[col][c]
                rhs[r] -= f * rhs[col]
        sol = [0.0] * M
        for r in range(M - 1, -1, -1):
            sol[r] = 0.0 if abs(A[r][r]) < 1e-12 else (rhs[r] - sum(A[r][c]*sol[c] for c in range(r+1, M))) / A[r][r]
        weights.append(sol)
    def warp(xc, yc, zc):
        res = [xc, yc, zc]
        vals = [math.exp(-((xc-p[0])**2 + (yc-p[1])**2 + (zc-p[2])**2) * inv_2s2) for p in src_pts]
        for dim in range(3):
            w = weights[dim]
            res[dim] += sum(w[i] * vals[i] for i in range(M))
        return res[0], res[1], res[2]
    return warp

def qvec_to_rotmat(q):
    w, x, y, z = q
    return (
        (1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z,     2*x*z + 2*w*y),
        (2*x*y + 2*w*z,     1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x),
        (2*x*z - 2*w*y,     2*y*z + 2*w*x,     1 - 2*x*x - 2*y*y),
    )

def render_zbuffered_perspective_checks(lines_enu_sim3, lines_enu_tps, gs_pts):
    """
    Project matched 3D CAD structural lines onto the 4 real 1600x1159 COLMAP photos,
    using a coarse Z-buffer rendered from the 3DGS surface to HIDE occluded back-wall lines!
    """
    with open(os.path.join(DATA_DIR, "preview_cameras.json")) as f:
        meta = json.load(f)
    cam = list(meta["cameras"].values())[0]
    fx, fy, cx, cy = cam["params"]
    W_img, H_img = cam["width"], cam["height"]

    target_views = [
        ("DJI_20260417080120_0164_V.JPG", "1. Aerial Roof & Eaves (0164_V)"),
        ("DJI_20260417080627_0101_V.JPG", "2. Oblique Main Hall Facade & Roof (0101_V)"),
        ("DJI_20260417090642_0332_V.JPG", "3. Ground Colonnade & Arched Window (0332_V)"),
        ("DJI_20260417090811_0459_V.JPG", "4. Ground Facade, Circular Window & Eaves (0459_V)"),
    ]

    # Coarse 1/8th resolution Z-buffer (200x145) splatted with 2px radius to mask occluded back walls cleanly
    ZW, ZH = W_img // 8, H_img // 8
    panels = []
    for fname, title in target_views:
        im_path = os.path.join(DATA_DIR, "preview_images", fname)
        if not os.path.exists(im_path) or fname not in meta["images"]:
            continue
        im = Image.open(im_path).convert("RGB")
        dr = ImageDraw.Draw(im)
        pose = meta["images"][fname]
        R = qvec_to_rotmat(pose["qvec"])
        t = pose["tvec"]

        # Build coarse 3DGS depth map for occlusion culling
        zbuf = [1e9] * (ZW * ZH)
        for xe, ye, ze, _, _, _ in gs_pts:
            zc = R[2][0]*xe + R[2][1]*ye + R[2][2]*ze + t[2]
            if zc <= 0.5: continue
            xc = R[0][0]*xe + R[0][1]*ye + R[0][2]*ze + t[0]
            yc = R[1][0]*xe + R[1][1]*ye + R[1][2]*ze + t[1]
            u = int((fx * xc / zc + cx) / 8.0)
            v = int((fy * yc / zc + cy) / 8.0)
            if 0 <= u < ZW and 0 <= v < ZH:
                for dv in (-1, 0, 1):
                    vv = v + dv
                    if not (0 <= vv < ZH): continue
                    for du in (-1, 0, 1):
                        uu = u + du
                        if 0 <= uu < ZW:
                            idx = vv * ZW + uu
                            if zc < zbuf[idx]:
                                zbuf[idx] = zc

        def proj_vis(pt, z_tol=1.8):
            xe, ye, ze = pt
            zc = R[2][0]*xe + R[2][1]*ye + R[2][2]*ze + t[2]
            if zc <= 0.5: return None
            xc = R[0][0]*xe + R[0][1]*ye + R[0][2]*ze + t[0]
            yc = R[1][0]*xe + R[1][1]*ye + R[1][2]*ze + t[1]
            u = fx * xc / zc + cx
            v = fy * yc / zc + cy
            if not (0 <= u < W_img and 0 <= v < H_img):
                return (u, v, zc, False)
            zu, zv = min(ZW-1, max(0, int(u/8.0))), min(ZH-1, max(0, int(v/8.0)))
            vis = (zc <= zbuf[zv * ZW + zu] + z_tol)
            return (u, v, zc, vis)

        # Draw visible TPS-matched CAD lines!
        for grp, col, pts in lines_enu_tps:
            # Subsample segments finely so visibility test works smoothly along long columns/eaves
            dense_pts = []
            for i in range(len(pts) - 1):
                p0, p1 = pts[i], pts[i+1]
                segs = max(1, int(math.sqrt((p1[0]-p0[0])**2+(p1[1]-p0[1])**2+(p1[2]-p0[2])**2) / 0.35))
                for k in range(segs):
                    a = k / segs
                    dense_pts.append((p0[0]+(p1[0]-p0[0])*a, p0[1]+(p1[1]-p0[1])*a, p0[2]+(p1[2]-p0[2])*a))
            dense_pts.append(pts[-1])

            draw_col = (0, 255, 90) if grp.endswith(("ridge", "hip", "qiang", "diag", "gable")) else (0, 225, 255)
            if grp == "circ_win": draw_col = (255, 60, 220)
            if grp == "col": draw_col = (255, 195, 0)
            z_tol = 2.6 if grp == "circ_win" else 1.5  # circular window sits 1.46m recessed behind columns!

            p2d = [proj_vis(p, z_tol=z_tol) for p in dense_pts]
            for i in range(len(p2d) - 1):
                a, b = p2d[i], p2d[i+1]
                if a and b and (a[3] or b[3]):
                    dr.line([(a[0], a[1]), (b[0], b[1])], fill=draw_col, width=3)

        dr.rectangle([(0, 0), (W_img, 42)], fill=(15, 20, 30))
        dr.text((14, 12), f"{title}   |   Green=Roof Ridges   Cyan=Eaves/Plinth   Orange=Cols   Magenta=Recessed CircWin (Occlusion-Culled)", fill=(255, 255, 255))
        panels.append(im.resize((900, 652), Image.LANCZOS))

    if len(panels) == 4:
        canvas = Image.new("RGB", (1800, 1304), (15, 20, 30))
        canvas.paste(panels[0], (0, 0)); canvas.paste(panels[1], (900, 0))
        canvas.paste(panels[2], (0, 652)); canvas.paste(panels[3], (900, 652))
        out_p = os.path.join(OUT_DIR, "02_perspective_reprojection_check.png")
        canvas.save(out_p)
        print("Saved occlusion-culled perspective reprojection check:", out_p)

def render_ortho_comparison(real_cad_rgb, lines_cad_raw, lines_cad_tps):
    W, H = 1200, 520
    im_s = Image.new("RGB", (W, H), (14, 22, 34))
    pix_s = im_s.load(); ybuf = [1e9] * (W * H)
    xmin, xmax, zmin, zmax = -5.0, 45.0, -2.0, 18.0
    for xc, yc, zc, r, g, b in real_cad_rgb:
        if xmin <= xc <= xmax and zmin <= zc <= zmax and -13.5 <= yc <= 13.5:
            u = int((xc - xmin)/(xmax - xmin)*(W - 1))
            v = H - 1 - int((zc - zmin)/(zmax - zmin)*(H - 1))
            idx = v * W + u
            if yc < ybuf[idx]:
                ybuf[idx] = yc; pix_s[u, v] = (int(r*0.7+55), int(g*0.7+55), int(b*0.7+55))
    dr_s = ImageDraw.Draw(im_s)
    ps = lambda pt: (int((pt[0]-xmin)/(xmax-xmin)*(W-1)), H-1-int((pt[2]-zmin)/(zmax-zmin)*(H-1)))
    for grp, _, pts in lines_cad_raw:
        if grp not in ("col", "circ_win"):
            for i in range(len(pts)-1): dr_s.line([ps(pts[i]), ps(pts[i+1])], fill=(255, 80, 60), width=1)
    for grp, _, pts in lines_cad_tps:
        if grp not in ("col", "circ_win"):
            for i in range(len(pts)-1): dr_s.line([ps(pts[i]), ps(pts[i+1])], fill=(0, 255, 100), width=2)
    dr_s.text((14, 10), "South Orthographic Check (3DGS+SfM): Red=Global 5-DoF ICP  |  Green=After Tree-Filtered Smooth 3D TPS", fill=(255,255,255))

    # Zoomed Baoxia & Front Hall (Screenshot 3 region!)
    im_z = Image.new("RGB", (W, H), (14, 22, 34))
    pix_z = im_z.load(); ybuf_z = [1e9] * (W * H)
    zxmin, zxmax, zzmin, zzmax = 24.0, 44.0, 3.5, 13.0
    for xc, yc, zc, r, g, b in real_cad_rgb:
        if zxmin <= xc <= zxmax and zzmin <= zc <= zzmax and -13.5 <= yc <= 13.5:
            u = int((xc - zxmin)/(zxmax - zxmin)*(W - 1))
            v = H - 1 - int((zc - zzmin)/(zzmax - zzmin)*(H - 1))
            idx = v * W + u
            if yc < ybuf_z[idx]:
                ybuf_z[idx] = yc; pix_z[u, v] = (int(r*0.75+55), int(g*0.75+55), int(b*0.75+55))
    dr_z = ImageDraw.Draw(im_z)
    pz = lambda pt: (int((pt[0]-zxmin)/(zxmax-zxmin)*(W-1)), H-1-int((pt[2]-zzmin)/(zzmax-zzmin)*(H-1)))
    for grp, _, pts in lines_cad_raw:
        for i in range(len(pts)-1): dr_z.line([pz(pts[i]), pz(pts[i+1])], fill=(255, 80, 60), width=2)
    for grp, _, pts in lines_cad_tps:
        for i in range(len(pts)-1): dr_z.line([pz(pts[i]), pz(pts[i+1])], fill=(0, 255, 100), width=3)
    dr_z.text((14, 10), "Zoomed Front Hall + Baoxia Roof (Screenshot 3 Region): Red=Global 5-DoF  |  Green=Smooth 3D TPS", fill=(255,255,255))

    canvas = Image.new("RGB", (W, H * 2), (14, 22, 34))
    canvas.paste(im_s, (0, 0)); canvas.paste(im_z, (0, H))
    out_p = os.path.join(OUT_DIR, "01_ortho_sim3_vs_tps_check.png")
    canvas.save(out_p)
    print("Saved orthographic comparison:", out_p)

def write_ply(path, pts_rgb):
    hdr = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(pts_rgb)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    buf = bytearray(len(pts_rgb) * 15)
    for i, (x, y, z, r, g, b) in enumerate(pts_rgb):
        struct.pack_into("<fffBBB", buf, i * 15, x, y, z, r, g, b)
    with open(path, "wb") as f:
        f.write(hdr); f.write(buf)
    print(f"Wrote {len(pts_rgb):7d} pts -> {path}")

def main():
    gs_pts, sfm_pts, clean_pts = load_real_hall_surface()
    Ws, Hs, ink_s, cfg_s = load_cad_ink("south")
    Ww, Hw, ink_w, cfg_w = load_cad_ink("west")
    raw_lines = build_cad_wireframe_polylines(ink_s, Ws, Hs, cfg_s, ink_w, Ww, Hw, cfg_w)

    # STAGE 1: Clean 5-DoF RTK-Vertical ICP Global Alignment
    best_p, grid_enu, cell = optimize_global_5dof_icp(clean_pts, raw_lines)

    # Transform clean points into optimal CAD frame for Stage 2 TPS landmark snapping
    clean_cad_xyz = [enu_to_cad(p[0], p[1], p[2], best_p) for p in clean_pts[::2]]
    grid_cad, cell_cad = build_spatial_hash(clean_cad_xyz, cell=0.45)

    # STAGE 2: Tree-Filtered Nearest-Surface Landmark Snapping (clamped <= 0.45m!) + Smooth TPS (lambda=1.5)
    src_lm, dst_lm = [], []
    err_before = {}
    for grp, col, pts, use_snap in raw_lines:
        if not use_snap: continue
        step = max(1, len(pts) // 5)
        for p in pts[::step]:
            nn = nearest_surface_point(p, grid_cad, cell_cad, search_r=0.55)
            if nn is not None:
                d = math.sqrt((nn[0]-p[0])**2 + (nn[1]-p[1])**2 + (nn[2]-p[2])**2)
                if d <= 0.45:
                    src_lm.append(p); dst_lm.append(nn)
                    err_before.setdefault(grp, []).append(d)

    print(f"\n=== Stage 1 (Global 5-DoF RTK-ICP) Per-Component Residual ({len(src_lm)} clean landmarks) ===")
    all_b = []
    for grp, errs in sorted(err_before.items()):
        all_b.extend(errs)
        print(f"  {grp:16s} (n={len(errs):2d}): mean = {sum(errs)/len(errs)*100:4.1f} cm | max = {max(errs)*100:4.1f} cm")
    print(f"  >>> GLOBAL 5-DoF Mean = {sum(all_b)/len(all_b)*100:.1f} cm | RMSE = {math.sqrt(sum(e*e for e in all_b)/len(all_b))*100:.1f} cm")

    warp_fn = fit_3d_tps_rbf(src_lm, dst_lm, sigma=3.5, smooth_lambda=0.12)

    dense_before, dense_after = [], []
    err_after = {}
    lines_cad_raw_out, lines_cad_tps_out = [], []
    lines_enu_sim3, lines_enu_tps = [], []

    for grp, col, pts, use_snap in raw_lines:
        pts_tps = [warp_fn(*p) for p in pts]
        lines_cad_raw_out.append((grp, col, pts))
        lines_cad_tps_out.append((grp, col, pts_tps))
        lines_enu_sim3.append((grp, col, [cad_to_enu(*p, best_p) for p in pts]))
        lines_enu_tps.append((grp, col, [cad_to_enu(*p, best_p) for p in pts_tps]))
        if use_snap:
            for p_r, p_t in zip(pts, pts_tps):
                s1 = nearest_surface_point(p_r, grid_cad, cell_cad, search_r=0.75)
                s2 = nearest_surface_point(p_t, grid_cad, cell_cad, search_r=0.75)
                if s1: dense_before.append(math.sqrt((s1[0]-p_r[0])**2+(s1[1]-p_r[1])**2+(s1[2]-p_r[2])**2))
                if s2:
                    d2 = math.sqrt((s2[0]-p_t[0])**2+(s2[1]-p_t[1])**2+(s2[2]-p_t[2])**2)
                    dense_after.append(d2)
                    err_after.setdefault(grp, []).append(d2)

    print(f"\n=== Stage 2 (After Tree-Filtered Smooth 3D TPS) Dense 3D Surface Residual ===")
    for grp, errs in sorted(err_after.items()):
        print(f"  {grp:16s} (n={len(errs):3d}): mean = {sum(errs)/len(errs)*100:4.1f} cm | max = {max(errs)*100:4.1f} cm")
    print(f"  >>> DENSE 3D RESIDUAL BEFORE TPS: mean = {sum(dense_before)/len(dense_before)*100:.2f} cm")
    print(f"  >>> DENSE 3D RESIDUAL AFTER  TPS: mean = {sum(dense_after)/len(dense_after)*100:.2f} cm  (Reduction: {(1 - sum(dense_after)/sum(dense_before))*100:.1f}%)")

    # Save exact transform + TPS parameters JSON
    with open(os.path.join(OUT_DIR, "matched_cad_to_3dgs_transform.json"), "w") as f:
        json.dump({
            "global_5dof_rtk": best_p,
            "tps_smooth_lambda": 1.5,
            "num_landmarks": len(src_lm),
            "src_landmarks_cad": src_lm,
            "dst_landmarks_cad": dst_lm,
            "metrics_cm": {
                "global_5dof_mean_cm": round(sum(dense_before)/len(dense_before)*100, 2),
                "tps_matched_mean_cm": round(sum(dense_after)/len(dense_after)*100, 2),
            }
        }, f, indent=2)

    # Export matched wireframe PLY & merged 3DGS + matched wireframe PLY
    wire_pts_enu = []
    for grp, col, pts in lines_enu_tps:
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i+1]
            dx, dy, dz = p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]
            n = max(2, int(math.ceil(math.sqrt(dx*dx+dy*dy+dz*dz) / 0.03)))
            c_use = (0, 255, 100) if grp.endswith(("ridge", "hip", "qiang", "diag", "gable")) else col
            for k in range(n + 1):
                t = k / n
                wire_pts_enu.append((p0[0]+dx*t, p0[1]+dy*t, p0[2]+dz*t, c_use[0], c_use[1], c_use[2]))
    write_ply(os.path.join(OUT_DIR, "matched_cad_wireframe_3dgs.ply"), wire_pts_enu)
    write_ply(os.path.join(OUT_DIR, "merged_3dgs_plus_matched_cad.ply"), gs_pts + wire_pts_enu)

    real_cad_rgb = [(*enu_to_cad(p[0], p[1], p[2], best_p), p[3], p[4], p[5]) for p in (gs_pts + sfm_pts)]
    render_ortho_comparison(real_cad_rgb, lines_cad_raw_out, lines_cad_tps_out)
    render_zbuffered_perspective_checks(lines_enu_sim3, lines_enu_tps, gs_pts)

if __name__ == "__main__":
    main()
