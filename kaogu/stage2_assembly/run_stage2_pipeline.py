#!/usr/bin/env python3
"""
Stage 2 — Full Hall 3D Structural Reconstruction & SfM Alignment Pipeline
Runs on GPU server (/root/autodl-tmp/nandasi_cad3d/) using:
  - COLMAP SfM point cloud (/root/autodl-tmp/jn-nandasi-mixgs-dec05/dataset/colmap_1600/sparse/0/points3D.bin)
  - Stage 1 unified 3D component library (17 .obj/.ply models) & 4 HD elevation matches
  - Floorplan 13.13.00.png verified round vs. square column inventory (23 square + 27 round = 50 columns + plinths)
Outputs (in ENU/SfM coordinate frame, unified format):
  - stage2_hall_complete.obj        : Complete metric 3D hall mesh (columns + plinths + roof lines + mounted Stage 1 components)
  - stage2_hall_complete.ply        : Unified dense point cloud (normals + semantic RGB) ready for Stage 3 / 3DGS
  - stage2_manifest.json            : Per-instance 3D pose, bbox, family, role, shape, and SfM verification metrics
  - stage2_sfm_alignment_audit.png  : Multi-view overlay of reconstructed 3D hall vs. real SfM point cloud
  - stage2_columns_plan_audit.png   : Top-down audit showing exact Square (red) vs. Round (blue) columns + plinths
"""

import json
import math
import os
import struct
import sys
import cv2
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# 1. Exact CAD <-> SfM (RTK ENU) Coordinate Calibration
# ---------------------------------------------------------------------------
CAD_TO_ENU = {
    "pivot_x": 8.155,
    "pivot_y": 0.0,
    "tx": -30.65,
    "ty": -6.22,
    "tz": -0.78,
    "yaw": 1.45,
    "scale": 1.000,
}

# HD Elevation pixel-to-CAD calibration (47.4 px/m unified lossless PNGs)
ELEV_HD_CAL = {
    "east":  {"w": 1852, "h": 1232, "u0": 512.25*(1852/1024), "sh": 26.184*(1852/1024), "v0": 475.0*(1232/681), "sv": 26.036*(1232/681), "axis": "Y", "sign":  1.0},
    "west":  {"w": 1852, "h": 1236, "u0": 507.00*(1852/1024), "sh": 26.157*(1852/1024), "v0": 499.0*(1236/683), "sv": 26.095*(1236/683), "axis": "Y", "sign": -1.0},
    "south": {"w": 2848, "h": 1230, "u0": 173.50*(2848/1024), "sh": 17.075*(2848/1024), "v0": 327.0*(1230/443), "sv": 16.988*(1230/443), "axis": "X", "sign":  1.0},
    "north": {"w": 2842, "h": 1230, "u0": 852.50*(2842/1024), "sh": 17.075*(2842/1024), "v0": 332.0*(1230/443), "sv": 16.988*(1230/443), "axis": "X", "sign": -1.0},
}

HALL_ENU_BBOX = (-46.0, 10.0, -20.0, 8.0, -3.0, 18.5)


def cad_to_enu(pts_cad, tf=CAD_TO_ENU):
    rad = math.radians(tf["yaw"])
    c, s = math.cos(rad), math.sin(rad)
    dx = pts_cad[:, 0] - tf["pivot_x"]
    dy = pts_cad[:, 1] - tf["pivot_y"]
    xe = tf["scale"] * (dx * c - dy * s) + tf["tx"]
    ye = tf["scale"] * (dx * s + dy * c) + tf["ty"]
    ze = tf["scale"] * pts_cad[:, 2] + tf["tz"]
    return np.stack([xe, ye, ze], axis=1).astype(np.float64)


def enu_to_cad(pts_enu, tf=CAD_TO_ENU):
    rad = -math.radians(tf["yaw"])
    c, s = math.cos(rad), math.sin(rad)
    dx = (pts_enu[:, 0] - tf["tx"]) / tf["scale"]
    dy = (pts_enu[:, 1] - tf["ty"]) / tf["scale"]
    xc = dx * c - dy * s + tf["pivot_x"]
    yc = dx * s + dy * c + tf["pivot_y"]
    zc = (pts_enu[:, 2] - tf["tz"]) / tf["scale"]
    return np.stack([xc, yc, zc], axis=1).astype(np.float64)


def load_colmap_points3d_bin(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        pts = np.empty((n, 3), dtype=np.float32)
        rgb = np.empty((n, 3), dtype=np.uint8)
        for i in range(n):
            f.read(8)
            pts[i] = struct.unpack("<3d", f.read(24))
            rgb[i] = struct.unpack("<3B", f.read(3))
            f.read(8)
            tlen = struct.unpack("<Q", f.read(8))[0]
            f.seek(tlen * 8, 1)
    # Filter to Hall ENU bbox & remove green foliage
    x0, x1, y0, y1, z0, z1 = HALL_ENU_BBOX
    m = (pts[:,0]>=x0)&(pts[:,0]<=x1)&(pts[:,1]>=y0)&(pts[:,1]<=y1)&(pts[:,2]>=z0)&(pts[:,2]<=z1)
    pts, rgb = pts[m], rgb[m]
    r, g, b = rgb[:,0].astype(np.int16), rgb[:,1].astype(np.int16), rgb[:,2].astype(np.int16)
    foliage = (g > r + 12) & (g > b + 8) & (g > 55)
    return pts[~foliage], rgb[~foliage]


# ---------------------------------------------------------------------------
# 2. Scene Mesh & Point Cloud Accumulator (in CAD space -> transformed to ENU)
# ---------------------------------------------------------------------------
class SceneAssembler:
    def __init__(self):
        self.verts = []       # list of np.ndarray (N, 3) in CAD meters
        self.faces = []       # list of (idx_array (M,3), group_name)
        self.pts_cloud = []   # list of np.ndarray (K, 3) in CAD meters
        self.pts_norm = []    # list of np.ndarray (K, 3)
        self.pts_rgb = []     # list of np.ndarray (K, 3) uint8
        self.v_offset = 0
        self.instances = []

    def add_mesh_and_cloud(self, verts_cad, faces_local, group_name, rgb_color, n_sample=1500, meta=None):
        v = np.asarray(verts_cad, dtype=np.float64)
        f = np.asarray(faces_local, dtype=np.int32)
        if len(v) == 0 or len(f) == 0:
            return
        self.verts.append(v)
        self.faces.append((f + self.v_offset, group_name))
        self.v_offset += len(v)

        # Area-weighted dense point sampling
        v0, v1, v2 = v[f[:,0]], v[f[:,1]], v[f[:,2]]
        cross = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(cross, axis=1)
        norms = cross / (np.linalg.norm(cross, axis=1, keepdims=True) + 1e-12)
        probs = areas / (areas.sum() + 1e-12)
        rng = np.random.default_rng(abs(hash(group_name)) % (2**31))
        ch = rng.choice(len(f), size=n_sample, p=probs)
        r1 = np.sqrt(rng.random(n_sample))[:, None]
        r2 = rng.random(n_sample)[:, None]
        pts = (1.0 - r1) * v0[ch] + r1 * (1.0 - r2) * v1[ch] + r1 * r2 * v2[ch]
        cols = np.tile(np.array(rgb_color, dtype=np.uint8), (n_sample, 1))
        self.pts_cloud.append(pts)
        self.pts_norm.append(norms[ch])
        self.pts_rgb.append(cols)
        if meta is not None:
            meta["pts_cad_sample"] = pts[::max(1, n_sample // 400)]
            self.instances.append(meta)

    def add_loaded_obj(self, obj_path, ply_path, transform_fn, group_name, meta=None):
        # Load OBJ vertices & faces
        vs, fs = [], []
        with open(obj_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("v "):
                    p = line.split()
                    vs.append((float(p[1]), float(p[2]), float(p[3])))
                elif line.startswith("f "):
                    p = line.split()[1:]
                    idx = [int(tok.split("/")[0]) - 1 for tok in p]
                    for k in range(1, len(idx) - 1):
                        fs.append((idx[0], idx[k], idx[k+1]))
        v_cad = transform_fn(np.array(vs, dtype=np.float64))
        f_arr = np.array(fs, dtype=np.int32)
        self.verts.append(v_cad)
        self.faces.append((f_arr + self.v_offset, group_name))
        self.v_offset += len(v_cad)

        # Load pre-sampled dense colored PLY point cloud & apply exact same transform
        pts, norms, cols = [], [], []
        with open(ply_path, "r", encoding="utf-8") as f:
            in_hdr = True
            for line in f:
                if in_hdr:
                    if line.strip() == "end_header":
                        in_hdr = False
                    continue
                p = line.split()
                if len(p) >= 9:
                    pts.append((float(p[0]), float(p[1]), float(p[2])))
                    norms.append((float(p[3]), float(p[4]), float(p[5])))
                    cols.append((int(p[6]), int(p[7]), int(p[8])))
        p_cad = transform_fn(np.array(pts, dtype=np.float64))
        # Rotate normals via finite difference
        p_n0 = transform_fn(np.zeros((1, 3)))[0]
        n_cad = transform_fn(np.array(norms, dtype=np.float64)) - p_n0
        n_cad /= (np.linalg.norm(n_cad, axis=1, keepdims=True) + 1e-12)
        c_arr = np.array(cols, dtype=np.uint8)
        self.pts_cloud.append(p_cad)
        self.pts_norm.append(n_cad)
        self.pts_rgb.append(c_arr)
        if meta is not None:
            meta["pts_cad_sample"] = p_cad[::max(1, len(p_cad) // 400)]
            self.instances.append(meta)


# ---------------------------------------------------------------------------
# 3. Geometry Primitives for Square/Round Columns, Plinths & 3D Ridge Lines
# ---------------------------------------------------------------------------
def make_box_mesh(cx, cy, z0, z1, wx, wy, yaw_deg=0.0):
    hw, hd = wx * 0.5, wy * 0.5
    ang = math.radians(yaw_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    corners = [(-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)]
    v = []
    for z in (z0, z1):
        for x, y in corners:
            v.append((cx + x*ca - y*sa, cy + x*sa + y*ca, z))
    f = [
        (0,3,2),(0,2,1), (4,5,6),(4,6,7),
        (0,1,5),(0,5,4), (1,2,6),(1,6,5),
        (2,3,7),(2,7,6), (3,0,4),(3,4,7)
    ]
    return np.array(v), np.array(f)


def make_cyl_mesh(cx, cy, z0, z1, radius, segs=20):
    v = [(cx, cy, z0), (cx, cy, z1)]
    for z in (z0, z1):
        for i in range(segs):
            a = 2 * math.pi * i / segs
            v.append((cx + radius*math.cos(a), cy + radius*math.sin(a), z))
    f = []
    for i in range(segs):
        ni = (i + 1) % segs
        b0, b1 = 2 + i, 2 + ni
        t0, t1 = 2 + segs + i, 2 + segs + ni
        f.append((0, b1, b0))
        f.append((1, t0, t1))
        f.append((b0, b1, t1))
        f.append((b0, t1, t0))
    return np.array(v), np.array(f)


def make_tube_along_polyline(pts_3d, radius=0.09, segs=8):
    """Creates a crisp 3D structural ridge/eave line mesh along a 3D polyline."""
    verts, faces = [], []
    n = len(pts_3d)
    for k in range(n):
        p = pts_3d[k]
        t = pts_3d[min(n-1, k+1)] - pts_3d[max(0, k-1)]
        t = t / (np.linalg.norm(t) + 1e-12)
        up = np.array([0.0, 0.0, 1.0]) if abs(t[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(t, up); u /= (np.linalg.norm(u) + 1e-12)
        w = np.cross(t, u)
        for i in range(segs):
            a = 2 * math.pi * i / segs
            verts.append(p + radius * (math.cos(a) * u + math.sin(a) * w))
    for k in range(n - 1):
        for i in range(segs):
            ni = (i + 1) % segs
            a0, a1 = k*segs + i, k*segs + ni
            b0, b1 = (k+1)*segs + i, (k+1)*segs + ni
            faces.append((a0, a1, b1))
            faces.append((a0, b1, b0))
    return np.array(verts), np.array(faces)


# ---------------------------------------------------------------------------
# 4. Exact Column Inventory (Verified from 13.13.00.png: 23 Square + 27 Round!)
# ---------------------------------------------------------------------------
def build_verified_column_inventory(sfm_cad_pts, sfm_rgb):
    """
    Returns all 50 exterior columns with EXACT verified cross-section shape from floorplan 13.13.00.png:
      - Rear Hall South (QZ01..QZ10): 10 SQUARE columns + white square plinths
      - Rear Hall North (QZ19..QZ28): 10 SQUARE columns + white square plinths
      - Rear Hall West  (QZ11..QZ18): 3 SQUARE (QZ13, QZ14 @10°, QZ15) + 5 ROUND (QZ11,12,16,17,18) + large white square plinths
      - Front Hall South & North:     12 ROUND columns (6 per side) + plinths
      - Baoxia East (Axes 12 & 11):   8 ROUND columns (Φ310 outer + Φ350/370 inner) + 2 corner wall columns = 10 ROUND
    Total: 23 SQUARE + 27 ROUND = 50 columns!
    """
    # Refine South/North/West/East column plane coordinates from real SfM red-lacquer column points!
    r, g, b = sfm_rgb[:,0].astype(int), sfm_rgb[:,1].astype(int), sfm_rgb[:,2].astype(int)
    red_m = (r > g + 22) & (r > b + 22) & (sfm_cad_pts[:,2] > 0.6) & (sfm_cad_pts[:,2] < 3.6)
    red_pts = sfm_cad_pts[red_m]

    def snap_plane(pts_1d, init_val, half_win=0.8):
        sub = pts_1d[np.abs(pts_1d - init_val) < half_win]
        return float(np.median(sub)) if len(sub) > 30 else init_val

    y_south = snap_plane(red_pts[:,1], -10.72, 0.9)
    y_north = snap_plane(red_pts[:,1], +10.72, 0.9)
    x_west  = snap_plane(red_pts[:,0], -1.38,  0.9)
    x_baox  = snap_plane(red_pts[:,0], 41.35,  1.2)
    print(f"SfM-snapped column planes (CAD m): Y_south={y_south:.2f}, Y_north={y_north:.2f}, X_west={x_west:.2f}, X_baoxia={x_baox:.2f}")

    cols = []
    # 1. Rear Hall South QZ10..QZ01 (10 SQUARE columns, X from 0.0 to 16.38m)
    rear_xs = [0.00, 1.93, 3.65, 5.26, 7.15, 9.05, 11.05, 12.75, 14.50, 16.28]
    for idx, cx in enumerate(rear_xs):
        cid = f"QZ{10-idx:02d}"
        cols.append({"id": f"col_south_{cid}", "shape": "square", "cx": cx, "cy": y_south,
                     "z0": 0.0, "z1": 4.45, "size": 0.28, "plinth": 0.52, "yaw": 0.0, "zone": "rear_south"})
    # 2. Rear Hall North QZ19..QZ28 (10 SQUARE columns, mirrored)
    for idx, cx in enumerate(rear_xs):
        cid = f"QZ{19+idx:02d}"
        cols.append({"id": f"col_north_{cid}", "shape": "square", "cx": cx, "cy": y_north,
                     "z0": 0.0, "z1": 4.45, "size": 0.28, "plinth": 0.52, "yaw": 0.0, "zone": "rear_north"})
    # 3. Rear Hall West QZ11..QZ18 (8 symmetric columns verified from fp_west_band.png + SfM peaks!)
    #    Note: fixes previous 1.06~1.39m chain shift that let QZ12/QZ13 steal QZ13/QZ14's peaks!
    west_spec = [
        ("QZ11", y_south, "round",  0.34, 0.72,  0.0),
        ("QZ12", -7.98,   "round",  0.34, 0.72,  0.0),
        ("QZ13", -4.90,   "square", 0.34, 0.72,  0.0),
        ("QZ14", -1.75,   "square", 0.34, 0.72, 10.0),  # Slight twist clearly visible in fp_west_band.png!
        ("QZ15",  1.50,   "square", 0.34, 0.72,  0.0),
        ("QZ16",  4.77,   "round",  0.34, 0.72,  0.0),
        ("QZ17",  7.98,   "round",  0.34, 0.72,  0.0),
        ("QZ18", y_north, "round",  0.34, 0.72,  0.0),
    ]
    for qid, cy, shp, sz, pl, yw in west_spec:
        cols.append({"id": f"col_west_{qid}", "shape": shp, "cx": x_west, "cy": cy,
                     "z0": 0.0, "z1": 4.56, "size": sz, "plinth": pl, "yaw": yw, "zone": "rear_west"})
    # 4. Front Hall South & North (6 exterior corridor ROUND columns from final_south.png sub-bays + SfM peaks!)
    #    Fixes previous mix-up with interior structural axes [19.59, 23.00, 25.45, 29.25, 30.65, 34.04] (0.35~0.96m err)
    front_xs = [19.70, 22.32, 24.95, 28.96, 31.52, 34.24]
    for side, cy in (("south", y_south), ("north", y_north)):
        for i, cx in enumerate(front_xs):
            pl = 0.62 if i in (0, 4, 5) else 0.44
            cols.append({"id": f"col_front_{side}_{i+1:02d}", "shape": "round", "cx": cx, "cy": cy,
                         "z0": 0.0, "z1": 4.65, "size": 0.32, "plinth": pl, "yaw": 0.0, "zone": f"front_{side}"})
    # 5. Baoxia East (Axis 12 outer 6 columns + Axis 11 inner 4 columns, all ROUND Φ310/350/370)
    baox_ys_outer = [-9.29, -6.09, -2.24, 2.24, 6.07, 9.27]
    for i, cy in enumerate(baox_ys_outer):
        cols.append({"id": f"col_baoxia_e12_{i+1:02d}", "shape": "round", "cx": x_baox, "cy": cy,
                     "z0": 0.0, "z1": 3.99, "size": 0.31, "plinth": 0.56, "yaw": 0.0, "zone": "baoxia_east"})
    for i, (cy, d) in enumerate([(-6.09, 0.35), (-2.24, 0.37), (2.24, 0.37), (6.07, 0.35)]):
        cols.append({"id": f"col_baoxia_e11_{i+1:02d}", "shape": "round", "cx": x_baox - 1.36, "cy": cy,
                     "z0": 0.0, "z1": 3.99, "size": d, "plinth": 0.56, "yaw": 0.0, "zone": "baoxia_east_inner"})
    planes = {"y_south": y_south, "y_north": y_north, "x_west": x_west, "x_baox": x_baox}
    return cols, planes


# ---------------------------------------------------------------------------
# 5. Roof Structural Lines (SfM-Fitted Real Juezhe Curvature — ZERO Floating!)
# ---------------------------------------------------------------------------
def fit_roof_polyline_to_sfm(pts_cad_init, sfm_cad_pts, search_r=0.9):
    """Snaps each roof ridge/eave vertex Z to the upper envelope (85th percentile) of nearby real SfM roof points."""
    tree_xy = cKDTree(sfm_cad_pts[:, :2])
    fitted = pts_cad_init.copy()
    for i, p in enumerate(pts_cad_init):
        idxs = tree_xy.query_ball_point(p[:2], r=search_r)
        if len(idxs) >= 12:
            zs = sfm_cad_pts[idxs, 2]
            # Keep roof-height points within +-1.8m of CAD nominal Z
            zs_ok = zs[np.abs(zs - p[2]) < 1.8]
            if len(zs_ok) >= 8:
                fitted[i, 2] = float(np.percentile(zs_ok, 85))
    # Smooth Z along polyline to preserve clean architectural Juezhe curve
    if len(fitted) >= 5:
        z_s = fitted[:, 2].copy()
        for k in range(1, len(z_s) - 1):
            z_s[k] = 0.25 * fitted[k-1, 2] + 0.50 * fitted[k, 2] + 0.25 * fitted[k+1, 2]
        fitted[:, 2] = z_s
    return fitted


def build_roof_structure_lines(sfm_cad_pts):
    """Generates all main ridges, sloped hip/gable ridges, and eave lines fitted to SfM roof surface."""
    lines = {}
    # 1. Rear Hall Main Ridge (X = 8.15m, Y in [-3.78, +3.78], Z ~ 15.35m)
    ys = np.linspace(-3.78, 3.78, 15)
    lines["rear_main_ridge"] = fit_roof_polyline_to_sfm(np.column_stack([np.full(15, 8.15), ys, np.full(15, 15.35)]), sfm_cad_pts)
    # 2. Rear Hall 4 Sloped Juezhe Ridges (curved parabola from main ridge ends to 4 corners)
    for sx, x_end in (("west", -2.2), ("east", 18.2)):
        for sy, y_end in (("south", -11.4), ("north", 11.4)):
            t = np.linspace(0, 1, 16)
            xs = 8.15 + (x_end - 8.15) * t
            y0 = -3.78 if sy == "south" else 3.78
            ys_r = y0 + (y_end - y0) * (t ** 1.15)
            # Architectural Juezhe concave curve from 15.35 down to 6.35
            zs = 15.35 - 9.0 * (t ** 0.72)
            lines[f"rear_slope_{sx}_{sy}"] = fit_roof_polyline_to_sfm(np.column_stack([xs, ys_r, zs]), sfm_cad_pts)
    # 3. Front Hall Main Ridge (X = 26.8m, Y in [-9.3, +9.3], Z ~ 11.59m)
    ys_f = np.linspace(-9.3, 9.3, 19)
    lines["front_main_ridge"] = fit_roof_polyline_to_sfm(np.column_stack([np.full(19, 26.8), ys_f, np.full(19, 11.59)]), sfm_cad_pts)
    # 4. Front Hall 4 Sloped Ridges (West/East slopes at South & North gables)
    for sy, y_g in (("south", -10.8), ("north", 10.8)):
        for sx, x_end in (("west", 18.8), ("east", 34.8)):
            t = np.linspace(0, 1, 12)
            xs = 26.8 + (x_end - 26.8) * t
            zs = 11.59 - 6.3 * (t ** 0.80)
            lines[f"front_slope_{sx}_{sy}"] = fit_roof_polyline_to_sfm(np.column_stack([xs, np.full(12, y_g), zs]), sfm_cad_pts)
    # 5. Baoxia Main Roll-Top Ridge (X = 39.2m, Y in [-9.3, +9.3], Z ~ 6.93m)
    lines["baoxia_main_ridge"] = fit_roof_polyline_to_sfm(np.column_stack([np.full(19, 39.2), ys_f, np.full(19, 6.93)]), sfm_cad_pts)
    # 6. Four Eave Perimeter Lines
    for sy, y_e in (("south", -11.2), ("north", 11.2)):
        xs_r = np.linspace(-2.0, 18.2, 16)
        lines[f"rear_eave_{sy}"] = fit_roof_polyline_to_sfm(np.column_stack([xs_r, np.full(16, y_e), np.full(16, 6.2)]), sfm_cad_pts)
        xs_f = np.linspace(18.8, 34.8, 14)
        lines[f"front_eave_{sy}"] = fit_roof_polyline_to_sfm(np.column_stack([xs_f, np.full(14, y_e), np.full(14, 5.1)]), sfm_cad_pts)
    lines["baoxia_eave_east"] = fit_roof_polyline_to_sfm(np.column_stack([np.full(19, 41.8), ys_f, np.full(19, 4.7)]), sfm_cad_pts)
    return lines


# ---------------------------------------------------------------------------
# 6. Mount All Stage 1 Matched Components into 3D Hall Space (with 3D Dedup!)
# ---------------------------------------------------------------------------
def _snap_wall_peak(sfm_cad_pts, x_lo, x_hi, y_lo, y_hi, z_lo, z_hi, fallback):
    """Detect dominant vertical brick wall Y_cad plane directly from 3D SfM histogram peak."""
    m = ((sfm_cad_pts[:, 0] >= x_lo) & (sfm_cad_pts[:, 0] <= x_hi) &
         (sfm_cad_pts[:, 1] >= y_lo) & (sfm_cad_pts[:, 1] <= y_hi) &
         (sfm_cad_pts[:, 2] >= z_lo) & (sfm_cad_pts[:, 2] <= z_hi))
    ys = sfm_cad_pts[m, 1]
    if len(ys) < 120:
        return fallback
    bins = np.arange(y_lo, y_hi + 0.08, 0.08)
    h, ed = np.histogram(ys, bins=bins)
    sm = np.convolve(h, [0.25, 0.5, 0.25], mode="same")
    bi = int(np.argmax(sm))
    pk = 0.5 * (ed[bi] + ed[bi + 1])
    sub = ys[np.abs(ys - pk) <= 0.18]
    return float(np.median(sub)) if len(sub) >= 80 else fallback


def mount_stage1_components(assembler, matches_path, models_dir, roof_lines, sfm_cad_pts, col_planes=None):
    with open(matches_path, "r", encoding="utf-8") as f:
        matches = json.load(f)

    # Synced column & wall planes from real 3D SfM (eliminates hardcoded X_BAOX_E=41.35 & Baoxia ±10.72 float!)
    cp = col_planes or {}
    Y_WALL_S = _snap_wall_peak(sfm_cad_pts, 2.0, 32.0, -10.5, -8.5, 1.2, 3.6, -9.65)
    Y_WALL_N = _snap_wall_peak(sfm_cad_pts, 2.0, 32.0,   8.5, 10.5, 1.2, 3.6,  9.65)
    Y_BAOX_WALL_S = _snap_wall_peak(sfm_cad_pts, 35.0, 41.0, -11.4, -8.4, 1.2, 3.4, -9.80)
    Y_BAOX_WALL_N = _snap_wall_peak(sfm_cad_pts, 35.0, 41.0,   8.4, 11.4, 1.2, 3.4,  9.95)
    Y_COL_S  = float(cp.get("y_south", -10.72))
    Y_COL_N  = float(cp.get("y_north",  10.72))
    X_BAOX_E = float(cp.get("x_baox",   40.89))
    print(f"   Synced mounting planes (CAD m): Y_wall=({Y_WALL_S:.2f},{Y_WALL_N:.2f}), "
          f"Y_baox_wall=({Y_BAOX_WALL_S:.2f},{Y_BAOX_WALL_N:.2f}), Y_col=({Y_COL_S:.2f},{Y_COL_N:.2f}), X_baox={X_BAOX_E:.2f}")

    # Single uniform elevation-to-ENU vertical datum offset (replaces ~0.10~0.22m systematic template-bottom bias
    # without lifting ground column plinths at z_enu=-0.78m; Stage 3 row consensus refines per-row residual).
    ELEV_DG_Z_OFFSET_M = 0.14

    placed_centers = []  # for 3D deduplication across adjacent elevations (e.g. corner brackets & main ridge)
    mounted_count = 0

    for ename in ("east", "south", "north", "west"):
        cal = ELEV_HD_CAL[ename]
        for idx, d in enumerate(matches.get(ename, [])):
            cid = d["cid"]
            x0, y0, x1, y1 = d["bbox"]
            uc = 0.5 * (x0 + x1)
            vb = y1  # bottom pixel -> Z_base in CAD!
            h_cad = ((uc - cal["u0"]) / cal["sh"]) * cal["sign"]
            z_cad = (cal["v0"] - vb) / cal["sv"]
            flip = bool(d.get("flip", False))

            if cid in ("SJ-30", "SJ-31", "SJ-32", "SJ-33", "SJ-34", "SJ-35"):
                z_cad += ELEV_DG_Z_OFFSET_M

            # Determine 3D anchor (cx, cy, z0) & facing yaw
            if ename in ("south", "north"):
                cx = h_cad
                yaw_deg = 0.0 if ename == "south" else 180.0
                if cid in ("SJ-23", "SJ-24", "SJ-25", "SJ-26", "SJ-27", "SJ-28"):
                    # _snap_wall_peak detects the EXTERIOR brick face of the 720mm wall; offset midplane inward by 0.32m
                    # so outer arch faces sit flush with the brick wall instead of poking 36cm into the corridor!
                    cy = (Y_WALL_S + 0.32) if ename == "south" else (Y_WALL_N - 0.32)
                elif cid == "SJ-39":
                    # Official 2018 SJ-39 depth=1.16m (back wall at y_local=+0.58m): mount back flush to brick wall!
                    cy = (Y_WALL_S - 0.58) if ename == "south" else (Y_WALL_N + 0.58)
                elif cid in ("SJ-30", "SJ-31", "SJ-32"):
                    # Baoxia side-eave brackets sit on narrower Baoxia brick side walls (NOT Front Hall ±10.72!)
                    cy = Y_BAOX_WALL_S if ename == "south" else Y_BAOX_WALL_N
                    if cid == "SJ-32":
                        cx = X_BAOX_E
                else:
                    # Front Hall Dougong brackets sit on exterior column/eave line
                    cy = Y_COL_S if ename == "south" else Y_COL_N
            else:
                # East or West elevation (h_cad is Y!)
                cy = h_cad
                yaw_deg = 90.0 if ename == "east" else -90.0
                if cid == "SJ-37":
                    cx = 8.15
                    z_cad = float(np.median(roof_lines["rear_main_ridge"][:, 2])) - 0.10
                elif cid == "SJ-36":
                    cx = 26.80
                    z_cad = float(np.median(roof_lines["front_main_ridge"][:, 2])) - 0.05
                else:
                    cx = X_BAOX_E
                    if cid == "SJ-32":
                        # Outer Baoxia corner bracket sits at exact intersection with N/S brick gable wall!
                        cy = Y_BAOX_WALL_N if cy >= 0.0 else Y_BAOX_WALL_S

            # 3D Deduplication ONLY across DIFFERENT elevations (prevents duplicate SJ-37 from East+West
            # or duplicate corner SJ-32 from East+South/North, without merging adjacent same-facade brackets!)
            anchor = np.array([cx, cy, z_cad])
            if any(c_prev == cid and e_prev != ename and np.linalg.norm(anchor - p_prev) < 1.4
                   for c_prev, e_prev, p_prev in placed_centers):
                continue
            placed_centers.append((cid, ename, anchor))

            obj_p = os.path.join(models_dir, cid, f"{cid}.obj")
            ply_p = os.path.join(models_dir, cid, f"{cid}.ply")
            if not os.path.exists(obj_p):
                continue

            # Build rigid transform (+ optional mirror X for right-hand corners/Chiwen)
            rad = math.radians(yaw_deg)
            ca, sa = math.cos(rad), math.sin(rad)
            def tf_fn(pts_local, ca=ca, sa=sa, cx=cx, cy=cy, z_cad=z_cad, flip=flip):
                p = pts_local.copy()
                if flip:
                    p[:, 0] = -p[:, 0]
                x = p[:, 0] * ca - p[:, 1] * sa + cx
                y = p[:, 0] * sa + p[:, 1] * ca + cy
                z = p[:, 2] + z_cad
                return np.stack([x, y, z], axis=1)

            inst_id = f"{cid}_{ename}_{idx:02d}"
            assembler.add_loaded_obj(obj_p, ply_p, tf_fn, inst_id, meta={
                "id": inst_id, "cid": cid, "source_elev": ename, "flip": flip,
                "anchor_cad_m": [round(cx, 3), round(cy, 3), round(z_cad, 3)],
                "yaw_deg": yaw_deg, "match_score": d.get("score", 0.0)
            })
            mounted_count += 1

    # Also mount multi-view roof ornaments SJ-38 along the 4 Rear Hall & 4 Front Hall SfM-fitted sloped ridges!
    obj_38 = os.path.join(models_dir, "SJ-38", "SJ-38.obj")
    ply_38 = os.path.join(models_dir, "SJ-38", "SJ-38.ply")
    if os.path.exists(obj_38):
        for rname, rpts in roof_lines.items():
            if "slope" not in rname:
                continue
            # Place ChuiShou at 75% down each sloped ridge, tilted strictly tangent to the real SfM roof slope!
            idx_t = int(len(rpts) * 0.72)
            p_anc = rpts[idx_t]
            tang = rpts[min(len(rpts)-1, idx_t+1)] - rpts[max(0, idx_t-1)]
            tang /= (np.linalg.norm(tang) + 1e-12)
            yaw_r = math.atan2(tang[1], tang[0])
            pitch_r = math.asin(np.clip(-tang[2], -0.8, 0.8))
            cy_r, sy_r = math.cos(yaw_r), math.sin(yaw_r)
            cp_r, sp_r = math.cos(pitch_r), math.sin(pitch_r)
            def tf_slope(pts_local, cy_r=cy_r, sy_r=sy_r, cp_r=cp_r, sp_r=sp_r, p_anc=p_anc):
                # Rotate around Y by pitch, then around Z by yaw
                x1 = pts_local[:,0]*cp_r + pts_local[:,2]*sp_r
                y1 = pts_local[:,1]
                z1 = -pts_local[:,0]*sp_r + pts_local[:,2]*cp_r
                x2 = x1*cy_r - y1*sy_r + p_anc[0]
                y2 = x1*sy_r + y1*cy_r + p_anc[1]
                z2 = z1 + p_anc[2]
                return np.stack([x2, y2, z2], axis=1)
            inst_id = f"SJ-38_{rname}"
            assembler.add_loaded_obj(obj_38, ply_38, tf_slope, inst_id, meta={
                "id": inst_id, "cid": "SJ-38", "source_elev": "multi_view_ridge",
                "anchor_cad_m": [round(float(v), 3) for v in p_anc],
                "yaw_deg": round(math.degrees(yaw_r), 1), "pitch_deg": round(math.degrees(pitch_r), 1)
            })
            mounted_count += 1
    return mounted_count


# ---------------------------------------------------------------------------
# 7. Multi-View Visual Audits (3D Hall vs Real SfM Point Cloud + Column Plan)
# ---------------------------------------------------------------------------
def render_sfm_alignment_audit(hall_cad_pts, hall_rgb, sfm_cad_pts, out_path):
    """4-panel orthographic overlay: Top (XY), South (XZ), East (YZ), Isometric — Gray=SfM, Color=Reconstructed 3D."""
    pw, ph = 720, 440
    grid = Image.new("RGB", (pw * 2, ph * 2), (255, 255, 255))

    views = [
        ("Top Plan Overlay (XY) — Gray: SfM, Color: Stage 2 3D",
         lambda p: (p[:,0], p[:,1])),
        ("South Elevation Overlay (XZ) — Roof Ridges + Columns + Details",
         lambda p: (p[:,0], p[:,2])),
        ("East Elevation Overlay (YZ) — Baoxia + Rear Ridge + Columns",
         lambda p: (p[:,1], p[:,2])),
        ("3D Isometric Overlay (SfM + Stage 2 Full Assembly)",
         lambda p: (0.78*p[:,0] - 0.62*p[:,1], 0.35*p[:,0] + 0.42*p[:,1] + 0.84*p[:,2])),
    ]
    # Subsample for crisp fast plotting
    sfm_sub = sfm_cad_pts[::max(1, len(sfm_cad_pts) // 80000)]
    h_step = max(1, len(hall_cad_pts) // 160000)
    h_sub, c_sub = hall_cad_pts[::h_step], hall_rgb[::h_step]

    for vi, (title, proj) in enumerate(views):
        su, sv = proj(sfm_sub)
        hu, hv = proj(h_sub)
        umin, umax = float(hu.min()) - 2.0, float(hu.max()) + 2.0
        vmin, vmax = float(hv.min()) - 1.5, float(hv.max()) + 1.5
        sc = min((pw - 30) / max(1e-3, umax - umin), (ph - 55) / max(1e-3, vmax - vmin))
        ox = (pw - (umax - umin) * sc) * 0.5
        oy = 36 + (ph - 44 - (vmax - vmin) * sc) * 0.5

        canvas = np.full((ph, pw, 3), 252, dtype=np.uint8)
        # Draw SfM background points in light slate-gray
        sx = np.round(ox + (su - umin) * sc).astype(int)
        sy = np.round(ph - oy - (sv - vmin) * sc + 26).astype(int)
        ok = (sx >= 0) & (sx < pw) & (sy >= 30) & (sy < ph)
        canvas[sy[ok], sx[ok]] = (185, 192, 202)

        # Draw Stage 2 reconstructed 3D components in vivid semantic RGB
        hx = np.round(ox + (hu - umin) * sc).astype(int)
        hy = np.round(ph - oy - (hv - vmin) * sc + 26).astype(int)
        hok = (hx >= 0) & (hx < pw) & (hy >= 30) & (hy < ph)
        canvas[hy[hok], hx[hok]] = c_sub[hok]

        im = Image.fromarray(canvas)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, pw, 28], fill=(238, 242, 248))
        d.text((10, 8), title, fill=(20, 25, 35))
        grid.paste(im, ((vi % 2) * pw, (vi // 2) * ph))
    grid.save(out_path)


def render_columns_plan_audit(cols, out_path):
    """Top-down schematic verifying all 50 columns: RED SQUARE = Square Column, BLUE CIRCLE = Round Column, GRAY = White Plinth."""
    W, H = 1280, 620
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    sc = 24.0
    ox, oy = 110.0, H * 0.52

    n_sq = sum(1 for c in cols if c["shape"] == "square")
    n_rd = sum(1 for c in cols if c["shape"] == "round")
    d.rectangle([0, 0, W, 38], fill=(238, 242, 248))
    d.text((16, 12), f"Stage 2 Verified Column Inventory (from Floorplan 13.13.00.png): {n_sq} SQUARE (Red) + {n_rd} ROUND (Blue) = {len(cols)} Columns (Gray = White Plinth)", fill=(20, 25, 35))

    for c in cols:
        ux = ox + c["cx"] * sc
        uy = oy - c["cy"] * sc
        pr = c["plinth"] * 0.5 * sc
        d.rectangle([ux - pr, uy - pr, ux + pr, uy + pr], fill=(235, 238, 242), outline=(120, 125, 135), width=2)
        sr = c["size"] * 0.5 * sc
        if c["shape"] == "square":
            if abs(c["yaw"]) > 1.0:
                ang = math.radians(c["yaw"])
                ca, sa = math.cos(ang), math.sin(ang)
                pts = [(ux + (x*ca - y*sa), uy - (x*sa + y*ca)) for x, y in [(-sr,-sr),(sr,-sr),(sr,sr),(-sr,sr)]]
                d.polygon(pts, fill=(215, 45, 45), outline=(120, 15, 15))
            else:
                d.rectangle([ux - sr, uy - sr, ux + sr, uy + sr], fill=(215, 45, 45), outline=(120, 15, 15), width=2)
        else:
            d.ellipse([ux - sr, uy - sr, ux + sr, uy + sr], fill=(35, 105, 220), outline=(15, 45, 120), width=2)
        short = c["id"].split("_")[-1]
        d.text((ux - 10, uy + pr + 2), short, fill=(40, 45, 55))
    im.save(out_path)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/nandasi_cad3d"
    sfm_bin = sys.argv[2] if len(sys.argv) > 2 else "/root/autodl-tmp/jn-nandasi-mixgs-dec05/dataset/colmap_1600/sparse/0/points3D.bin"
    out_dir = sys.argv[3] if len(sys.argv) > 3 else os.path.join(root, "stage2_assembly")
    os.makedirs(out_dir, exist_ok=True)

    print("1. Loading COLMAP SfM point cloud & transforming to CAD frame...")
    sfm_enu, sfm_rgb = load_colmap_points3d_bin(sfm_bin)
    sfm_cad = enu_to_cad(sfm_enu)
    print(f"   Loaded {len(sfm_enu)} filtered Hall SfM points.")

    asm = SceneAssembler()

    print("2. Building all 50 verified columns (23 SQUARE + 27 ROUND) + stone plinths...")
    cols, col_planes = build_verified_column_inventory(sfm_cad, sfm_rgb)
    for c in cols:
        # White square stone plinth (台墩 z=0..0.32m)
        vp, fp = make_box_mesh(c["cx"], c["cy"], c["z0"], c["z0"] + 0.32, c["plinth"], c["plinth"], 0.0)
        asm.add_mesh_and_cloud(vp, fp, f"{c['id']}_plinth", (228, 228, 224), n_sample=300)
        # True column shaft (SQUARE prism vs ROUND cylinder)
        if c["shape"] == "square":
            vs, fs = make_box_mesh(c["cx"], c["cy"], c["z0"] + 0.32, c["z1"], c["size"], c["size"], c["yaw"])
            col_rgb = (185, 48, 42)
        else:
            vs, fs = make_cyl_mesh(c["cx"], c["cy"], c["z0"] + 0.32, c["z1"], c["size"] * 0.5, segs=20)
            col_rgb = (165, 58, 48)
        asm.add_mesh_and_cloud(vs, fs, c["id"], col_rgb, n_sample=1200, meta={
            "id": c["id"], "cid": f"column_{c['shape']}", "shape": c["shape"], "zone": c["zone"],
            "anchor_cad_m": [round(c["cx"], 3), round(c["cy"], 3), round(c["z0"], 3)],
            "height_m": round(c["z1"] - c["z0"], 3), "size_m": c["size"], "yaw_deg": c["yaw"]
        })

    print("3. Fitting roof structural lines (ridges + Juezhe slopes + eaves) to real SfM surface...")
    roof_lines = build_roof_structure_lines(sfm_cad)
    for rname, rpts in roof_lines.items():
        vr, fr = make_tube_along_polyline(rpts, radius=0.10, segs=8)
        col_r = (235, 175, 40) if "main_ridge" in rname else ((45, 165, 195) if "slope" in rname else (90, 120, 150))
        asm.add_mesh_and_cloud(vr, fr, f"roofline_{rname}", col_r, n_sample=800, meta={
            "id": f"roofline_{rname}", "cid": "roof_line", "num_ctrl_pts": len(rpts),
            "z_range_cad_m": [round(float(rpts[:,2].min()), 3), round(float(rpts[:,2].max()), 3)]
        })

    print("4. Mounting Stage 1 matched 3D detail components + multi-view sloped ridge ornaments...")
    matches_p = os.path.join(root, "stage1_components/elevation_matches/final_generalized_report.json")
    if not os.path.exists(matches_p):
        matches_p = os.path.join(root, "cad_3view_demo/final_generalized_report.json")
    models_d  = os.path.join(root, "stage1_components/models")
    n_mounted = mount_stage1_components(asm, matches_p, models_d, roof_lines, sfm_cad, col_planes=col_planes)
    print(f"   Mounted {n_mounted} intact 3D detail component instances (3D deduplicated).")

    # 5. Compute SfM verification distance per instance & export unified ENU/SfM .obj + .ply + manifest
    print("5. Verifying every mounted instance against real SfM point cloud & exporting unified ENU assembly...")
    sfm_tree = cKDTree(sfm_cad)
    manifest = []
    dists_all = []
    for inst in asm.instances:
        pts_s = inst.pop("pts_cad_sample")
        dd, _ = sfm_tree.query(pts_s, k=1)
        d_med = float(np.median(dd))
        d_p90 = float(np.percentile(dd, 90))
        inlier_25 = float((dd <= 0.25).mean())
        inst["sfm_median_dist_m"] = round(d_med, 3)
        inst["sfm_p90_dist_m"] = round(d_p90, 3)
        inst["sfm_inlier_25cm"] = round(inlier_25, 3)
        # Also record ENU anchor for Stage 3 direct projection!
        if "anchor_cad_m" in inst:
            anc_enu = cad_to_enu(np.array([inst["anchor_cad_m"]]))[0]
            inst["anchor_enu_m"] = [round(float(v), 4) for v in anc_enu]
        manifest.append(inst)
        dists_all.append(d_med)

    all_v_cad = np.vstack(asm.verts)
    all_v_enu = cad_to_enu(all_v_cad)
    all_p_cad = np.vstack(asm.pts_cloud)
    all_p_enu = cad_to_enu(all_p_cad)
    all_n_cad = np.vstack(asm.pts_norm)
    rad = math.radians(CAD_TO_ENU["yaw"])
    ca, sa = math.cos(rad), math.sin(rad)
    all_n_enu = np.stack([all_n_cad[:,0]*ca - all_n_cad[:,1]*sa, all_n_cad[:,0]*sa + all_n_cad[:,1]*ca, all_n_cad[:,2]], axis=1)
    all_c = np.vstack(asm.pts_rgb)

    # Export unified ENU OBJ
    obj_out = os.path.join(out_dir, "stage2_hall_complete.obj")
    with open(obj_out, "w", encoding="utf-8") as f:
        f.write("# Stage 2 Complete Reconstructed Hall (RTK ENU / SfM coordinate frame, units: meters)\n")
        for x, y, z in all_v_enu:
            f.write(f"v {x:.5f} {y:.5f} {z:.5f}\n")
        for f_arr, gname in asm.faces:
            f.write(f"g {gname}\n")
            for a, b, c in f_arr:
                f.write(f"f {a+1} {b+1} {c+1}\n")

    # Export unified ENU dense PLY point cloud (subsample if huge to ~250k crisp points for fast viewing)
    ply_out = os.path.join(out_dir, "stage2_hall_complete.ply")
    step_p = max(1, len(all_p_enu) // 250000)
    p_s, n_s, c_s = all_p_enu[::step_p], all_n_enu[::step_p], all_c[::step_p]
    with open(ply_out, "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(p_s)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property float nx\nproperty float ny\nproperty float nz\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for i in range(len(p_s)):
            f.write(f"{p_s[i,0]:.5f} {p_s[i,1]:.5f} {p_s[i,2]:.5f} "
                    f"{n_s[i,0]:.4f} {n_s[i,1]:.4f} {n_s[i,2]:.4f} "
                    f"{c_s[i,0]} {c_s[i,1]} {c_s[i,2]}\n")

    # Export manifest JSON
    man_out = os.path.join(out_dir, "stage2_manifest.json")
    summary = {
        "total_instances": len(manifest),
        "columns_total": len(cols),
        "columns_square": sum(1 for c in cols if c["shape"] == "square"),
        "columns_round": sum(1 for c in cols if c["shape"] == "round"),
        "roof_lines": len(roof_lines),
        "mounted_detail_components": n_mounted,
        "overall_median_sfm_dist_m": round(float(np.median(dists_all)), 3),
        "instances": manifest,
    }
    with open(man_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Render audit images
    render_sfm_alignment_audit(all_p_cad, all_c, sfm_cad, os.path.join(out_dir, "stage2_sfm_alignment_audit.png"))
    render_columns_plan_audit(cols, os.path.join(out_dir, "stage2_columns_plan_audit.png"))

    print("\n=== STAGE 2 SUMMARY ===")
    print(f"Total 3D instances : {summary['total_instances']} ({summary['columns_square']} sq + {summary['columns_round']} rd cols, {summary['roof_lines']} roof lines, {summary['mounted_detail_components']} mounted Stage 1 details)")
    print(f"Overall median dist to real SfM: {summary['overall_median_sfm_dist_m']:.3f} m")
    print(f"Exported: {obj_out} ({os.path.getsize(obj_out)/1e6:.1f} MB), {ply_out} ({len(p_s)} pts)")


if __name__ == "__main__":
    main()
