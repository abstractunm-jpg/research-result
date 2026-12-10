#!/usr/bin/env python3
"""
Local CPU Sample Photo Matching & Visual Overlay Audit (ZERO GPU / ZERO SAM needed).

1. Runs rebuilt Stage 2 comparison (OLD stage2_manifest vs NEW fixed Stage 2 assembly)
   against the real 344,794-point local ENU COLMAP SfM.
2. Tests real 2D original-photo matching + bounded scaling on 10 representative components:
   - Columns (with 2D multi-view vertical tangent silhouette edge diameter +/-12%!):
       col_west_QZ14 (previously orphaned!), col_west_QZ13, col_front_south_05, col_south_QZ08
   - Official 2018 CAD rebuilt openings & canopy (with 4-orientation Sobel line-art + SfM + s in [0.90, 1.10]):
       SJ-23_south_01, SJ-24_south_00, SJ-25_south_04, SJ-26_south_07, SJ-39_south_03
   - Official 2018 CAD rebuilt Dougong & symmetric corners (incl. wrap-around Baoxia ring Z_row!):
       SJ-34_south_19, SJ-35_north_28 (dual view 0688 & 0312!), SJ-32_east_26 (SE outer wall corner!),
       SJ-31_north_15 (after ring consensus Z_row!)
3. Renders a clean 3-column proof sheet:
   1. Real Photo | 2. OLD Stage 2 (Red) | 3. NEW Official CAD + Local Match (Green)
"""

import json
import math
import os
import struct
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

WORK_DIR = "/home/ctq/下载/work"
SFM_DIR = "/home/ctq/下载/考古/济南清真南大寺_SfM成果/sparse_enu"
IMG_DIR = "/home/ctq/下载/考古/济南清真南大寺_SfM交接/RTK固定解"
NEW_S2_DIR = os.path.join(WORK_DIR, "stage2_assembly/experiments/stage2_fixed_local")
OUT_DIR = os.path.join(WORK_DIR, "stage3_refinement/experiments")

sys.path.insert(0, os.path.join(WORK_DIR, "stage3_refinement"))
import bounded_scale_refiner as bsr
from run_stage3_v10_2_facade_unified import (
    project_pts_pinhole,
    build_vertical_edge_map,
    fit_column_diameter_2d_multiview,
)


def qvec2rotmat(qvec):
    w, x, y, z = qvec
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w,     2*x*z + 2*y*w],
        [2*x*y + 2*z*w,     1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w,     2*y*z + 2*x*w,     1 - 2*x*x - 2*y*y],
    ], dtype=np.float64)


def read_cameras_bin(path):
    nparams = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5}
    cams = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cid, mid, w, h = struct.unpack("<iiQQ", f.read(24))
            np_c = nparams.get(mid, 4)
            params = struct.unpack(f"<{np_c}d", f.read(8 * np_c))
            if mid in (0, 2, 3):
                fx = fy = params[0]; cx, cy = params[1], params[2]
            else:
                fx, fy, cx, cy = params[0], params[1], params[2], params[3]
            k1 = k2 = 0.0
            if mid == 2:
                k1 = params[3]
            elif mid == 3:
                k1, k2 = params[3:5]
            elif mid in (4, 5):
                k1, k2 = params[4:6]
            cams[cid] = {
                "id": cid, "w": int(w), "h": int(h), "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                "model_id": int(mid), "k1": float(k1), "k2": float(k2),
            }
    return cams


def read_images_bin(path, cams):
    imgs = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            iid = struct.unpack("<I", f.read(4))[0]
            qv = struct.unpack("<4d", f.read(32))
            tv = np.array(struct.unpack("<3d", f.read(24)), dtype=np.float64)
            cid = struct.unpack("<I", f.read(4))[0]
            name_b = bytearray()
            while True:
                ch = f.read(1)
                if ch == b"\x00" or not ch:
                    break
                name_b.extend(ch)
            name = name_b.decode("utf-8", errors="ignore")
            n2d = struct.unpack("<Q", f.read(8))[0]
            f.seek(n2d * 24, 1)
            R = qvec2rotmat(qv)
            imgs[name] = {"id": iid, "name": name, "R": R, "t": tv, "C": -R.T @ tv, "cam": cams[cid]}
    return imgs


def read_points3d_bin_hall(path):
    pts, rgbs = [], []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            _, x, y, z, r, g, b, _ = struct.unpack("<QdddBBBd", f.read(43))
            tlen = struct.unpack("<Q", f.read(8))[0]
            f.seek(tlen * 8, 1)
            if -46 < x < 8 and -21 < y < 9 and -2.5 < z < 10.5:
                pts.append((x, y, z)); rgbs.append((r, g, b))
    return np.array(pts, dtype=np.float64), np.array(rgbs, dtype=np.uint8)


def load_obj_by_group(path):
    verts, groups, cur = [], {}, None
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("g "):
                cur = line.split()[1].strip()
                groups[cur] = []
            elif line.startswith("f ") and cur is not None:
                toks = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
                for k in range(1, len(toks) - 1):
                    groups[cur].append((toks[0], toks[k], toks[k + 1]))
    va = np.array(verts, dtype=np.float64)
    out = {}
    for g, fs in groups.items():
        if not fs:
            continue
        fa = np.array(fs, dtype=np.int32)
        uniq, inv = np.unique(fa.ravel(), return_inverse=True)
        out[g] = {"v": va[uniq].copy(), "f": inv.reshape(-1, 3).astype(np.int32)}
    return out


def load_obj_merged(path):
    verts, faces = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f "):
                toks = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
                for k in range(1, len(toks) - 1):
                    faces.append((toks[0], toks[k], toks[k + 1]))
    return {"v": np.array(verts, dtype=np.float64), "f": np.array(faces, dtype=np.int32)}


def render_fast_wireframe(verts, faces, im, box, out_sz=240, max_faces=2400):
    x0, y0, x1, y1 = box
    sx, sy = out_sz / float(max(1, x1 - x0)), out_sz / float(max(1, y1 - y0))
    u, vp, z = project_pts_pinhole(verts, im)
    px = np.round((u - x0) * sx).astype(np.int32)
    py = np.round((vp - y0) * sy).astype(np.int32)
    canvas = np.zeros((out_sz, out_sz), dtype=np.uint8)
    v0, v1, v2 = faces[:, 0], faces[:, 1], faces[:, 2]
    ok = (z[v0] > 0.4) & (z[v1] > 0.4) & (z[v2] > 0.4)
    fs = faces[ok]
    if len(fs) == 0:
        return canvas.astype(np.float32) / 255.0
    # Keep ALL large structural triangles first (prevents skipping SJ-26 brick ring among 52k relief micro-tris!)
    a, b, c = fs[:, 0], fs[:, 1], fs[:, 2]
    perim = (np.abs(px[a]-px[b]) + np.abs(py[a]-py[b]) +
             np.abs(px[b]-px[c]) + np.abs(py[b]-py[c]))
    big = fs[perim >= 8]
    small = fs[(perim >= 3) & (perim < 8)]
    if len(big) > max_faces:
        big = big[:: max(1, len(big) // max_faces)]
    rem = max(0, max_faces - len(big))
    if rem > 0 and len(small) > rem:
        small = small[:: max(1, len(small) // rem)]
    fs_use = np.vstack([big, small[:rem]]) if (len(big) and rem and len(small)) else (big if len(big) else small)
    for i0, i1, i2 in fs_use:
        pts_tri = np.array([[px[i0], py[i0]], [px[i1], py[i1]], [px[i2], py[i2]]], dtype=np.int32)
        cv2.polylines(canvas, [pts_tri], True, 255, 1, cv2.LINE_AA)
    return canvas.astype(np.float32) / 255.0


def render_solid_tint(crop_rgb, verts, faces, im, box, color_rgb, alpha=0.40):
    h, w = crop_rgb.shape[:2]
    x0, y0, x1, y1 = box
    sx, sy = w / float(max(1, x1 - x0)), h / float(max(1, y1 - y0))
    u, vp, z = project_pts_pinhole(verts, im)
    px = np.round((u - x0) * sx).astype(np.int32)
    py = np.round((vp - y0) * sy).astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    for i0, i1, i2 in faces:
        if z[i0] > 0.4 and z[i1] > 0.4 and z[i2] > 0.4:
            cv2.fillConvexPoly(mask, np.array([[px[i0], py[i0]], [px[i1], py[i1]], [px[i2], py[i2]]], dtype=np.int32), 255)
    out = crop_rgb.copy()
    m = mask > 0
    out[m] = (out[m].astype(np.float32) * (1 - alpha) + np.array(color_rgb, dtype=np.float32) * alpha).astype(np.uint8)
    edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    out[edge] = color_rgb
    return out


def extract_4ori_edge(img_gray_or_edge, sigma=2.2):
    f = img_gray_or_edge.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), math.pi)
    ori = np.zeros((4, f.shape[0], f.shape[1]), dtype=np.float32)
    for k in range(4):
        th = k * math.pi / 4.0
        w = np.maximum(0.0, np.cos(2.0 * (ang - th))) ** 2
        ori[k] = cv2.GaussianBlur(mag * w, (0, 0), sigma) if sigma > 0 else (mag * w)
    return ori


def score_wire_4ori(wire, ori_rgb):
    om = extract_4ori_edge(wire, sigma=0.0)
    scs = []
    for k in range(4):
        mk = om[k]
        ws = float(mk.sum())
        if ws < 8.0:
            continue
        rk = ori_rgb[k]
        rkn = (rk - float(rk.mean())) / (float(rk.std()) + 1e-4)
        scs.append(float((mk * rkn).sum() / ws))
    return float(np.mean(scs)) if scs else -1.0


def rotate_180_z(v):
    p = v[:, :2].mean(0)
    vo = v.copy()
    vo[:, 0] = 2 * p[0] - v[:, 0]
    vo[:, 1] = 2 * p[1] - v[:, 1]
    return vo


def place_sym_corner(v_loc, zxy, z_bot, u_bi):
    ang = math.atan2(u_bi[1], u_bi[0]) - math.atan2(1.0, -1.0)
    c, s = math.cos(ang), math.sin(ang)
    vo = np.empty_like(v_loc)
    vo[:, 0] = v_loc[:, 0] * c - v_loc[:, 1] * s + zxy[0]
    vo[:, 1] = v_loc[:, 0] * s + v_loc[:, 1] * c + zxy[1]
    vo[:, 2] = v_loc[:, 2] - v_loc[:, 2].min() + z_bot
    return vo


def pick_best_views_fast(v_enu, out_n_xy, imgs, max_k=4):
    c = v_enu.mean(0)
    n2 = np.array(out_n_xy, dtype=np.float64)
    n2 /= max(1e-9, np.linalg.norm(n2))
    cands = []
    for name, im in imgs.items():
        vec = im["C"] - c
        dist = float(np.linalg.norm(vec))
        if dist < 2.2 or dist > 18.0:
            continue
        elev = math.degrees(math.asin(np.clip(vec[2] / dist, -1.0, 1.0)))
        if elev > 26.0 or elev < -55.0:
            continue
        dot = float((vec[:2] / max(1e-9, np.linalg.norm(vec[:2]))) @ n2)
        if dot < 0.25:
            continue
        u, vp, z = project_pts_pinhole(v_enu, im)
        if np.any(z <= 1.0):
            continue
        W, H = im["cam"]["w"], im["cam"]["h"]
        if u.min() < W * 0.06 or u.max() > W * 0.94 or vp.min() < H * 0.06 or vp.max() > H * 0.94:
            continue
        span = max(float(u.max() - u.min()), float(vp.max() - vp.min()))
        if span < 90 or span > min(W, H) * 0.72:
            continue
        if not os.path.exists(os.path.join(IMG_DIR, name)):
            continue
        az = math.degrees(math.atan2(vec[1], vec[0]))
        sc = dot * min(1.3, span / 350.0) / (1.0 + 0.08 * dist)
        cands.append((sc, az, im))
    cands.sort(key=lambda x: x[0], reverse=True)
    chosen = []
    for sep in (25.0, 10.0, 0.0):
        for sc, az, im in cands:
            if any(im["name"] == x[2]["name"] for x in chosen):
                continue
            if all(min(abs(az - x[1]) % 360, 360 - abs(az - x[1]) % 360) >= sep for x in chosen):
                chosen.append((sc, az, im))
                if len(chosen) >= max_k:
                    break
        if len(chosen) >= max_k:
            break
    return [x[2] for x in chosen]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Loading local ENU COLMAP cameras, images, points3D...")
    cams = read_cameras_bin(os.path.join(SFM_DIR, "cameras.bin"))
    imgs = read_images_bin(os.path.join(SFM_DIR, "images.bin"), cams)
    pts, rgb = read_points3d_bin_hall(os.path.join(SFM_DIR, "points3D.bin"))
    sfm_t = cKDTree(pts)
    rm = (rgb[:, 0].astype(int) > rgb[:, 1].astype(int) + 12) & (rgb[:, 0].astype(int) > rgb[:, 2].astype(int) + 12)
    red_p = pts[rm]
    red_t = cKDTree(red_p)

    # Load NEW fixed Stage 2 assembly + OLD Stage 2 manifest/column comparison
    old_man = json.load(open(os.path.join(WORK_DIR, "stage2_assembly/stage2_manifest.json")))
    new_man = json.load(open(os.path.join(NEW_S2_DIR, "stage2_manifest.json")))
    new_g = load_obj_by_group(os.path.join(NEW_S2_DIR, "stage2_hall_complete.obj"))
    old_v10_g = load_obj_by_group(os.path.join(WORK_DIR, "stage3_refinement/stage3_facade_refined.obj"))
    old_imap = {x["id"]: x for x in old_man["instances"]}
    new_imap = {x["id"]: x for x in new_man["instances"]}

    # Compare overall Stage 2 SfM median distance (old vs fixed!)
    old_d_all = [x["sfm_median_dist_m"] for x in old_man["instances"] if "sfm_median_dist_m" in x]
    new_d_all = [x["sfm_median_dist_m"] for x in new_man["instances"] if "sfm_median_dist_m" in x]
    old_col_d = [x["sfm_median_dist_m"] for x in old_man["instances"] if "column" in x.get("cid", "")]
    new_col_d = [x["sfm_median_dist_m"] for x in new_man["instances"] if "column" in x.get("cid", "")]
    old_dg_d = [x["sfm_median_dist_m"] for x in old_man["instances"] if x.get("cid", "") in ("SJ-30","SJ-31","SJ-32","SJ-33","SJ-34","SJ-35")]
    new_dg_d = [x["sfm_median_dist_m"] for x in new_man["instances"] if x.get("cid", "") in ("SJ-30","SJ-31","SJ-32","SJ-33","SJ-34","SJ-35")]
    print(f"Stage 2 Total instances : {old_man['total_instances']} -> {new_man['total_instances']} (deduped 2 duplicate SJ-32 corners!)")
    print(f"Stage 2 Overall SfM med : {np.median(old_d_all)*100:.1f} -> {np.median(new_d_all)*100:.1f} cm")
    print(f"Stage 2 Columns SfM med : {np.median(old_col_d)*100:.1f} -> {np.median(new_col_d)*100:.1f} cm (max {max(old_col_d)*100:.1f} -> {max(new_col_d)*100:.1f} cm)")
    print(f"Stage 2 Dougong SfM med : {np.median(old_dg_d)*100:.1f} -> {np.median(new_dg_d)*100:.1f} cm")

    # Build quick helper for OLD Stage 2 column box (using old_imap anchor_enu_m so red overlay shows true OLD Stage 2!)
    def shift_to_old_anchor(gid, v_new):
        oi = old_imap.get(gid)
        ni = new_imap.get(gid)
        if oi and ni and "anchor_enu_m" in oi and "anchor_enu_m" in ni:
            delta = np.array(oi["anchor_enu_m"]) - np.array(ni["anchor_enu_m"])
            return v_new + delta.reshape(1, 3)
        return v_new.copy()

    # Load FULL merged canonical symmetric corner meshes (all OBJ part groups!)
    sym35 = load_obj_merged(os.path.join(WORK_DIR, "stage1_components/models/SJ-35/SJ-35.obj"))
    sym32 = load_obj_merged(os.path.join(WORK_DIR, "stage1_components/models/SJ-32/SJ-32.obj"))

    rgb_cache, edge_cache = {}, {}
    def get_rgb(name):
        if name not in rgb_cache:
            bgr = cv2.imread(os.path.join(IMG_DIR, name))
            if bgr is None:
                return None
            if len(rgb_cache) > 25:
                rgb_cache.clear()
            rgb_cache[name] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return rgb_cache[name]

    # Sample cases: (gid, out_n_xy, forced_photo_or_None, note)
    samples = [
        ("col_west_QZ14",       [-1,  0], "DJI_20260417080639_0118_V.JPG", "West QZ14 (was orphaned!)"),
        ("col_west_QZ13",       [-1,  0], "DJI_20260417090727_0399_V.JPG", "West QZ13 (fixed 1.1m shift)"),
        ("col_front_south_05",  [ 0, -1], "DJI_20260417090828_0484_V.JPG", "Front South 05 (fixed 0.78m)"),
        ("col_south_QZ08",      [ 0, -1], "DJI_20260417090754_0434_V.JPG", "Rear South QZ08 (2D diam check)"),
        ("SJ-23_south_01",      [ 0, -1], "DJI_20260417090816_0467_V.JPG", "SJ-23 official 2.93m arch"),
        ("SJ-24_south_00",      [ 0, -1], "DJI_20260417080646_0128_V.JPG", "SJ-24 official 5.37m arch"),
        ("SJ-25_south_04",      [ 0, -1], "DJI_20260417090810_0459_V.JPG", "SJ-25 official 2.22x3.91m"),
        ("SJ-26_south_07",      [ 0, -1], "DJI_20260417090757_0438_V.JPG", "SJ-26 official 3.48/2.12m"),
        ("SJ-34_south_19",      [ 0, -1], "DJI_20260417090820_0473_V.JPG", "SJ-34 fixed 0.60m depth"),
        ("SJ-35_north_28",      [ 0.7, 0.7], "DJI_20260417091102_0688_V.JPG", "SJ-35 NE sym corner (0688)"),
        ("SJ-35_north_28",      [ 0.7, 0.7], "DJI_20260417090628_0312_V.JPG", "SJ-35 NE sym corner (0312)"),
        ("SJ-32_east_26",       [ 0.7,-0.7], "DJI_20260417090839_0500_V.JPG", "SJ-32 SE wall corner (deduped)"),
        ("SJ-31_north_15",      [ 0,  1], "DJI_20260417091106_0695_V.JPG", "SJ-31 N Baoxia (ring Z=3.23m)"),
        ("SJ-39_south_03",      [ 0, -1], "DJI_20260417090830_0487_V.JPG", "SJ-39 official 1.545x1.16x1.515"),
    ]

    e_ew = np.array([math.cos(math.radians(1.58)), math.sin(math.radians(1.58)), 0.0])
    e_ns = np.array([-e_ew[1], e_ew[0], 0.0])
    cards = []
    results = []
    ps = 235

    for gid, n_xy, forced_name, note in samples:
        if gid not in new_g:
            print(f"  [SKIP] {gid} not in new Stage 2 OBJ")
            continue
        inst = new_imap[gid]
        cid = inst["cid"]
        v_new, f_new = new_g[gid]["v"].copy(), new_g[gid]["f"].copy()
        v_old = shift_to_old_anchor(gid, v_new)

        if gid.startswith("col_"):
            # Fine red-SfM XY snap + 2D multi-view tangent silhouette edge diameter (+/-12%)!
            cxy0 = v_new[:, :2].mean(0)
            z0, z1 = float(v_new[:, 2].min()), float(v_new[:, 2].max())
            sub = red_p[(red_p[:, 2] >= z0 + 0.4) & (red_p[:, 2] <= z1 - 0.4) &
                        (np.linalg.norm(red_p[:, :2] - cxy0, axis=1) < 0.45)]
            v_match = v_new.copy()
            if len(sub) >= 20:
                sh_xy = np.median(sub[:, :2], axis=0) - cxy0
                v_match[:, 0] += float(sh_xy[0]); v_match[:, 1] += float(sh_xy[1])
            cxy1 = v_match[:, :2].mean(0)
            views = pick_best_views_fast(v_match, n_xy, imgs, max_k=3)
            if forced_name in imgs and all(im["name"] != forced_name for im in views):
                views = [imgs[forced_name]] + views[:2]
            vg = []
            for im in views[:3]:
                if im["name"] not in edge_cache:
                    rg = get_rgb(im["name"])
                    if rg is not None:
                        edge_cache[im["name"]] = build_vertical_edge_map(rg, max_dim=1600)
                if im["name"] in edge_cache:
                    gm, sm = edge_cache[im["name"]]
                    vg.append((im, gm, sm))
            r_cad = 0.5 * float(inst.get("size_m", 0.30))
            shp = "square" if cid == "column_square" else "round"
            yw = math.radians(1.45 + float(inst.get("yaw_deg", 0.0)))
            de = fit_column_diameter_2d_multiview(cxy1, (z0, z1), r_cad, vg, shape=shp, yaw_rad=yw)
            piv = bsr.compute_contact_pivot(v_match, cid)
            v_match = bsr.scale_mesh_around_pivot(v_match, piv, de["scale"], s_z=1.0)
            dk_o, _ = cKDTree(red_p[:, :2]).query(v_old[:, :2].mean(0), k=15)
            dk_n, _ = cKDTree(red_p[:, :2]).query(v_match[:, :2].mean(0), k=15)
            info = f"xy:{np.median(dk_o)*100:.0f}->{np.median(dk_n)*100:.1f}cm d:{2*r_cad*100:.0f}->{2*de['r_est']*100:.1f}cm(s={de['scale']:.2f})"
            rec = {"id": gid, "cid": cid, "note": note, "old_xy_cm": round(float(np.median(dk_o))*100, 1),
                   "new_xy_cm": round(float(np.median(dk_n))*100, 1), "diam_2d": de}
            im_show = imgs.get(forced_name) or (views[0] if views else None)
        else:
            # Apply correct orientation for Dougong & symmetric corners
            if cid == "SJ-35":
                col_c = new_g["col_front_north_06"]["v"][:, :2].mean(0)
                u_bi = (e_ew[:2] + e_ns[:2]) / math.sqrt(2.0)
                v_init = place_sym_corner(sym35["v"], col_c, 4.86, u_bi)
                f_new = sym35["f"]
            elif cid == "SJ-32":
                zxy = bsr.compute_contact_pivot(v_new, cid)[:2]
                u_bi = (e_ew[:2] - e_ns[:2]) / math.sqrt(2.0)
                v_init = place_sym_corner(sym32["v"], zxy, 3.22, u_bi)
                f_new = sym32["f"]
            elif cid in ("SJ-30", "SJ-31", "SJ-33", "SJ-34"):
                v_init = rotate_180_z(v_new)
                if gid == "SJ-31_north_15":
                    # Apply wrap-around Baoxia ring consensus Z_row = 3.23m (was 3.527m in v10.1!)
                    v_init[:, 2] += (3.23 - float(v_init[:, 2].min()))
            else:
                v_init = v_new.copy()
                if cid == "SJ-39":
                    # Pull canopy front red wood onto real red-wood SfM band!
                    n_ax = np.array([n_xy[0], n_xy[1], 0.0], dtype=np.float64)
                    b0, b1 = v_init.min(0), v_init.max(0)
                    m = ((red_p[:,0]>b0[0]-0.6)&(red_p[:,0]<b1[0]+0.6)&(red_p[:,1]>b0[1]-0.8)&(red_p[:,1]<b1[1]+0.8)&(red_p[:,2]>b0[2]-0.3)&(red_p[:,2]<b1[2]+0.3))
                    if m.sum() >= 25:
                        dn = float(np.clip(np.median(red_p[m] @ n_ax) - np.median(v_init[v_init[:,2] < b0[2]+1.0] @ n_ax), -0.8, 0.8))
                        v_init += dn * n_ax

            im_show = imgs.get(forced_name)
            if im_show is None:
                vs_pick = pick_best_views_fast(v_init, n_xy, imgs, max_k=2)
                im_show = vs_pick[0] if vs_pick else None
            if im_show is None:
                continue
            rgb_im = get_rgb(im_show["name"])
            if rgb_im is None:
                continue
            H, W = rgb_im.shape[:2]
            u1, v1, _ = project_pts_pinhole(v_init, im_show)
            cx_p, cy_p = 0.5*(u1.min()+u1.max()), 0.5*(v1.min()+v1.max())
            half_p = max(u1.ptp(), v1.ptp(), 160.0) * 0.90
            box = (int(max(0, cx_p-half_p)), int(max(0, cy_p-half_p)), int(min(W, cx_p+half_p)), int(min(H, cy_p+half_p)))
            crop_g = cv2.cvtColor(cv2.resize(rgb_im[box[1]:box[3], box[0]:box[2]], (192, 192)), cv2.COLOR_RGB2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(crop_g)
            ori_rgb = extract_4ori_edge(clahe, sigma=2.2)

            # Local small rigid micro-translation (dt, dz) + bounded scale s in [0.90, 1.10] jointly with SfM!
            tree = red_t if cid == "SJ-39" else sfm_t
            t_ax = e_ew if abs(n_xy[1]) >= abs(n_xy[0]) else e_ns
            v_sub = v_init[:: max(1, len(v_init)//120)]
            d_o, _ = tree.query(v_old[:: max(1, len(v_old)//120)], k=1)
            d_i, _ = tree.query(v_sub, k=1)

            best_tot, best_v = -1e9, v_init
            t_grid = [0.0] if cid in ("SJ-35", "SJ-32") else np.linspace(-0.24, 0.24, 5)
            z_grid = np.linspace(-0.08, 0.08, 3) if cid in ("SJ-35", "SJ-32", "SJ-31") else np.linspace(-0.20, 0.20, 5)
            for dt in t_grid:
                for dz in z_grid:
                    vc = v_init + dt * t_ax + np.array([0.0, 0.0, dz])
                    w_m = render_fast_wireframe(vc, f_new, im_show, box, 192, max_faces=900)
                    sc_e = score_wire_4ori(w_m, ori_rgb)
                    dd, _ = tree.query(vc[:: max(1, len(vc)//90)], k=1)
                    tot = sc_e - 3.0 * float(np.median(dd)) - 0.2 * (dt*dt + dz*dz)
                    if tot > best_tot:
                        best_tot, best_v = tot, vc

            piv = bsr.compute_contact_pivot(best_v, cid, outward_normal_xy=n_xy)
            def ev_s(_, s):
                vs = bsr.scale_mesh_around_pivot(best_v, piv, s)
                w_m = render_fast_wireframe(vs, f_new, im_show, box, 192, max_faces=900)
                dd, _ = tree.query(vs[:: max(1, len(vs)//90)], k=1)
                return score_wire_4ori(w_m, ori_rgb), float(np.median(dd))

            sres = bsr.fit_shared_type_scale(ev_s, [gid], s_bounds=(0.90, 1.10), n_steps=5, reg_lambda=0.45, min_gain=0.03, max_sfm_regress_m=0.012)
            v_match = bsr.scale_mesh_around_pivot(best_v, piv, sres.scale) if sres.accepted else best_v
            d_f, _ = tree.query(v_match[:: max(1, len(v_match)//120)], k=1)
            info = f"sfm:{np.median(d_o)*100:.0f}->{np.median(d_f)*100:.1f}cm s={sres.scale:.2f}"
            rec = {"id": gid, "cid": cid, "photo": im_show["name"][-10:], "note": note,
                   "old_s2_sfm_cm": round(float(np.median(d_o))*100, 1),
                   "new_s2_sfm_cm": round(float(np.median(d_i))*100, 1),
                   "matched_sfm_cm": round(float(np.median(d_f))*100, 1),
                   "scale": sres.scale, "scale_reason": sres.reason}

        results.append(rec)
        print(f"  [SAMPLE] {gid:18s} ({im_show['name'][-10:]}) | {info:36s} | {note}")

        rgb_im = get_rgb(im_show["name"])
        H, W = rgb_im.shape[:2]
        u0, v0, z0p = project_pts_pinhole(v_old, im_show)
        u1, v1, z1p = project_pts_pinhole(v_match, im_show)
        if np.all(z0p > 0.5) and math.hypot(u0.mean()-u1.mean(), v0.mean()-v1.mean()) < max(u1.ptp(), v1.ptp(), 140)*1.9:
            au, av = np.concatenate([u0, u1]), np.concatenate([v0, v1])
        else:
            au, av = u1, v1
        cx_p, cy_p = 0.5*(au.min()+au.max()), 0.5*(av.min()+av.max())
        half_p = max(au.ptp(), av.ptp(), 160.0) * 0.84
        bx = (int(max(0, cx_p-half_p)), int(max(0, cy_p-half_p)), int(min(W, cx_p+half_p)), int(min(H, cy_p+half_p)))
        crop = cv2.resize(rgb_im[bx[1]:bx[3], bx[0]:bx[2]], (ps, ps), interpolation=cv2.INTER_AREA)

        if gid.startswith("col_"):
            p1 = crop
            p2 = render_solid_tint(crop, v_old, f_new, im_show, bx, (240, 55, 55), 0.42)
            p3 = render_solid_tint(crop, v_match, f_new, im_show, bx, (40, 230, 85), 0.44)
        else:
            f_old = new_g[gid]["f"]
            wo = render_fast_wireframe(v_old, f_old, im_show, bx, ps, max_faces=1800)
            wn = render_fast_wireframe(v_match, f_new, im_show, bx, ps, max_faces=1800)
            p1 = crop
            p2 = crop.copy(); p2[wo > 0.28] = (255, 60, 60)
            p3 = crop.copy(); p3[wn > 0.28] = (35, 255, 85)

        card = Image.new("RGB", (ps * 3 + 10, ps + 36), (22, 24, 30))
        dr = ImageDraw.Draw(card)
        dr.text((6, 4), f"{gid} | {info} ({im_show['name'][-10:]})", fill=(130, 255, 160))
        dr.text((6, 19), f"1.Real Photo            2.OLD Stage2 (Red)       3.NEW CAD+Match (Green)", fill=(200, 206, 218))
        for i, p in enumerate((p1, p2, p3)):
            card.paste(Image.fromarray(p), (2 + i * (ps + 3), 34))
        cards.append(card)

    cols_n = 2
    cw, ch = cards[0].size
    rn = math.ceil(len(cards) / cols_n)
    sheet = Image.new("RGB", (cols_n * (cw + 8) + 8, rn * (ch + 8) + 42), (14, 16, 20))
    dr = ImageDraw.Draw(sheet)
    dr.rectangle([0, 0, sheet.width, 36], fill=(30, 36, 46))
    dr.text((14, 10), f"Local CPU Real-Photo Sample Audit: Fixed Stage 2 + 2018 Official CAD + v10.2 Scale ({len(cards)} cards)", fill=(242, 246, 255))
    for i, c in enumerate(cards):
        r, cl = divmod(i, cols_n)
        sheet.paste(c, (8 + cl * (cw + 8), 42 + r * (ch + 8)))
    img_out = os.path.join(OUT_DIR, "local_sample_matching_audit.png")
    sheet.save(img_out)

    rep_out = os.path.join(OUT_DIR, "local_sample_matching_report.json")
    summary = {
        "stage2_old_vs_fixed": {
            "total_instances": [old_man["total_instances"], new_man["total_instances"]],
            "overall_sfm_med_cm": [round(float(np.median(old_d_all))*100, 1), round(float(np.median(new_d_all))*100, 1)],
            "columns_sfm_med_cm": [round(float(np.median(old_col_d))*100, 1), round(float(np.median(new_col_d))*100, 1)],
            "columns_sfm_max_cm": [round(float(max(old_col_d))*100, 1), round(float(max(new_col_d))*100, 1)],
            "dougong_sfm_med_cm": [round(float(np.median(old_dg_d))*100, 1), round(float(np.median(new_dg_d))*100, 1)],
        },
        "samples": results,
        "audit_image": img_out,
    }
    json.dump(summary, open(rep_out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"Saved {img_out} & {rep_out}")


if __name__ == "__main__":
    main()
