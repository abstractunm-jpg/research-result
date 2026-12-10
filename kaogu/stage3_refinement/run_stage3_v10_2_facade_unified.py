#!/usr/bin/env python3
"""
Stage 3 v10.2 — Unified Facade-Only Strict Rigid + Bounded Scale Alignment (Ready for RTX 4090)

Extends v10.1 by wiring bounded_scale_refiner.py with 3 clean, generalizable additions:
  1. Wrap-around continuous eave-ring Z_row consensus (compute_ring_eave_consensus):
     Pools low-vote side eaves (e.g. ('north','baoxia')) with connected same-tier eaves
     (('east','baoxia') + ('south','baoxia')), fixing the +30cm backlit jump.
  2. Outer brick-wall corner priority & deduplication for porch corners (SJ-32):
     Anchors outer porch corner brackets to the true intersection of the fitted colonnade
     line and perpendicular SfM brick gable wall line whenever that intersection lies outward
     and achieves stronger 3D SfM support than the inset end column.
  3. Joint 2D-MultiView-Edge + 3D-SfM Bounded Scaling (NEVER driven by sparse 3D SfM alone!):
     - Shared-type uniform scale s in [0.90, 1.10] around invariant contact pivots
       (Zuodou bottom for Dougong, sill bottom for openings, back wall for SJ-39), accepted
       ONLY when BOTH pooled 2D held-out masked SAM line-art improves AND 3D m2s SfM distance
       does not regress across >= 60% of instances!
     - Per-zone column diameter scaling s_r in [0.88, 1.12] (+/-12%) scored directly from 2D
       left/right tangent vertical gradient edges across multiple track-verified original photos
       (immune to single-sided sparse SfM radial bias!).

Also exposes reusable CPU-safe helper `score_column_2d_tangent_edges()` for local testing.
"""

import json
import math
import os
import sys
import time
from collections import Counter
import cv2
import numpy as np
from scipy.spatial import cKDTree

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import bounded_scale_refiner as bsr


def project_pts_pinhole(pts_enu: np.ndarray, im: dict):
    """Project ENU points with the radial terms carried by the COLMAP camera dict."""
    p = np.asarray(pts_enu, dtype=np.float64)
    cam = im["cam"] if "cam" in im else im
    R = im["R"]
    t = im["t"]
    pc = p @ R.T + t.reshape(1, 3)
    z = pc[:, 2]
    safe_z = np.where(np.abs(z) < 1e-6, 1e-6, z)
    fx = cam.get("fx", cam.get("f", 1000.0))
    fy = cam.get("fy", fx)
    cx = cam.get("cx", cam.get("w", 1600) * 0.5)
    cy = cam.get("cy", cam.get("h", 1200) * 0.5)
    xn, yn = pc[:, 0] / safe_z, pc[:, 1] / safe_z
    k1, k2 = cam.get("k1", 0.0), cam.get("k2", 0.0)
    if k1 != 0.0 or k2 != 0.0:
        r2 = np.minimum(xn * xn + yn * yn, 2.5)
        rad = 1.0 + r2 * (k1 + k2 * r2)
        xn *= rad
        yn *= rad
    u = fx * xn + cx
    v = fy * yn + cy
    return u, v, z


def score_column_2d_tangent_edges(
    col_xy: np.ndarray,
    z_range: tuple[float, float],
    radius_m: float,
    views_gray_gx: list[tuple[dict, np.ndarray, float]],
    shape: str = "round",
    yaw_rad: float = 0.0,
    n_z: int = 24,
) -> float:
    """
    Evaluate 2D left+right vertical tangent silhouette edge response on original grayscale photos
    for a column of cross-section radius (round) or half-width (square) `radius_m`.
    Signed horizontal gradient `gx` rewards dark-to-bright or bright-to-dark symmetric contrast
    right at the projected left and right outer generators (immune to 1-sided SfM bias!).

    views_gray_gx: list of (im_dict, abs_gx_or_grad_mag_img, scale_factor_to_cam_px)
    """
    z0, z1 = float(z_range[0]) + 0.45, float(z_range[1]) - 0.45
    if z1 <= z0 + 0.3:
        return -1.0
    zs = np.linspace(z0, z1, n_z)
    cx, cy = float(col_xy[0]), float(col_xy[1])
    total, n_ok = 0.0, 0

    for im, grad_img, s_img in views_gray_gx:
        H, W = grad_img.shape[:2]
        cam_c = im["C"] if "C" in im else (-im["R"].T @ im["t"])
        v_xy = cam_c[:2] - np.array([cx, cy])
        dist = float(np.linalg.norm(v_xy))
        if dist < max(radius_m * 3.0, 1.0):
            continue
        if shape == "square":
            # Exact outer 2D projection corners of a rotated square prism
            cs, sn = math.cos(yaw_rad), math.sin(yaw_rad)
            corners_local = [(-radius_m, -radius_m), (radius_m, -radius_m),
                             (radius_m, radius_m), (-radius_m, radius_m)]
            c_world = np.array([[cx + lx * cs - ly * sn, cy + lx * sn + ly * cs, 0.5 * (z0 + z1)]
                                for lx, ly in corners_local])
            uc, _, zc = project_pts_pinhole(c_world, im)
            if np.any(zc <= 0.5):
                continue
            li, ri = int(np.argmin(uc)), int(np.argmax(uc))
            p_left_xy = c_world[li, :2]
            p_right_xy = c_world[ri, :2]
        else:
            # Analytic exact cylinder tangent rays from camera position cam_c[:2]
            ang_c = math.atan2(v_xy[1], v_xy[0])
            alpha = math.acos(np.clip(radius_m / dist, 0.0, 0.999))
            p_left_xy = np.array([cx + radius_m * math.cos(ang_c + alpha),
                                  cy + radius_m * math.sin(ang_c + alpha)])
            p_right_xy = np.array([cx + radius_m * math.cos(ang_c - alpha),
                                   cy + radius_m * math.sin(ang_c - alpha)])

        pts_l = np.column_stack([np.full(n_z, p_left_xy[0]), np.full(n_z, p_left_xy[1]), zs])
        pts_r = np.column_stack([np.full(n_z, p_right_xy[0]), np.full(n_z, p_right_xy[1]), zs])
        ul, vl, zl = project_pts_pinhole(pts_l, im)
        ur, vr, zr = project_pts_pinhole(pts_r, im)
        ul, vl = ul * s_img, vl * s_img
        ur, vr = ur * s_img, vr * s_img
        ok = (zl > 0.6) & (zr > 0.6) & (ul >= 3) & (ul < W - 3) & (ur >= 3) & (ur < W - 3) & (vl >= 3) & (vl < H - 3) & (vr >= 3) & (vr < H - 3)
        if ok.sum() < 8:
            continue
        # Require left & right generators separated by at least 6 px to resolve diameter!
        sep_px = float(np.median(np.abs(ur[ok] - ul[ok])))
        if sep_px < 6.0:
            continue
        xi_l = np.round(ul[ok]).astype(np.int32)
        yi_l = np.round(vl[ok]).astype(np.int32)
        xi_r = np.round(ur[ok]).astype(np.int32)
        yi_r = np.round(vr[ok]).astype(np.int32)
        # Edge energy right on left/right silhouette MINUS interior center gradient (discourages shrinking into flat interior!)
        xi_m = np.round(0.5 * (ul[ok] + ur[ok])).astype(np.int32)
        yi_m = np.round(0.5 * (vl[ok] + vr[ok])).astype(np.int32)
        g_edge = 0.5 * (grad_img[yi_l, xi_l] + grad_img[yi_r, xi_r])
        g_mid = grad_img[yi_m, xi_m]
        # Trimmed mean ignores local occluders (lanterns / AC pipes / steles) on part of the shaft!
        diff = np.sort(g_edge - 0.35 * g_mid)
        k0, k1 = int(0.15 * len(diff)), max(int(0.85 * len(diff)), 1)
        total += float(diff[k0:k1].mean())
        n_ok += 1

    return (total / n_ok) if n_ok > 0 else -1.0


def fit_column_diameter_2d_multiview(
    col_xy: np.ndarray,
    z_range: tuple[float, float],
    r_cad: float,
    views_gray_gx: list,
    shape: str = "round",
    yaw_rad: float = 0.0,
    s_bounds=(0.88, 1.12),
    n_steps: int = 13,
    reg_lambda: float = 0.15,
    min_rel_gain: float = 0.04,
) -> dict:
    """Fit bounded +/-12% column diameter directly from multi-view 2D vertical tangent edges."""
    if not views_gray_gx:
        return {"scale": 1.0, "accepted": False, "r_est": r_cad, "reason": "no_views", "n_views": 0}
    grid = np.unique(np.concatenate([np.linspace(s_bounds[0], s_bounds[1], n_steps), [1.0]]))
    scores = {}
    for s in grid:
        sc = score_column_2d_tangent_edges(col_xy, z_range, r_cad * float(s), views_gray_gx, shape=shape, yaw_rad=yaw_rad)
        scores[float(s)] = sc
    s1_raw = scores[1.0]
    if s1_raw <= -0.5:
        return {"scale": 1.0, "accepted": False, "r_est": r_cad, "reason": "invalid_proj", "n_views": len(views_gray_gx)}
    scale_norm = max(abs(s1_raw), 1.0)
    best_s = max(grid, key=lambda s: (scores[float(s)] / scale_norm) - reg_lambda * (float(s) - 1.0) ** 2)
    sb_raw = scores[float(best_s)]
    rel_gain = (sb_raw - s1_raw) / scale_norm - reg_lambda * (float(best_s) - 1.0) ** 2
    accepted = bool(abs(float(best_s) - 1.0) >= 0.015 and rel_gain >= min_rel_gain)
    s_out = float(best_s) if accepted else 1.0
    return {
        "scale": round(s_out, 4),
        "scale_raw": round(float(best_s), 4),
        "accepted": accepted,
        "r_cad": round(r_cad, 4),
        "r_est": round(r_cad * s_out, 4),
        "score_1": round(s1_raw, 3),
        "score_best": round(sb_raw, 3),
        "rel_gain": round(rel_gain, 4),
        "n_views": len(views_gray_gx),
        "reason": "accepted" if accepted else "gain_below_threshold",
    }


def build_vertical_edge_map(rgb_img: np.ndarray, max_dim: int = 1600) -> tuple[np.ndarray, float]:
    """Compute normalized blurred vertical edge strength map for crisp 2D column tangent scoring."""
    H, W = rgb_img.shape[:2]
    s = min(1.0, float(max_dim) / max(H, W))
    if s < 0.999:
        img = cv2.resize(rgb_img, (int(round(W * s)), int(round(H * s))), interpolation=cv2.INTER_AREA)
    else:
        img = rgb_img
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    # Suppress horizontal mortar / beam lines; emphasize clean vertical silhouette edges
    vert = np.maximum(0.0, gx - 0.45 * gy)
    vert = cv2.GaussianBlur(vert, (5, 5), 1.4)
    p95 = float(np.percentile(vert, 95)) + 1e-4
    return np.clip(vert / p95, 0.0, 2.5), s


def run_gpu_pipeline():
    """Full RTX 4090 Stage 3 v10.2 facade refinement pipeline (loads official rebuilt Stage 1 meshes)."""
    import torch
    import torch.nn.functional as F
    from torchvision import models
    from PIL import Image, ImageDraw
    from scipy.optimize import linear_sum_assignment

    sys.path.insert(0, "/root/autodl-tmp/nandasi_cad3d")
    sys.path.insert(0, "/root/autodl-tmp/nandasi_cad3d/third_party")

    from run_stage3_v10_1_facade_unified import (
        zuodou_center_xy,
        place_canonical_corner,
        camera_azimuth_deg,
        ang_diff_deg,
        select_corner_track_views,
        get_column_zone,
        snap_column_rows_via_sfm_hungarian,
        build_tilted_row_frames,
        line_intersect_2d,
        get_tilted_facade_axes,
        anchor_protruding_wood_sfm,
        prepare_masked_lineart_views,
        eval_masked_pack,
        fast_align_detail_masked,
    )
    from run_stage3_photo_refinement import (
        read_colmap_cameras_bin,
        read_colmap_images_bin,
        project_enu,
        load_stage2_obj_by_group,
    )
    from run_stage3_v5_roof_carving import render_solid_mesh_overlay
    from run_stage3_v8_facade_complete import load_sfm_with_tracks, rotate_180_around_pivot_z
    from run_stage3_v9_lineart_facade import render_mesh_hlr_lineart, select_clean_track_views
    from finalize_v7_heights_and_audit import stretch_column_shaft_to_z1
    from export_final_stage3_gallery import load_obj_single

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Stage 3 v10.2 UNIFIED FACADE ENGINE (Official CAD + Ring Consensus + Joint 2D/3D Bounded Scale) on {device.upper()} ===")

    base = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/nandasi_cad3d"
    colmap_dir = sys.argv[2] if len(sys.argv) > 2 else "/root/autodl-tmp/jn-nandasi-mixgs-dec05/dataset/colmap_1600"
    img_dir = os.path.join(colmap_dir, "images")
    out_dir = os.path.join(base, "stage3_refinement")
    models_dir = os.path.join(base, "stage1_components/models")

    cams = read_colmap_cameras_bin(os.path.join(colmap_dir, "sparse/0/cameras.bin"))
    all_imgs = read_colmap_images_bin(os.path.join(colmap_dir, "sparse/0/images.bin"), cams)
    img_by_id = {im["id"]: im for im in all_imgs}
    img_by_name = {im["name"]: im for im in all_imgs}

    sfm_pts, sfm_rgb, sfm_tracks = load_sfm_with_tracks(os.path.join(colmap_dir, "sparse/0/points3D.bin"))
    sfm_tree = cKDTree(sfm_pts)
    sfm_occ_sub = sfm_pts[::10]
    r_i, g_i, b_i = sfm_rgb[:, 0].astype(int), sfm_rgb[:, 1].astype(int), sfm_rgb[:, 2].astype(int)
    red_m = (r_i > g_i + 15) & (r_i > b_i + 15) & (sfm_pts[:, 2] > -0.8) & (sfm_pts[:, 2] < 5.5)
    sfm_red = sfm_pts[red_m]
    sfm_red_tree = cKDTree(sfm_red)
    col_red_m = (r_i > g_i + 12) & (r_i > b_i + 12) & (sfm_pts[:, 2] > 0.15) & (sfm_pts[:, 2] < 3.65)
    sfm_col_red_xy_tree = cKDTree(sfm_pts[col_red_m, :2])

    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
    sam = sam_model_registry["vit_b"](checkpoint=os.path.join(base, "third_party/weights/sam_vit_b_01ec64.pth")).to(device)
    sam_amg = SamAutomaticMaskGenerator(
        sam, points_per_side=12, pred_iou_thresh=0.80, stability_score_thresh=0.84, min_mask_region_area=40
    )

    vgg = models.vgg16(weights=None)
    vgg.load_state_dict(torch.load("/root/.cache/torch/hub/checkpoints/vgg16-397923af.pth", map_location="cpu"))
    vgg_feat = vgg.features[:16].to(device).eval()
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def vgg_embed(line_01):
        t = torch.from_numpy(1.0 - np.clip(line_01, 0.0, 1.0)).to(device).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
        return F.normalize(vgg_feat((t - mean_t) / std_t), dim=1)

    s2_man = json.load(open(os.path.join(base, "stage2_assembly/stage2_manifest.json")))
    s2_groups = load_stage2_obj_by_group(os.path.join(base, "stage2_assembly/stage2_hall_complete.obj"))
    sym_sj32_v, sym_sj32_f = load_obj_single(os.path.join(models_dir, "SJ-32/SJ-32.obj"))
    sym_sj35_v, sym_sj35_f = load_obj_single(os.path.join(models_dir, "SJ-35/SJ-35.obj"))
    rgb_cache, edge_cache = {}, {}

    dougong_cids = {"SJ-30", "SJ-31", "SJ-32", "SJ-33", "SJ-34", "SJ-35"}
    corner_cids = {"SJ-32", "SJ-35"}
    colhead_cids = {"SJ-30", "SJ-33"}
    opening_cids = {"SJ-21", "SJ-23", "SJ-24", "SJ-25", "SJ-26", "SJ-28", "SJ-39"}
    col_cids = {"column_round", "column_square"}

    Z_PLINTH_ENU = -0.78
    col_items, dg_items, op_items = {}, {}, {}

    for inst in s2_man["instances"]:
        gid, cid = inst["id"], inst.get("cid", "")
        if gid not in s2_groups:
            continue
        v, f = s2_groups[gid]["v"].copy(), s2_groups[gid]["f"].copy()
        if cid in col_cids:
            col_items[gid] = {"cid": cid, "v_s2": v.copy(), "v": v, "f": f, "inst": inst}
        elif cid in dougong_cids:
            v_fix = rotate_180_around_pivot_z(v)
            src = inst.get("source_elev", "south")
            row_tier = "baoxia" if cid in ("SJ-30", "SJ-31", "SJ-32") else "front"
            dg_items[gid] = {
                "cid": cid, "v_s2": v.copy(), "f_s2": f.copy(),
                "v_init": v_fix.copy(), "v": v_fix, "f": f,
                "inst": inst, "src": src, "row_key": (src, row_tier),
                "is_corner": cid in corner_cids, "is_colhead": cid in colhead_cids,
                "anchor_col": None, "anchor_col_matched": False, "anchor_xy": None, "u_bisector": None,
            }
        elif cid in opening_cids:
            if cid == "SJ-21":
                dz = Z_PLINTH_ENU - float(v[:, 2].min())
                if abs(dz) > 0.05:
                    v[:, 2] += dz
            op_items[gid] = {
                "cid": cid, "v_s2": v.copy(), "f_s2": f.copy(),
                "v": v, "f": f, "inst": inst, "src": inst.get("source_elev", "south"),
            }

    # Step 1: Columns Hungarian 1-to-1 SfM matching
    col_snap_log = snap_column_rows_via_sfm_hungarian(col_items, sfm_pts, sfm_rgb)

    # Step 1.5: Tilted column/wall frames + topology anchors + symmetric outer corners
    row_frames, e_ew, e_ns = build_tilted_row_frames(col_items, col_snap_log, dg_items, sfm_pts)
    front_col_xy = np.array([d["v"][:, :2].mean(axis=0) for g, d in col_items.items()
                             if get_column_zone(g, d["inst"]) in ("front_north", "front_south")])
    c_front = front_col_xy.mean(axis=0)
    baoxia_col_xy = np.array([d["v"][:, :2].mean(axis=0) for g, d in col_items.items()
                              if get_column_zone(g, d["inst"]) in ("baoxia_e12", "baoxia_e11", "baoxia_east_inner")])
    c_baoxia = baoxia_col_xy.mean(axis=0) - 2.5 * e_ew

    east_fr = row_frames[("east", "baoxia")]
    wall_corners = {}
    for side in ("north", "south"):
        if (side, "baoxia") in row_frames:
            wfr = row_frames[(side, "baoxia")]
            wall_corners[side] = line_intersect_2d(wfr["p0"], wfr["t2"], east_fr["p0"], east_fr["t2"])

    for rkey, fr in row_frames.items():
        zname = fr["col_zone"]
        if zname is None:
            continue
        col_list = [(g, col_items[g]["v"][:, :2].mean(axis=0),
                     bool(col_snap_log.get(g, {}).get("matched_sfm_cluster", False)))
                    for g in sorted(col_items) if get_column_zone(g, col_items[g]["inst"]) == zname]
        bear_gids = [g for g, d in sorted(dg_items.items())
                     if d["row_key"] == rkey and (d["is_corner"] or d["is_colhead"])]
        if bear_gids and col_list:
            M, K = len(bear_gids), len(col_list)
            cost = np.full((M, K + M), 1.65, dtype=np.float64)
            for i, g in enumerate(bear_gids):
                zxy = zuodou_center_xy(dg_items[g]["v_init"])
                for j, (_, cxy, _) in enumerate(col_list):
                    dist = float(np.linalg.norm(zxy - cxy))
                    if dist <= 1.65:
                        cost[i, j] = dist
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                if j >= K:
                    continue
                g = bear_gids[i]
                cg, cxy, is_m = col_list[j]
                d = dg_items[g]
                zxy0 = zuodou_center_xy(d["v_init"])
                # UPGRADE: for Baoxia outer corner SJ-32, prefer true outer brick-wall intersection if stronger in SfM!
                if d["cid"] == "SJ-32":
                    side = "north" if float((cxy - c_baoxia) @ e_ns) >= 0 else "south"
                    if side in wall_corners:
                        wc = wall_corners[side]
                        zb = float(d["v_init"][:, 2].min())
                        d_col, _ = sfm_tree.query(np.array([[cxy[0], cxy[1], zb + 0.35]]), k=5)
                        d_wc, _ = sfm_tree.query(np.array([[wc[0], wc[1], zb + 0.35]]), k=5)
                        if float(np.median(d_wc)) <= float(np.median(d_col)) + 0.02:
                            cxy, cg, is_m = wc.copy(), f"baoxia_{side}_wall_corner", True
                d["anchor_col"], d["anchor_col_matched"], d["anchor_xy"] = cg, is_m, cxy.copy()
                if is_m:
                    d["v_init"][:, 0] += float(cxy[0] - zxy0[0])
                    d["v_init"][:, 1] += float(cxy[1] - zxy0[1])
                else:
                    dn = float((fr["p0"] - zxy0) @ fr["n2"])
                    d["v_init"][:, 0] += float(dn * fr["n2"][0])
                    d["v_init"][:, 1] += float(dn * fr["n2"][1])

    for g, d in sorted(dg_items.items()):
        fr = row_frames[d["row_key"]]
        zxy = zuodou_center_xy(d["v_init"])
        if fr["col_zone"] is None and d["is_corner"]:
            side = d["row_key"][0]
            wc = wall_corners.get(side, zxy)
            d["anchor_xy"], d["anchor_col"], d["anchor_col_matched"] = wc.copy(), f"baoxia_{side}_wall_corner", True
            d["v_init"][:, 0] += float(wc[0] - zxy[0])
            d["v_init"][:, 1] += float(wc[1] - zxy[1])
        elif not d["anchor_col_matched"]:
            dn = float((fr["p0"] - zxy) @ fr["n2"])
            d["v_init"][:, 0] += float(dn * fr["n2"][0])
            d["v_init"][:, 1] += float(dn * fr["n2"][1])

    for g, d in sorted(dg_items.items()):
        if not d["is_corner"]:
            continue
        zxy = d["anchor_xy"] if d["anchor_xy"] is not None else zuodou_center_xy(d["v_init"])
        zb = float(d["v_init"][:, 2].min())
        c_ref = c_front if d["cid"] == "SJ-35" else c_baoxia
        rel = zxy - c_ref
        u_bi = (1.0 if float(rel @ e_ew) >= 0 else -1.0) * e_ew + (1.0 if float(rel @ e_ns) >= 0 else -1.0) * e_ns
        u_bi /= np.linalg.norm(u_bi)
        d["u_bisector"] = u_bi
        v_loc, f_loc = (sym_sj35_v, sym_sj35_f) if d["cid"] == "SJ-35" else (sym_sj32_v, sym_sj32_f)
        d["v_init"] = place_canonical_corner(v_loc, zxy, zb, u_bi, extra_yaw_deg=0.0)
        d["v"], d["f"] = d["v_init"].copy(), f_loc.copy()

    # Step 2A: Individual masked SAM-LineArt voting
    dg_votes, dg_view_cache, dg_stats = {}, {}, {}
    for gid, d in sorted(dg_items.items()):
        fr = row_frames[d["row_key"]]
        if d["is_corner"]:
            tr_v, val_v = select_corner_track_views(d["v_init"], d["u_bisector"], img_by_id, img_dir, sfm_tree, sfm_tracks, rgb_cache, 3, 2)
        else:
            tr_v, val_v = select_clean_track_views(d["v_init"], d["inst"], img_by_id, img_dir, sfm_tree, sfm_tracks, rgb_cache, 3, 2)
        if not tr_v or not val_v:
            dg_stats[gid] = {"id": gid, "cid": d["cid"], "tier": "ROW_CONSENSUS_OCCLUDED", "best_vis_view": None, "alt_vis_view": None,
                             "anchor_col": d["anchor_col"], "anchor_col_matched": d["anchor_col_matched"]}
            continue
        pad = 1.25 if d["is_corner"] else 1.15
        tr_pk = prepare_masked_lineart_views(d["v_init"], tr_v, rgb_cache, img_dir, sfm_occ_sub, sam_amg, vgg_embed, pad_scale=pad)
        val_pk = prepare_masked_lineart_views(d["v_init"], val_v, rgb_cache, img_dir, sfm_occ_sub, sam_amg, vgg_embed, pad_scale=pad)
        if not tr_pk or not val_pk:
            dg_stats[gid] = {"id": gid, "cid": d["cid"], "tier": "ROW_CONSENSUS_OCCLUDED", "best_vis_view": None, "alt_vis_view": None,
                             "anchor_col": d["anchor_col"], "anchor_col_matched": d["anchor_col_matched"]}
            continue
        dg_view_cache[gid] = (tr_pk, val_pk)
        dn_sp = 0.08 if d["anchor_col_matched"] else (0.24 if fr["col_zone"] is None else 0.14)
        t_sp = 0.10 if d["anchor_col_matched"] else 0.34
        z_floor = float(d["v_init"][:, 2].min()) - (0.08 if d["row_key"] == ("east", "baoxia") else 0.40)
        v_est, _, st = fast_align_detail_masked(d["v_init"], d["f"], fr["t3"], fr["n3"], tr_pk, val_pk, sfm_tree, vgg_embed,
                                                t_span=t_sp, z_span=0.45, dn_span=dn_sp, z_min_floor=z_floor)
        if st["vis_frac"] >= 0.55 and st["val_lineart_after"] > 0.10 and st["sfm_med_after"] <= 0.22:
            wt = st["vis_frac"] * max(0.10, st["val_lineart_after"]) * (1.5 if st["accepted"] else 0.75)
            dg_votes.setdefault(d["row_key"], []).append((float(v_est[:, 2].min()), float((zuodou_center_xy(v_est) - fr["p0"]) @ fr["n2"]), wt, gid))
        all_vis = val_pk + tr_pk
        best_im = val_pk[0]["im"]
        az0 = camera_azimuth_deg(best_im, v_est.mean(axis=0))
        alt_im = max(all_vis, key=lambda p: ang_diff_deg(camera_azimuth_deg(p["im"], v_est.mean(axis=0)), az0))["im"]
        dg_stats[gid] = {"id": gid, "cid": d["cid"], "best_vis_view": best_im["name"],
                         "alt_vis_view": alt_im["name"] if alt_im["name"] != best_im["name"] else None,
                         "anchor_col": d["anchor_col"], "anchor_col_matched": d["anchor_col_matched"], **st}

    # Step 2B: Wrap-Around Eave Ring Consensus (fixes ('north','baoxia') +30cm low-vote backlit jump!)
    row_init_z = {rk: float(np.median([dg_items[g]["v_init"][:, 2].min() for g, d in dg_items.items() if d["row_key"] == rk]))
                  for rk in sorted({d["row_key"] for d in dg_items.values()})}
    ring_res = bsr.compute_ring_eave_consensus(
        dg_votes, row_init_z,
        ring_groups=[[("east", "baoxia"), ("south", "baoxia"), ("north", "baoxia")]],
        min_independent_votes=4, max_ring_dev_m=0.14,
    )
    row_params = {}
    for rk, (zr, dnr, mode) in sorted(ring_res.items()):
        fr = row_frames[rk]
        lim = 0.06 if fr["col_zone"] is not None else (0.08 if mode == "ring_pooled" else 0.20)
        dnr = float(np.clip(dnr, -lim, lim))
        row_params[rk] = (zr, dnr, mode)
        print(f"  [RING CONSENSUS] {str(rk):20s}: mode={mode:12s} Z={zr:.3f}m dN={dnr:+.3f}m")

    for gid, d in sorted(dg_items.items()):
        fr = row_frames[d["row_key"]]
        z_row, dn_row, _ = row_params[d["row_key"]]
        v_row = d["v_init"].copy()
        v_row[:, 2] += (z_row - float(v_row[:, 2].min()))
        zxy = zuodou_center_xy(v_row)
        if d["anchor_col_matched"] and d["anchor_xy"] is not None:
            v_row[:, 0] += float(d["anchor_xy"][0] - zxy[0])
            v_row[:, 1] += float(d["anchor_xy"][1] - zxy[1])
        else:
            cur_dn = float((zxy - fr["p0"]) @ fr["n2"])
            v_row[:, 0] += float((dn_row - cur_dn) * fr["n2"][0])
            v_row[:, 1] += float((dn_row - cur_dn) * fr["n2"][1])
        if gid in dg_view_cache:
            tr_pk, val_pk = dg_view_cache[gid]
            t_micro = 0.08 if d["anchor_col_matched"] else 0.28
            v_fin, _, st2 = fast_align_detail_masked(v_row, d["f"], fr["t3"], fr["n3"], tr_pk, val_pk, sfm_tree, vgg_embed,
                                                     t_span=t_micro, z_span=0.03, dn_span=0.02, z_min_floor=z_row - 0.025)
            dz_c = float(np.clip(float(v_fin[:, 2].min()) - z_row, -0.025, 0.025))
            v_fin[:, 2] += (z_row + dz_c - float(v_fin[:, 2].min()))
            zxy_f = zuodou_center_xy(v_fin)
            if not (d["cid"] == "SJ-32" and d["anchor_col_matched"]):
                dd_c = float(np.clip(float((zxy_f - fr["p0"]) @ fr["n2"]) - dn_row, -0.025, 0.025))
                fix_n = (dn_row + dd_c) - float((zxy_f - fr["p0"]) @ fr["n2"])
                v_fin[:, 0] += float(fix_n * fr["n2"][0])
                v_fin[:, 1] += float(fix_n * fr["n2"][1])
            d["v"] = v_fin
            zxy_end = zuodou_center_xy(v_fin)
            col_dist = float(np.linalg.norm(zxy_end - d["anchor_xy"])) if (d["anchor_col_matched"] and d["anchor_xy"] is not None) else None
            row_dist = abs(float((zxy_end - fr["p0"]) @ fr["n2"]) - dn_row)
            gate_topo = (col_dist is None or col_dist <= 0.15) and (row_dist <= 0.05)
            gate_sfm = (st2["sfm_med_after"] <= 0.20) or (st2["sfm_med_after"] <= st2["sfm_med_before"] - 0.04)
            gate_mv = (st2["val_lineart_after"] >= 0.12 or st2["accepted"]) and (st2["val_min_clean_la"] >= -0.15)
            dg_stats[gid].update(st2)
            dg_stats[gid]["anchor_dist_m"] = round(col_dist, 4) if col_dist is not None else None
            dg_stats[gid]["gates"] = {"topo": gate_topo, "sfm": gate_sfm, "multiview": gate_mv}
            dg_stats[gid]["tier"] = "HIGH" if (gate_topo and gate_sfm and gate_mv) else "ROW_CONSENSUS"
        else:
            d["v"] = v_row
            dg_stats[gid]["tier"] = "ROW_CONSENSUS_OCCLUDED"

    # Step 3: Openings (18 items)
    op_view_cache, op_stats = {}, {}
    for gid, d in sorted(op_items.items()):
        t_ax, n_ax = get_tilted_facade_axes(d["src"], e_ew, e_ns)
        v_work, dn_wood = anchor_protruding_wood_sfm(d["v"], d["cid"], n_ax, sfm_red)
        tr_v, val_v = select_clean_track_views(v_work, d["inst"], img_by_id, img_dir, sfm_tree, sfm_tracks, rgb_cache, 3, 2)
        if not tr_v or not val_v:
            d["v"] = v_work
            op_stats[gid] = {"id": gid, "cid": d["cid"], "tier": "TRUE_OCCLUDED", "best_vis_view": None}
            continue
        pad = 1.15 if d["cid"] == "SJ-39" else 0.85
        tr_pk = prepare_masked_lineart_views(v_work, tr_v, rgb_cache, img_dir, sfm_occ_sub, sam_amg, vgg_embed, pad_scale=pad)
        val_pk = prepare_masked_lineart_views(v_work, val_v, rgb_cache, img_dir, sfm_occ_sub, sam_amg, vgg_embed, pad_scale=pad)
        if not tr_pk or not val_pk:
            d["v"] = v_work
            op_stats[gid] = {"id": gid, "cid": d["cid"], "tier": "TRUE_OCCLUDED", "best_vis_view": None}
            continue
        op_view_cache[gid] = (tr_pk, val_pk)
        tree_use = sfm_red_tree if d["cid"] in ("SJ-39", "SJ-21") else sfm_tree
        v_fin, _, st = fast_align_detail_masked(v_work, d["f"], t_ax, n_ax, tr_pk, val_pk, tree_use, vgg_embed, 0.45, 0.36, 0.24)
        d["v"] = v_fin
        gate_sfm = st["sfm_med_after"] <= 0.22 or (st["sfm_med_after"] <= st["sfm_med_before"] - 0.04)
        tier = "HIGH" if (gate_sfm and (st["accepted"] or st["val_lineart_after"] >= 0.16 or abs(dn_wood) >= 0.10)) else "NEEDS_REVIEW"
        op_stats[gid] = {"id": gid, "cid": d["cid"], "tier": tier, "best_vis_view": val_pk[0]["im"]["name"], "wood_sfm_dn_m": round(dn_wood, 3), **st}

    # Step 3.5: JOINT 2D-LineArt + 3D-SfM Bounded Shared-Type Uniform Scale s in [0.90, 1.10]
    print("Step 3.5: Joint 2D-LineArt + 3D-SfM bounded shared-type scale [0.90, 1.10]...")
    all_details = {**dg_items, **op_items}
    all_det_views = {**dg_view_cache, **op_view_cache}
    all_det_stats = {**dg_stats, **op_stats}
    type_scale_log = {}
    for cid in sorted({d["cid"] for d in all_details.values()}):
        high_gids = [g for g, d in all_details.items()
                     if d["cid"] == cid and g in all_det_views and all_det_stats[g]["tier"] == "HIGH"]
        if len(high_gids) < 2:
            type_scale_log[cid] = {"scale": 1.0, "accepted": False, "reason": "fewer_than_2_high_instances"}
            continue
        tree_use = sfm_red_tree if cid in ("SJ-39", "SJ-21") else sfm_tree
        pivs = {}
        for g in high_gids:
            _, n_ax = get_tilted_facade_axes(all_details[g]["src"], e_ew, e_ns)
            pivs[g] = bsr.compute_contact_pivot(all_details[g]["v"], cid, outward_normal_xy=n_ax[:2])

        def ev_joint(g, s):
            d = all_details[g]
            vs = bsr.scale_mesh_around_pivot(d["v"], pivs[g], s)
            _, val_pk = all_det_views[g]
            la_s, _, vg_s, _, _ = eval_masked_pack(vs, d["f"], val_pk, vgg_embed, use_vgg=True)
            dd, _ = tree_use.query(vs[:: max(1, len(vs) // 80)], k=1)
            return (la_s + 1.5 * vg_s), float(np.median(dd))

        res = bsr.fit_shared_type_scale(
            ev_joint, high_gids, s_bounds=(0.90, 1.10), n_steps=9,
            reg_lambda=0.45, min_gain=0.025, max_sfm_regress_m=0.012, min_non_regress_frac=0.65,
        )
        type_scale_log[cid] = res.__dict__
        if res.accepted:
            for g, d in all_details.items():
                if d["cid"] == cid:
                    _, n_ax = get_tilted_facade_axes(d["src"], e_ew, e_ns)
                    p = bsr.compute_contact_pivot(d["v"], cid, outward_normal_xy=n_ax[:2])
                    d["v"] = bsr.scale_mesh_around_pivot(d["v"], p, res.scale)
        print(f"  [Shared Scale] {cid:6s} (n={len(high_gids):2d}): s={res.scale:.4f} [{res.reason}]")

    # Step 4: Column heights + 2D multi-view tangent silhouette edge diameter (+/-12%, pooled per zone!)
    print("Step 4: Column heights + 2D tangent-edge per-zone diameter (+/-12%) + finite k=15 metrics...")
    dg_arr = np.array([(zuodou_center_xy(d["v"])[0], zuodou_center_xy(d["v"])[1], float(d["v"][:, 2].min())) for d in dg_items.values()])
    col_stats, zone_diam_ests = {}, {}
    for gid, d in sorted(col_items.items()):
        v = d["v"]
        cx, cy = float(v[:, 0].mean()), float(v[:, 1].mean())
        z_top = float(v[:, 2].max())
        near_dg = dg_arr[np.linalg.norm(dg_arr[:, :2] - np.array([cx, cy]), axis=1) < 2.3]
        tz1 = float(np.median(near_dg[:, 2])) + 0.02 if len(near_dg) >= 1 else None
        if tz1 is None:
            nr = sfm_red[np.linalg.norm(sfm_red[:, :2] - np.array([cx, cy]), axis=1) < 0.7]
            if len(nr) >= 20:
                z_st = float(np.percentile(nr[:, 2], 96))
                if abs(z_st - z_top) < 0.90:
                    tz1 = z_st
        if tz1 is not None and 0.04 < abs(tz1 - z_top) < 1.35:
            v = stretch_column_shaft_to_z1(v, tz1)
        d["v"] = v

        tr_v, val_v = select_clean_track_views(v, d["inst"], img_by_id, img_dir, sfm_tree, sfm_tracks, rgb_cache, 3, 2)
        d["vis_views"] = (tr_v + val_v)[:4]
        if len(d["vis_views"]) >= 2 and col_snap_log.get(gid, {}).get("matched_sfm_cluster", False):
            vg = []
            for im in d["vis_views"][:3]:
                if im["name"] not in edge_cache:
                    bgr = cv2.imread(os.path.join(img_dir, im["name"]))
                    if bgr is not None:
                        if len(edge_cache) > 80:
                            edge_cache.clear()
                        edge_cache[im["name"]] = build_vertical_edge_map(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                if im["name"] in edge_cache:
                    gm, sm = edge_cache[im["name"]]
                    vg.append((im, gm, sm))
            r_cad = 0.5 * float(d["inst"].get("size_m", v[:, 0].max() - v[:, 0].min()))
            shp = "square" if d["cid"] == "column_square" else "round"
            yw = math.radians(1.45 + float(d["inst"].get("yaw_deg", 0.0)))
            de = fit_column_diameter_2d_multiview(np.array([cx, cy]), (float(v[:, 2].min()), float(v[:, 2].max())), r_cad, vg, shape=shp, yaw_rad=yw)
            zone_diam_ests.setdefault(get_column_zone(gid, d["inst"]), []).append(de)

    zone_col_scale = {}
    for zn, ests in sorted(zone_diam_ests.items()):
        acc = [e for e in ests if e["accepted"]]
        if len(acc) >= 2 and len(acc) >= 0.5 * len(ests):
            s_z = float(np.clip(np.median([e["scale_raw"] for e in ests]), 0.88, 1.12))
            zone_col_scale[zn] = round(s_z, 4)
            for gid, d in col_items.items():
                if get_column_zone(gid, d["inst"]) == zn:
                    p = bsr.compute_contact_pivot(d["v"], d["cid"])
                    d["v"] = bsr.scale_mesh_around_pivot(d["v"], p, s_z, s_z=1.0)
        else:
            zone_col_scale[zn] = 1.0
        print(f"  [Col Diam 2D] {zn:18s}: s_r={zone_col_scale[zn]:.4f} ({len(acc)}/{len(ests)} voted)")

    for gid, d in sorted(col_items.items()):
        v = d["v"]
        cx, cy = float(v[:, 0].mean()), float(v[:, 1].mean())
        k15_d, _ = sfm_col_red_xy_tree.query(np.array([cx, cy]), k=15)
        red_xy_med = float(np.median(k15_d))
        zs_samp = np.linspace(float(v[:, 2].min()) + 0.45, float(v[:, 2].max()) - 0.30, 30)
        d3_shaft, _ = sfm_red_tree.query(np.column_stack([np.full(30, cx), np.full(30, cy), zs_samp]), k=1)
        snap_info = col_snap_log.get(gid, {"matched_sfm_cluster": False, "cluster_pts": 0, "shift_m": 0.0, "zone": get_column_zone(gid, d["inst"])})
        vv = d.get("vis_views", [])
        tier = ("HIGH" if (snap_info["matched_sfm_cluster"] or red_xy_med <= 0.15) else "NEEDS_REVIEW") if vv else \
               ("HIGH_SFM_MATCHED" if (snap_info["matched_sfm_cluster"] and red_xy_med <= 0.16) else "TRUE_OCCLUDED")
        col_stats[gid] = {
            "id": gid, "cid": d["cid"], "tier": tier, "best_vis_view": vv[0]["name"] if vv else None,
            "red_sfm_xy_k15_m": round(red_xy_med, 4), "red_sfm_med_m": round(float(np.median(d3_shaft)), 4),
            "zone_diam_scale": zone_col_scale.get(get_column_zone(gid, d["inst"]), 1.0), **snap_info,
        }

    # Export OBJ + JSON report
    all_nodes = {**col_items, **dg_items, **op_items}
    all_stats = {**col_stats, **dg_stats, **op_stats}
    obj_out = os.path.join(out_dir, "stage3_facade_refined.obj")
    v_off = 0
    with open(obj_out, "w", encoding="utf-8") as fo:
        fo.write("# Stage 3 v10.2 UNIFIED FACADE (Official 2018 CAD + Ring Consensus + Joint 2D/3D Bounded Scale)\n")
        for gid in sorted(all_nodes):
            d = all_nodes[gid]
            for x, y, z in d["v"]:
                fo.write(f"v {x:.5f} {y:.5f} {z:.5f}\n")
            fo.write(f"g {gid}\n")
            for a, b, c in d["f"]:
                fo.write(f"f {a+1+v_off} {b+1+v_off} {c+1+v_off}\n")
            v_off += len(d["v"])

    tiers = Counter(s["tier"] for s in all_stats.values())
    rep = {
        "version": "v10.2",
        "elapsed_sec": round(time.time() - t0, 1),
        "total_facade_components": len(all_nodes),
        "tier_breakdown": dict(tiers),
        "row_ring_consensus": {str(k): {"z_row_m": round(z, 4), "dn_m": round(dn, 4), "mode": m} for k, (z, dn, m) in row_params.items()},
        "shared_type_scales": type_scale_log,
        "zone_column_diameter_scales": zone_col_scale,
        "items": list(all_stats.values()),
    }
    with open(os.path.join(out_dir, "stage3_v10_2_facade_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(f"Done Stage 3 v10.2! {dict(tiers)} | Elapsed: {time.time()-t0:.1f}s -> {obj_out}")


if __name__ == "__main__":
    run_gpu_pipeline()
