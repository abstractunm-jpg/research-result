#!/usr/bin/env python3
"""
Benchmark of Existing Methods on all 19 Ancient Architecture Detail Drawings (SJ-21..SJ-39):
  1. SIFT + Ratio Test + RANSAC (OpenCV classic local keypoint matching, rotation/scale invariant)
  2. HOG (Histogram of Oriented Gradients) sliding-window cosine similarity (skimage)
  3. VGG-16 Deep Feature Matching (Conv3_3 pre-trained deep features, QATM/DDIS-style correlation)
Evaluated across East, South, North, West elevations (with mirror support where applicable).
"""

import json
import math
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as models
from skimage.feature import hog
from PIL import Image, ImageDraw

from benchmark_all_19_matching import COMPONENTS, ELEVS, PX_PER_SHEET_MM_150


def load_elevs():
    data = {}
    for ename, cfg in ELEVS.items():
        img = cv2.imread(cfg["file"], cv2.IMREAD_GRAYSCALE)
        data[ename] = {"gray": img, "H": img.shape[0], "W": img.shape[1], "cfg": cfg}
    return data


# ---------------------------------------------------------------------------
# Method 1: SIFT + Lowe Ratio + RANSAC (OpenCV)
# ---------------------------------------------------------------------------
def run_sift_eval(templates, elevs):
    sift = cv2.SIFT_create(nfeatures=2500)
    bf = cv2.BFMatcher(cv2.NORM_L2)

    # Precompute SIFT on elevations
    elev_kp_des = {}
    for ename, ed in elevs.items():
        kp, des = sift.detectAndCompute(ed["gray"], None)
        elev_kp_des[ename] = (kp, des)

    results = {}
    for cid, page, name, sc, box, zband, exp, mir in COMPONENTS:
        t_gray = templates[cid]["gray"]
        # Downscale detail template to ~2x elevation resolution for SIFT stability
        kp_t, des_t = sift.detectAndCompute(t_gray, None)
        res = {}
        for ename, ed in elevs.items():
            kp_e, des_e = elev_kp_des[ename]
            if des_t is None or des_e is None or len(kp_t) < 4 or len(kp_e) < 4:
                res[ename] = {"good_matches": 0, "inliers": 0, "bbox": None}
                continue
            matches = bf.knnMatch(des_t, des_e, k=2)
            good = [m for m, n in matches if m.distance < 0.75 * n.distance]
            inliers = 0
            bbox = None
            if len(good) >= 6:
                src_pts = np.float32([kp_t[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp_e[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                if mask is not None and M is not None:
                    inliers = int(mask.sum())
                    if inliers >= 6:
                        h_t, w_t = t_gray.shape
                        corners = np.float32([[0, 0], [w_t, 0], [w_t, h_t], [0, h_t]]).reshape(-1, 1, 2)
                        proj = cv2.perspectiveTransform(corners, M).reshape(-1, 2)
                        x0, y0 = proj[:, 0].min(), proj[:, 1].min()
                        x1, y1 = proj[:, 0].max(), proj[:, 1].max()
                        # Sanity check box size
                        if 8 < (x1 - x0) < ed["W"] * 0.8 and 8 < (y1 - y0) < ed["H"] * 0.8:
                            bbox = [int(x0), int(y0), int(x1), int(y1)]
                        else:
                            inliers = 0
            res[ename] = {"good_matches": len(good), "inliers": inliers, "bbox": bbox}
        results[cid] = res
    return results


# ---------------------------------------------------------------------------
# Method 2: HOG Feature Map + Cosine Cross-Correlation (skimage + PyTorch F.conv2d)
# ---------------------------------------------------------------------------
def compute_hog_map(gray, cell=4):
    # Invert so ink is bright
    inv = 255.0 - gray.astype(np.float32)
    feat = hog(inv, orientations=8, pixels_per_cell=(cell, cell),
               cells_per_block=(1, 1), feature_vector=False, channel_axis=None)
    # shape: (Hc, Wc, 1, 1, 8) -> (8, Hc, Wc)
    f = feat[:, :, 0, 0, :].transpose(2, 0, 1).astype(np.float32)
    return torch.from_numpy(f).unsqueeze(0)  # (1, 8, Hc, Wc)


def cosine_match_2d(feat_e, feat_t, v_top_c, v_bot_c, u_min_c, u_max_c):
    _, C, He, We = feat_e.shape
    _, _, Ht, Wt = feat_t.shape
    v0 = max(0, v_top_c)
    v1 = min(He, v_bot_c)
    u0 = max(0, u_min_c)
    u1 = min(We, u_max_c)
    if v1 - v0 < Ht or u1 - u0 < Wt or Ht < 1 or Wt < 1:
        return []
    sub = feat_e[:, :, v0:v1, u0:u1]
    t_norm = torch.sqrt((feat_t ** 2).sum()) + 1e-6
    # Cross-correlation
    dot = F.conv2d(sub, feat_t)  # (1, 1, H_out, W_out)
    ones = torch.ones_like(feat_t)
    e_sq = F.conv2d(sub ** 2, ones)
    score_map = (dot / (t_norm * torch.sqrt(e_sq + 1e-6)))[0, 0].numpy()

    # Extract top peaks with NMS
    flat_idx = np.argsort(score_map.ravel())[::-1]
    h_o, w_o = score_map.shape
    min_du = max(2, int(Wt * 0.7))
    min_dv = max(2, int(Ht * 0.7))
    dets = []
    for idx in flat_idx[:400]:
        r, c = divmod(int(idx), w_o)
        sc = float(score_map[r, c])
        if sc < 0.25:
            break
        if all(abs(c - dc) >= min_du or abs(r - dr) >= min_dv for _, dc, dr in dets):
            dets.append((sc, c + u0, r + v0))
        if len(dets) >= 12:
            break
    return dets


def run_hog_eval(templates, elevs, cell=4):
    elev_feats = {ename: compute_hog_map(ed["gray"], cell=cell) for ename, ed in elevs.items()}
    results = {}
    for cid, page, name, sc, box, zband, exp, mir in COMPONENTS:
        tinfo = templates[cid]
        res = {}
        for ename, ed in elevs.items():
            cfg = ed["cfg"]
            tw = max(cell * 2, int(round(tinfo["w_m"] * cfg["sh"])))
            th = max(cell * 2, int(round(tinfo["h_m"] * cfg["sv"])))
            # Pre-thicken thin CAD lines before heavy downscale
            src = tinfo["gray"]
            ratio = src.shape[1] / max(1, tw)
            if ratio > 6:
                src = cv2.erode(src, np.ones((3, 3), np.uint8), iterations=1)
            t_rs = cv2.resize(src, (tw, th), interpolation=cv2.INTER_AREA)
            ft = compute_hog_map(t_rs, cell=cell)

            v_top = int((cfg["v0"] - (zband[1] + 0.6) * cfg["sv"]) // cell)
            v_bot = int((cfg["v0"] - (zband[0] - 0.6) * cfg["sv"]) // cell) + 1
            u_min = int(cfg["u_rng"][0] // cell)
            u_max = int(cfg["u_rng"][1] // cell)

            dets = [(s, u * cell, v * cell, False) for s, u, v in cosine_match_2d(elev_feats[ename], ft, v_top, v_bot, u_min, u_max)]
            if mir:
                ft_f = compute_hog_map(cv2.flip(t_rs, 1), cell=cell)
                dets += [(s, u * cell, v * cell, True) for s, u, v in cosine_match_2d(elev_feats[ename], ft_f, v_top, v_bot, u_min, u_max)]
                dets.sort(reverse=True)
                merged = []
                for s, u, v, fl in dets:
                    if all(abs(u - mu) >= max(10, int(tw*0.7)) or abs(v - mv) >= max(10, int(th*0.7)) for _, mu, mv, _ in merged):
                        merged.append((s, u, v, fl))
                dets = merged

            res[ename] = {
                "tmpl_px": [tw, th],
                "top1": round(dets[0][0], 3) if dets else 0.0,
                "dets": [{"score": round(s, 3), "u": int(u), "v": int(v), "flip": fl} for s, u, v, fl in dets[:6]]
            }
        results[cid] = res
    return results


# ---------------------------------------------------------------------------
# Method 3: VGG-16 Pre-trained Deep Feature Matching (Conv3_3, stride=4)
# ---------------------------------------------------------------------------
def load_vgg16_conv3():
    vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    # features[:16] -> up to conv3_3 (ReLU), spatial stride = 4 (2 maxpools)
    net = vgg.features[:16].eval()
    return net


@torch.no_grad()
def extract_vgg_feat(net, gray):
    rgb = np.stack([gray, gray, gray], axis=0).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    x = torch.from_numpy((rgb - mean) / std).unsqueeze(0)
    f = net(x)
    # L2-normalize per spatial pixel (standard in deep feature matching / DDIS / QATM)
    f = F.normalize(f, p=2, dim=1)
    return f  # (1, 256, H/4, W/4)


def run_vgg_eval(templates, elevs):
    net = load_vgg16_conv3()
    stride = 4
    elev_feats = {ename: extract_vgg_feat(net, ed["gray"]) for ename, ed in elevs.items()}

    results = {}
    for cid, page, name, sc, box, zband, exp, mir in COMPONENTS:
        tinfo = templates[cid]
        res = {}
        for ename, ed in elevs.items():
            cfg = ed["cfg"]
            tw = max(stride * 2, int(round(tinfo["w_m"] * cfg["sh"])))
            th = max(stride * 2, int(round(tinfo["h_m"] * cfg["sv"])))
            src = tinfo["gray"]
            ratio = src.shape[1] / max(1, tw)
            if ratio > 6:
                src = cv2.erode(src, np.ones((3, 3), np.uint8), iterations=1)
            t_rs = cv2.resize(src, (tw, th), interpolation=cv2.INTER_AREA)
            ft = extract_vgg_feat(net, t_rs)

            v_top = int((cfg["v0"] - (zband[1] + 0.6) * cfg["sv"]) // stride)
            v_bot = int((cfg["v0"] - (zband[0] - 0.6) * cfg["sv"]) // stride) + 1
            u_min = int(cfg["u_rng"][0] // stride)
            u_max = int(cfg["u_rng"][1] // stride)

            dets = [(s, u * stride, v * stride, False) for s, u, v in cosine_match_2d(elev_feats[ename], ft, v_top, v_bot, u_min, u_max)]
            if mir:
                ft_f = extract_vgg_feat(net, cv2.flip(t_rs, 1))
                dets += [(s, u * stride, v * stride, True) for s, u, v in cosine_match_2d(elev_feats[ename], ft_f, v_top, v_bot, u_min, u_max)]
                dets.sort(reverse=True)
                merged = []
                for s, u, v, fl in dets:
                    if all(abs(u - mu) >= max(10, int(tw*0.7)) or abs(v - mv) >= max(10, int(th*0.7)) for _, mu, mv, _ in merged):
                        merged.append((s, u, v, fl))
                dets = merged

            res[ename] = {
                "tmpl_px": [tw, th],
                "top1": round(dets[0][0], 3) if dets else 0.0,
                "dets": [{"score": round(s, 3), "u": int(u), "v": int(v), "flip": fl} for s, u, v, fl in dets[:6]]
            }
        results[cid] = res
    return results


def render_method_audits(method_name, method_res, elevs, thresh_exp=0.45, thresh_fp=0.58):
    os.makedirs(f"cad_3view_demo/match_vis_{method_name}", exist_ok=True)
    PALETTE = [
        (225, 30, 30), (25, 110, 225), (20, 165, 65), (215, 125, 10),
        (155, 40, 200), (0, 165, 165), (210, 30, 130), (110, 80, 30)
    ]
    for ename in ("east", "south", "north", "west"):
        rgb = Image.open(ELEVS[ename]["file"]).convert("RGB")
        draw = ImageDraw.Draw(rgb)
        c_idx = 0
        legend = []
        for cid, page, name, sc, box, zband, exp, mir in COMPONENTS:
            m = method_res[cid][ename]
            is_exp = ename in exp
            dets = [d for d in m["dets"] if (is_exp and d["score"] >= thresh_exp) or (not is_exp and d["score"] >= thresh_fp)]
            if not dets:
                continue
            col = PALETTE[c_idx % len(PALETTE)]
            c_idx += 1
            tw, th = m["tmpl_px"]
            for d in dets[:5]:
                u, v = d["u"], d["v"]
                draw.rectangle([u, v, u + tw, v + th], outline=col, width=2 if is_exp else 1)
                draw.text((u + 2, max(2, v - 11)), f"{cid}{'*' if d['flip'] else ''}:{d['score']:.2f}", fill=col)
            legend.append((col, f"{cid}({'EXP' if is_exp else 'FP'}):{m['top1']:.2f}"))

        lh = max(36, 18 * ((len(legend) + 3) // 4) + 14)
        out = Image.new("RGB", (rgb.width, rgb.height + lh), (255, 255, 255))
        out.paste(rgb, (0, 0))
        d2 = ImageDraw.Draw(out)
        d2.rectangle([0, rgb.height, rgb.width, rgb.height + lh], fill=(244, 246, 250))
        for i, (col, txt) in enumerate(legend):
            lx = 10 + (i % 4) * (rgb.width // 4)
            ly = rgb.height + 8 + (i // 4) * 18
            d2.rectangle([lx, ly + 2, lx + 10, ly + 12], fill=col)
            d2.text((lx + 14, ly), txt, fill=(25, 30, 40))
        out.save(f"cad_3view_demo/match_vis_{method_name}/audit_{ename}.png")


def main():
    elevs = load_elevs()
    # Load already-extracted 19 templates
    templates = {}
    for cid, page, name, sc, box, zband, exp, mir in COMPONENTS:
        g = cv2.imread(f"cad_3view_demo/templates/{cid}.png", cv2.IMREAD_GRAYSCALE)
        px_per_m_detail = (1000.0 / sc) * PX_PER_SHEET_MM_150
        templates[cid] = {"gray": g, "w_m": g.shape[1] / px_per_m_detail, "h_m": g.shape[0] / px_per_m_detail}

    print("=== [1/3] Running SIFT + Ratio + RANSAC ===")
    sift_res = run_sift_eval(templates, elevs)
    sift_hits = sum(1 for cid, _, _, _, _, _, exp, _ in COMPONENTS for e in exp if sift_res[cid][e]["inliers"] >= 8)
    print(f"SIFT total valid homography hits (>=8 inliers on expected elevs): {sift_hits}")

    print("=== [2/3] Running HOG Feature Cosine Matching ===")
    hog_res = run_hog_eval(templates, elevs, cell=4)

    print("=== [3/3] Running VGG-16 (Conv3_3) Deep Feature Matching ===")
    vgg_res = run_vgg_eval(templates, elevs)

    # Print side-by-side summary table
    print("\nComponent      | SIFT(max_inl) | HOG(E/S/N/W)              | VGG16(E/S/N/W)")
    print("-" * 85)
    for cid, page, name, sc, box, zband, exp, mir in COMPONENTS:
        max_inl = max(sift_res[cid][e]["inliers"] for e in ("east", "south", "north", "west"))
        hs = "/".join(f"{hog_res[cid][e]['top1']:.2f}" for e in ("east", "south", "north", "west"))
        vs = "/".join(f"{vgg_res[cid][e]['top1']:.2f}" for e in ("east", "south", "north", "west"))
        print(f"{cid} {name:10s} | {max_inl:13d} | {hs:25s} | {vs}")

    with open("cad_3view_demo/existing_methods_report.json", "w", encoding="utf-8") as f:
        json.dump({"sift": sift_res, "hog": hog_res, "vgg16": vgg_res}, f, ensure_ascii=False, indent=2)

    render_method_audits("hog", hog_res, elevs, thresh_exp=0.45, thresh_fp=0.58)
    render_method_audits("vgg16", vgg_res, elevs, thresh_exp=0.55, thresh_fp=0.68)
    print("\nSaved visual audits in cad_3view_demo/match_vis_hog/ and cad_3view_demo/match_vis_vgg16/")


if __name__ == "__main__":
    main()
