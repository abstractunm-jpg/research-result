#!/usr/bin/env python3
"""
Experiment: Does upscaling the elevation drawing (2x / 3x) fix VGG-16 (Conv3_3) matching
on small components (SJ-30..SJ-35 dougong, SJ-39 pishui) and fine-grid circular windows (SJ-26/27)?
Tests East (Baoxia), South (Front+Rear), and West (negative control: no dougong, no circular windows).
"""

import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as models
from PIL import Image, ImageDraw

from benchmark_all_19_matching import COMPONENTS, ELEVS, PX_PER_SHEET_MM_150

TARGET_IDS = {"SJ-26", "SJ-27", "SJ-30", "SJ-31", "SJ-32", "SJ-33", "SJ-34", "SJ-35", "SJ-39"}
TEST_ELEVS = ("east", "south", "west")  # west = negative control!


@torch.no_grad()
def extract_vgg_feat(net, gray):
    rgb = np.stack([gray, gray, gray], axis=0).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    x = torch.from_numpy((rgb - mean) / std).unsqueeze(0)
    return F.normalize(net(x), p=2, dim=1)


def cosine_match_2d(feat_e, feat_t, v0, v1, u0, u1):
    _, C, He, We = feat_e.shape
    _, _, Ht, Wt = feat_t.shape
    v0, v1 = max(0, v0), min(He, v1)
    u0, u1 = max(0, u0), min(We, u1)
    if v1 - v0 < Ht or u1 - u0 < Wt or Ht < 1 or Wt < 1:
        return []
    sub = feat_e[:, :, v0:v1, u0:u1]
    t_norm = torch.sqrt((feat_t ** 2).sum()) + 1e-6
    dot = F.conv2d(sub, feat_t)
    e_sq = F.conv2d(sub ** 2, torch.ones_like(feat_t))
    score_map = (dot / (t_norm * torch.sqrt(e_sq + 1e-6)))[0, 0].numpy()

    flat_idx = np.argsort(score_map.ravel())[::-1]
    h_o, w_o = score_map.shape
    min_du = max(2, int(Wt * 0.7))
    min_dv = max(2, int(Ht * 0.7))
    dets = []
    for idx in flat_idx[:500]:
        r, c = divmod(int(idx), w_o)
        sc = float(score_map[r, c])
        if sc < 0.25:
            break
        if all(abs(c - dc) >= min_du or abs(r - dr) >= min_dv for _, dc, dr in dets):
            dets.append((sc, c + u0, r + v0))
        if len(dets) >= 24:
            break
    return dets


def main():
    vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    net = vgg.features[:16].eval()  # Conv3_3, stride=4
    stride = 4

    # Load templates
    templates = {}
    target_comps = [c for c in COMPONENTS if c[0] in TARGET_IDS]
    for cid, page, name, sc, box, zband, exp, mir in target_comps:
        g = cv2.imread(f"cad_3view_demo/templates/{cid}.png", cv2.IMREAD_GRAYSCALE)
        px_per_m_detail = (1000.0 / sc) * PX_PER_SHEET_MM_150
        templates[cid] = {"gray": g, "w_m": g.shape[1] / px_per_m_detail, "h_m": g.shape[0] / px_per_m_detail}

    # Test upscale factors: 1x, 2x, 3x
    all_scores = {cid: {} for cid, *_ in target_comps}
    vis_3x = {}  # Store 3x detections for visual audit

    for up in (1, 2, 3):
        print(f"\n--- Running VGG-16 (Conv3_3) at {up}x Upscale ---")
        elev_feats = {}
        for ename in TEST_ELEVS:
            cfg = ELEVS[ename]
            g = cv2.imread(cfg["file"], cv2.IMREAD_GRAYSCALE)
            if up > 1:
                g_up = cv2.resize(g, (g.shape[1] * up, g.shape[0] * up), interpolation=cv2.INTER_CUBIC)
            else:
                g_up = g
            elev_feats[ename] = extract_vgg_feat(net, g_up)

        for cid, page, name, sc, box, zband, exp, mir in target_comps:
            tinfo = templates[cid]
            row_scores = {}
            for ename in TEST_ELEVS:
                cfg = ELEVS[ename]
                tw = max(stride * 2, int(round(tinfo["w_m"] * cfg["sh"] * up)))
                th = max(stride * 2, int(round(tinfo["h_m"] * cfg["sv"] * up)))
                src = tinfo["gray"]
                ratio = src.shape[1] / max(1, tw)
                if ratio > 6:
                    src = cv2.erode(src, np.ones((3, 3), np.uint8), iterations=1)
                t_rs = cv2.resize(src, (tw, th), interpolation=cv2.INTER_AREA)
                ft = extract_vgg_feat(net, t_rs)

                v_top = int(((cfg["v0"] - (zband[1] + 0.6) * cfg["sv"]) * up) // stride)
                v_bot = int(((cfg["v0"] - (zband[0] - 0.6) * cfg["sv"]) * up) // stride) + 1
                u_min = int((cfg["u_rng"][0] * up) // stride)
                u_max = int((cfg["u_rng"][1] * up) // stride)

                dets = [(s, u * stride / up, v * stride / up, False)
                        for s, u, v in cosine_match_2d(elev_feats[ename], ft, v_top, v_bot, u_min, u_max)]
                if mir:
                    ft_f = extract_vgg_feat(net, cv2.flip(t_rs, 1))
                    dets += [(s, u * stride / up, v * stride / up, True)
                             for s, u, v in cosine_match_2d(elev_feats[ename], ft_f, v_top, v_bot, u_min, u_max)]
                    dets.sort(reverse=True)
                    merged = []
                    tw1, th1 = tw / up, th / up
                    for s, u, v, fl in dets:
                        if all(abs(u - mu) >= max(10, tw1*0.7) or abs(v - mv) >= max(10, th1*0.7) for _, mu, mv, _ in merged):
                            merged.append((s, u, v, fl))
                    dets = merged

                top1 = dets[0][0] if dets else 0.0
                row_scores[ename] = round(top1, 3)
                if up == 3:
                    vis_3x[(cid, ename)] = (tw / up, th / up, dets)
            all_scores[cid][up] = row_scores

    # Print comparison table (East / South / West-NegCtrl across 1x, 2x, 3x)
    print("\nComponent      | 1x (E/S/W_neg)   | 2x (E/S/W_neg)   | 3x (E/S/W_neg)")
    print("-" * 72)
    for cid, page, name, sc, box, zband, exp, mir in target_comps:
        s1 = "/".join(f"{all_scores[cid][1][e]:.2f}" for e in TEST_ELEVS)
        s2 = "/".join(f"{all_scores[cid][2][e]:.2f}" for e in TEST_ELEVS)
        s3 = "/".join(f"{all_scores[cid][3][e]:.2f}" for e in TEST_ELEVS)
        print(f"{cid} {name:10s} | {s1:16s} | {s2:16s} | {s3}")

    # Render clean visual audit for 3x on East (SJ-30, SJ-32, SJ-39) and South (SJ-26, SJ-33, SJ-34)
    os.makedirs("cad_3view_demo/match_vis_vgg16_3x", exist_ok=True)
    def draw_audit(ename, cids_show, out_name, thresh=0.45):
        rgb = Image.open(ELEVS[ename]["file"]).convert("RGB")
        draw = ImageDraw.Draw(rgb)
        cols = [(230, 25, 25), (25, 100, 225), (20, 165, 65), (215, 120, 10)]
        for ci, cid in enumerate(cids_show):
            tw, th, dets = vis_3x[(cid, ename)]
            col = cols[ci % len(cols)]
            for s, u, v, fl in dets[:18]:
                if s < thresh:
                    continue
                draw.rectangle([u, v, u + tw, v + th], outline=col, width=2)
                draw.text((u + 1, max(2, v - 11)), f"{cid}:{s:.2f}", fill=col)
        rgb.save(f"cad_3view_demo/match_vis_vgg16_3x/{out_name}")

    draw_audit("east",  ["SJ-30", "SJ-39"], "east_3x_sj30_sj39.png", thresh=0.48)
    draw_audit("south", ["SJ-26", "SJ-33", "SJ-34"], "south_3x_sj26_sj33_sj34.png", thresh=0.45)
    draw_audit("west",  ["SJ-30", "SJ-33", "SJ-26"], "west_3x_neg_control.png", thresh=0.45)
    print("\nSaved 3x visual audits in cad_3view_demo/match_vis_vgg16_3x/")


if __name__ == "__main__":
    main()
