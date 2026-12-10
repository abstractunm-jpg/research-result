#!/usr/bin/env python3
"""
Test VGG-16 (Conv3_3) deep feature matching on NATIVE high-resolution lossless PNG elevations:
  east/west:  1852 x 1232 (1.81x native sharp resolution vs 1024px JPG)
  south/north: 2848 x 1230 (2.78x native sharp resolution vs 1024px JPG)
"""

import json
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as models
from PIL import Image, ImageDraw

from benchmark_all_19_matching import COMPONENTS, ELEVS, PX_PER_SHEET_MM_150

HD_FILES = {
    "east":  "cad_3view_demo/elevations_hd/east.png",
    "west":  "cad_3view_demo/elevations_hd/west.png",
    "south": "cad_3view_demo/elevations_hd/south.png",
    "north": "cad_3view_demo/elevations_hd/north.png",
}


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

    # Load HD elevations & rescale calibration strictly by (W_hd/W_low, H_hd/H_low)
    hd_elevs = {}
    for ename, path in HD_FILES.items():
        g_low = cv2.imread(ELEVS[ename]["file"], cv2.IMREAD_GRAYSCALE)
        g_hd = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        rx = g_hd.shape[1] / g_low.shape[1]
        ry = g_hd.shape[0] / g_low.shape[0]
        cfg = ELEVS[ename]
        hd_cfg = {
            "u0": cfg["u0"] * rx, "sh": cfg["sh"] * rx,
            "v0": cfg["v0"] * ry, "sv": cfg["sv"] * ry,
            "u_rng": (int(cfg["u_rng"][0] * rx), int(cfg["u_rng"][1] * rx)),
        }
        print(f"Loaded HD {ename:5s}: {g_hd.shape[1]}x{g_hd.shape[0]} (scale {rx:.2f}x, {hd_cfg['sh']:.1f} px/m)")
        feat = extract_vgg_feat(net, g_hd)
        hd_elevs[ename] = {"gray": g_hd, "feat": feat, "cfg": hd_cfg, "path": path}

    # Load all 19 templates
    templates = {}
    for cid, page, name, sc, box, zband, exp, mir in COMPONENTS:
        g = cv2.imread(f"cad_3view_demo/templates/{cid}.png", cv2.IMREAD_GRAYSCALE)
        px_per_m_detail = (1000.0 / sc) * PX_PER_SHEET_MM_150
        templates[cid] = {"gray": g, "w_m": g.shape[1] / px_per_m_detail, "h_m": g.shape[0] / px_per_m_detail}

    # Load previous 1x low-res VGG results for side-by-side comparison
    with open("cad_3view_demo/existing_methods_report.json", "r", encoding="utf-8") as f:
        prev_vgg = json.load(f)["vgg16"]

    results = {}
    print("\nComponent      | LowRes-VGG (E/S/N/W)     | NativeHD-VGG (E/S/N/W)   | HD tmpl_px(E/S)")
    print("-" * 92)
    for cid, page, name, sc, box, zband, exp, mir in COMPONENTS:
        tinfo = templates[cid]
        res = {}
        for ename in ("east", "south", "north", "west"):
            ed = hd_elevs[ename]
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

            dets = [(s, u * stride, v * stride, False)
                    for s, u, v in cosine_match_2d(ed["feat"], ft, v_top, v_bot, u_min, u_max)]
            if mir:
                ft_f = extract_vgg_feat(net, cv2.flip(t_rs, 1))
                dets += [(s, u * stride, v * stride, True)
                         for s, u, v in cosine_match_2d(ed["feat"], ft_f, v_top, v_bot, u_min, u_max)]
                dets.sort(reverse=True)
                merged = []
                for s, u, v, fl in dets:
                    if all(abs(u - mu) >= max(14, int(tw*0.7)) or abs(v - mv) >= max(14, int(th*0.7)) for _, mu, mv, _ in merged):
                        merged.append((s, u, v, fl))
                dets = merged

            res[ename] = {
                "tmpl_px": [tw, th],
                "top1": round(dets[0][0], 3) if dets else 0.0,
                "dets": [{"score": round(s, 3), "u": int(u), "v": int(v), "flip": fl} for s, u, v, fl in dets[:12]]
            }
        results[cid] = res
        ls = "/".join(f"{prev_vgg[cid][e]['top1']:.2f}" for e in ("east", "south", "north", "west"))
        hs = "/".join(f"{res[e]['top1']:.2f}" for e in ("east", "south", "north", "west"))
        tpx = f"{res['east']['tmpl_px'][0]}x{res['east']['tmpl_px'][1]} / {res['south']['tmpl_px'][0]}x{res['south']['tmpl_px'][1]}"
        print(f"{cid} {name:10s} | {ls:24s} | {hs:24s} | {tpx}")

    with open("cad_3view_demo/vgg_hd_report.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Render HD visual audits
    os.makedirs("cad_3view_demo/match_vis_vgg16_hd", exist_ok=True)
    PALETTE = [
        (225, 30, 30), (25, 110, 225), (20, 165, 65), (215, 125, 10),
        (155, 40, 200), (0, 165, 165), (210, 30, 130), (110, 80, 30)
    ]
    for ename in ("east", "south", "north", "west"):
        rgb = Image.open(HD_FILES[ename]).convert("RGB")
        draw = ImageDraw.Draw(rgb)
        c_idx = 0
        legend = []
        for cid, page, name, sc, box, zband, exp, mir in COMPONENTS:
            m = results[cid][ename]
            is_exp = ename in exp
            dets = [d for d in m["dets"] if (is_exp and d["score"] >= 0.45) or (not is_exp and d["score"] >= 0.55)]
            if not dets:
                continue
            col = PALETTE[c_idx % len(PALETTE)]
            c_idx += 1
            tw, th = m["tmpl_px"]
            for d in dets[:10]:
                u, v = d["u"], d["v"]
                draw.rectangle([u, v, u + tw, v + th], outline=col, width=3 if is_exp else 2)
                draw.text((u + 3, max(2, v - 14)), f"{cid}{'*' if d['flip'] else ''}:{d['score']:.2f}", fill=col)
            legend.append((col, f"{cid}({'EXP' if is_exp else 'FP'}):{m['top1']:.2f}(n={len(dets)})"))

        # Resize to ~1400px width for fast crisp viewing while keeping legend
        scale_v = 1400.0 / rgb.width
        rgb_s = rgb.resize((1400, int(rgb.height * scale_v)), Image.Resampling.LANCZOS)
        lh = max(40, 20 * ((len(legend) + 3) // 4) + 16)
        out = Image.new("RGB", (rgb_s.width, rgb_s.height + lh), (255, 255, 255))
        out.paste(rgb_s, (0, 0))
        d2 = ImageDraw.Draw(out)
        d2.rectangle([0, rgb_s.height, rgb_s.width, rgb_s.height + lh], fill=(244, 246, 250))
        for i, (col, txt) in enumerate(legend):
            lx = 14 + (i % 4) * (rgb_s.width // 4)
            ly = rgb_s.height + 10 + (i // 4) * 20
            d2.rectangle([lx, ly + 2, lx + 12, ly + 14], fill=col)
            d2.text((lx + 18, ly), txt, fill=(25, 30, 40))
        out.save(f"cad_3view_demo/match_vis_vgg16_hd/audit_{ename}.png")
    print("\nSaved Native HD VGG-16 visual audits in cad_3view_demo/match_vis_vgg16_hd/")


if __name__ == "__main__":
    main()
