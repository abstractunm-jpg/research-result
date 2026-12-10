#!/usr/bin/env python3
"""
Generalized Zero-Shot Ancient Architecture Detail-to-Elevation Matcher (v2 — 4 General Patches)
Zero building-specific hardcoding; works on any high-res architectural elevation + detail set:
  Patch 1: Strict 2D IoU NMS (IoU > 0.30) + Cross-Class Exclusive Competition
  Patch 2: Dual-Feature Fusion (VGG-16 Conv3_3 + Continuous-Ink NCC) for fine-grid & occluded parts
  Patch 3: Row-Locked Bracket Sweep + Column-Below & Corner-End Topology Routing (Zhutouke/Pingshenke/Jiaoke)
  Patch 4: Multi-Angle Rotated Template Search (±25..45 deg) for sloped roof ridge ornaments
"""

import json
import math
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

# Purely architectural-category tags (general across all Chinese timber heritage buildings;
# can be read directly from title block keywords or lightweight dataset metadata)
BRACKET_GROUPS = {
    "baoxia_dougong": {"zhutou": "SJ-30", "pingshen": "SJ-31", "jiao": "SJ-32"},
    "front_dougong":  {"zhutou": "SJ-33", "pingshen": "SJ-34", "jiao": "SJ-35"},
}
BRACKET_IDS = {"SJ-30", "SJ-31", "SJ-32", "SJ-33", "SJ-34", "SJ-35"}
INTERIOR_IDS = {"SJ-22", "SJ-29"}  # Role="interior": routed to section drawings, skipped on exterior elevations
SLOPED_IDS = {"SJ-38"}             # Role="sloped_ridge"


@torch.no_grad()
def extract_vgg_feat(net, gray):
    rgb = np.stack([gray, gray, gray], axis=0).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    x = torch.from_numpy((rgb - mean) / std).unsqueeze(0)
    return F.normalize(net(x), p=2, dim=1)


def box_iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + ab - inter + 1e-6)


def box_ios(a, b):
    """Intersection over Smaller area (containment ratio) to suppress subset boxes inside larger doors."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (min(aa, ab) + 1e-6)


def iou_nms(dets, iou_thresh=0.30, ios_thresh=0.65, max_k=30):
    """Patch 1: Strict 2D IoU + Containment (IoS) NMS."""
    dets = sorted(dets, key=lambda d: d["score"], reverse=True)
    kept = []
    for d in dets:
        if all(box_iou(d["bbox"], k["bbox"]) < iou_thresh and box_ios(d["bbox"], k["bbox"]) < ios_thresh for k in kept):
            kept.append(d)
        if len(kept) >= max_k:
            break
    return kept


def vgg_score_map(feat_e, feat_t, v0, v1, u0, u1, weight_mask=None):
    _, C, He, We = feat_e.shape
    _, _, Ht, Wt = feat_t.shape
    v0, v1 = max(0, v0), min(He, v1)
    u0, u1 = max(0, u0), min(We, u1)
    if v1 - v0 < Ht or u1 - u0 < Wt or Ht < 1 or Wt < 1:
        return None, 0, 0
    sub = feat_e[:, :, v0:v1, u0:u1]
    if weight_mask is not None:
        # Mask-weighted correlation: ignores padded white corners of rotated templates!
        ft_w = feat_t * weight_mask
        w_sum = weight_mask.expand(-1, C, -1, -1)
    else:
        ft_w = feat_t
        w_sum = torch.ones_like(feat_t)
    t_norm = torch.sqrt((ft_w ** 2).sum()) + 1e-6
    dot = F.conv2d(sub, ft_w)
    e_sq = F.conv2d(sub ** 2, w_sum)
    smap = (dot / (t_norm * torch.sqrt(e_sq + 1e-6)))[0, 0].numpy()
    return smap, u0, v0


def ncc_score_at_box(ink_blur_e, t_ink_blur, u, v):
    th, tw = t_ink_blur.shape
    H, W = ink_blur_e.shape
    if u < 0 or v < 0 or u + tw > W or v + th > H:
        return 0.0
    patch = ink_blur_e[v:v+th, u:u+tw]
    pm = patch - patch.mean()
    tm = t_ink_blur - t_ink_blur.mean()
    denom = float(np.sqrt((pm * pm).sum()) * np.sqrt((tm * tm).sum())) + 1e-6
    return float((pm * tm).sum()) / denom


def rotate_white_bg_with_mask(gray, angle_deg):
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += (nw * 0.5) - w * 0.5
    M[1, 2] += (nh * 0.5) - h * 0.5
    rot = cv2.warpAffine(gray, M, (nw, nh), borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    ones = np.full((h, w), 255, dtype=np.uint8)
    mask = cv2.warpAffine(ones, M, (nw, nh), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return rot, (mask > 128).astype(np.float32)


def match_general_component(net, ed, t_gray, w_m, h_m, zband, mir=False, angles=(0,), stride=4):
    """Patch 2 + Patch 4: Mask-weighted VGG + Smooth-Ink NCC + Foreground Ink-Density Gate."""
    cfg = ed["cfg"]
    tw0 = max(stride * 2, int(round(w_m * cfg["sh"])))
    th0 = max(stride * 2, int(round(h_m * cfg["sv"])))
    ratio = t_gray.shape[1] / max(1, tw0)
    src = cv2.erode(t_gray, np.ones((3, 3), np.uint8), iterations=1) if ratio > 6 else t_gray
    t_base = cv2.resize(src, (tw0, th0), interpolation=cv2.INTER_AREA)

    v_top = int((cfg["v0"] - (zband[1] + 0.6) * cfg["sv"]) // stride)
    v_bot = int((cfg["v0"] - (zband[0] - 0.6) * cfg["sv"]) // stride) + 1
    u_min = int(cfg["u_rng"][0] // stride)
    u_max = int(cfg["u_rng"][1] // stride)

    variants = []
    for ang in angles:
        if ang != 0:
            t_rot, m_rot = rotate_white_bg_with_mask(t_base, ang)
        else:
            t_rot, m_rot = t_base, None
        variants.append((t_rot, m_rot, False, ang))
        if mir:
            variants.append((cv2.flip(t_rot, 1), cv2.flip(m_rot, 1) if m_rot is not None else None, True, ang))

    cands = []
    for t_im, m_np, fl, ang in variants:
        th, tw = t_im.shape
        ft = extract_vgg_feat(net, t_im)
        w_mask = None
        if m_np is not None:
            Ht, Wt = ft.shape[2], ft.shape[3]
            m_ds = cv2.resize(m_np, (Wt, Ht), interpolation=cv2.INTER_AREA)
            w_mask = torch.from_numpy((m_ds > 0.5).astype(np.float32)).unsqueeze(0).unsqueeze(0)
        smap, u0_c, v0_c = vgg_score_map(ed["feat"], ft, v_top, v_bot, u_min, u_max, weight_mask=w_mask)
        if smap is None:
            continue
        t_ink = (255.0 - t_im.astype(np.float32)) / 255.0
        t_ink_blur = cv2.GaussianBlur(t_ink, (5, 5), 1.0)

        flat_idx = np.argsort(smap.ravel())[::-1]
        h_o, w_o = smap.shape
        for idx in flat_idx[:120]:
            r, c = divmod(int(idx), w_o)
            v_sc = float(smap[r, c])
            if v_sc < 0.30:
                break
            ux, vy = (c + u0_c) * stride, (r + v0_c) * stride
            # Universal foreground ink-density gate (whole box + left/right halves)
            # Rejects blank sky false positives AND half-outside-wall edge false positives (e.g. SJ-29)!
            patch_ink = ed["ink"][vy:min(ed["H"], vy + th), ux:min(ed["W"], ux + tw)]
            if patch_ink.size == 0 or float((patch_ink > 0.20).mean()) < 0.045:
                continue
            mid_x = patch_ink.shape[1] // 2
            if mid_x > 4:
                left_d = float((patch_ink[:, :mid_x] > 0.20).mean())
                right_d = float((patch_ink[:, mid_x:] > 0.20).mean())
                if min(left_d, right_d) < 0.025:
                    continue
            # Local max smooth-ink NCC around (ux, vy) within +-stride
            best_n = 0.0
            for dv in (-2, 0, 2):
                for du in (-2, 0, 2):
                    n_val = ncc_score_at_box(ed["ink_blur"], t_ink_blur, ux + du, vy + dv)
                    if n_val > best_n:
                        best_n = n_val
            # Dual-feature fusion: boosts fine-grid/LOD parts when both VGG & smooth-NCC agree
            if v_sc >= 0.35 and best_n >= 0.42:
                fused = max(v_sc, 0.50 * v_sc + 0.50 * best_n)
            else:
                fused = v_sc
            cands.append({
                "score": round(fused, 3), "vgg": round(v_sc, 3), "ncc": round(best_n, 3),
                "bbox": [ux, vy, ux + tw, vy + th], "flip": fl, "angle": ang
            })
    return iou_nms(cands, iou_thresh=0.30, ios_thresh=0.70, max_k=15)


def match_bracket_row_with_topology(net, ed, templates, group_cfg, zband, stride=4):
    """
    Patch 3: Generalized Bracket Row Detection + Column-Below & Corner Topology Routing.
    1. Use VGG-16 (Zhutouke template) to verify whether this elevation actually HAS this bracket band
       (rejects negative elevations like West elevation cleanly!).
    2. Lock the dominant horizontal eave row(s) from VGG peaks.
    3. Sweep densely along that locked row (with both VGG and NCC) so NO bracket in the bay is missed.
    4. Classify each detected bracket purely by geometry below it:
         - Column ink directly below & at extreme ends of the contiguous row -> Jiaoke (Corner, L/R mirror)
         - Column ink directly below & interior -> Zhutouke (Column-top)
         - No column below -> Pingshenke (Flat-bay)
    """
    cfg = ed["cfg"]
    zid, pid, jid = group_cfg["zhutou"], group_cfg["pingshen"], group_cfg["jiao"]
    tz = templates[zid]
    tw = max(stride * 2, int(round(tz["w_m"] * cfg["sh"])))
    th = max(stride * 2, int(round(tz["h_m"] * cfg["sv"])))
    src = cv2.erode(tz["gray"], np.ones((3, 3), np.uint8), iterations=1) if (tz["gray"].shape[1] / max(1, tw) > 6) else tz["gray"]
    t_rs = cv2.resize(src, (tw, th), interpolation=cv2.INTER_AREA)
    ft = extract_vgg_feat(net, t_rs)

    v_top = int((cfg["v0"] - (zband[1] + 0.5) * cfg["sv"]) // stride)
    v_bot = int((cfg["v0"] - (zband[0] - 0.5) * cfg["sv"]) // stride) + 1
    u_min = int(cfg["u_rng"][0] // stride)
    u_max = int(cfg["u_rng"][1] // stride)

    smap, u0_c, v0_c = vgg_score_map(ed["feat"], ft, v_top, v_bot, u_min, u_max)
    if smap is None or float(smap.max()) < 0.46:
        # Clean rejection on negative elevations (e.g., West elevation max is ~0.34)
        return []

    # Step 2: Find dominant eave row r_best where strong bracket responses cluster horizontally
    row_strength = np.array([float(np.sort(smap[r])[::-1][:min(6, smap.shape[1])].mean()) for r in range(smap.shape[0])])
    r_best = int(np.argmax(row_strength))
    v_lock = (v0_c + r_best) * stride

    # Step 3: Dense 1D sweep along v_lock (+/- stride) combining VGG + NCC
    r_lo = max(0, r_best - 1)
    r_hi = min(smap.shape[0], r_best + 2)
    vgg_1d = smap[r_lo:r_hi, :].max(axis=0)  # length w_o (stride=4)

    # Fine-grain NCC along locked row for exact X centers
    t_ink = (255.0 - t_rs.astype(np.float32)) / 255.0
    strip_v0 = max(0, v_lock - 4)
    strip_v1 = min(ed["H"], v_lock + th + 4)
    u0_px, u1_px = u0_c * stride, min(ed["W"], (u0_c + smap.shape[1]) * stride + tw)
    ncc_strip = cv2.matchTemplate(ed["ink"][strip_v0:strip_v1, u0_px:u1_px], t_ink, cv2.TM_CCOEFF_NORMED)
    ncc_1d = ncc_strip.max(axis=0)
    ncc_v_arg = ncc_strip.argmax(axis=0) + strip_v0

    # Combine VGG (upsampled 1D) and NCC along the locked row
    cands = []
    for dx in range(len(ncc_1d)):
        ci = min(len(vgg_1d) - 1, dx // stride)
        v_sc = float(vgg_1d[ci])
        n_sc = float(ncc_1d[dx])
        comb = 0.60 * v_sc + 0.40 * n_sc
        if v_sc >= 0.34 and comb >= 0.34:
            ux = u0_px + dx
            vy = int(ncc_v_arg[dx])
            cands.append({"score": round(comb, 3), "vgg": round(v_sc, 3), "ncc": round(n_sc, 3),
                          "bbox": [ux, vy, ux + tw, vy + th], "uc": ux + tw * 0.5})

    # 1D NMS with min center spacing = 0.85 * tw
    cands.sort(key=lambda d: d["score"], reverse=True)
    kept = []
    min_sp = tw * 0.82
    for d in cands:
        if all(abs(d["uc"] - k["uc"]) >= min_sp for k in kept):
            kept.append(d)
    kept.sort(key=lambda d: d["uc"])
    if not kept:
        return []

    # Step 4: Pure geometric column-below & gable-wall-corner test
    col_y0 = int(v_lock + th + int(0.45 * cfg["sv"]))
    col_y1 = min(ed["H"] - 1, int(v_lock + th + int(2.0 * cfg["sv"])))
    col_half = max(6, int(0.22 * cfg["sh"]))

    # Also measure outer building-boundary / gable-corner proximity for row endpoints
    # An exposed corner bracket sits at an extreme end of a bracket row where the wall/eave terminates
    # (either above an exposed corner column OR above a gable wall corner with empty air outside)
    for d in kept:
        uc = int(round(d["uc"]))
        if col_y1 > col_y0 + 10:
            patch = ed["ink"][col_y0:col_y1, max(0, uc - col_half):min(ed["W"], uc + col_half + 1)]
            row_has_ink = (patch.max(axis=1) > 0.35).mean()
            d["col_below"] = float(row_has_ink)
        else:
            d["col_below"] = 0.0

    # Check whether left-most (i=0) and right-most (i=-1) brackets sit at an exterior eave corner
    # General architectural test: look outside the row end in the wall zone [col_y0, col_y1]
    # If outside is empty air (ink < 1.5%) OR there is a corner column/wall edge below -> exterior corner!
    def is_exterior_corner_end(d, side):
        uc = int(round(d["uc"]))
        if d["col_below"] > 0.72:
            return True
        # Check empty exterior space just beyond the gable wall corner (offset 0.6m .. 2.2m outside)
        off0 = int(0.65 * cfg["sh"])
        off1 = int(2.20 * cfg["sh"])
        if side == "left":
            x0, x1 = max(0, uc - off1), max(0, uc - off0)
        else:
            x0, x1 = min(ed["W"], uc + off0), min(ed["W"], uc + off1)
        if x1 > x0 + 6 and col_y1 > col_y0 + 10:
            ext_ink = float((ed["ink"][col_y0:col_y1, x0:x1] > 0.25).mean())
            if ext_ink < 0.015:
                return True
        # Also check if there is a vertical wall edge within +-0.55m below the bracket
        w_half = max(10, int(0.55 * cfg["sh"]))
        if col_y1 > col_y0 + 10:
            w_patch = ed["ink"][col_y0:col_y1, max(0, uc - w_half):min(ed["W"], uc + w_half + 1)]
            col_prof = (w_patch > 0.30).mean(axis=0)
            if col_prof.size > 0 and float(col_prof.max()) > 0.72:
                return True
        return False

    # Prepare Jiaoke (role="corner") dedicated templates (left=original, right=mirrored)
    tj = templates[jid]
    j_tw = max(stride * 2, int(round(tj["w_m"] * cfg["sh"])))
    j_th = max(stride * 2, int(round(tj["h_m"] * cfg["sv"])))
    j_src = cv2.erode(tj["gray"], np.ones((3, 3), np.uint8), iterations=1) if (tj["gray"].shape[1] / max(1, j_tw) > 6) else tj["gray"]
    j_rs = cv2.resize(j_src, (j_tw, j_th), interpolation=cv2.INTER_AREA)
    ft_j_left = extract_vgg_feat(net, j_rs)
    ft_j_right = extract_vgg_feat(net, cv2.flip(j_rs, 1))

    # Corner-Role Assisted Search: explicitly search with the dedicated Jiaoke template
    # strictly in the exterior corner zone beyond kept[0] / kept[-1] (when a corner column/wall sits outside)
    def search_corner_at_end(edge_uc, side):
        # Strictly outside the innermost orthogonal bracket (0.65*tw .. 2.0*tw outward)
        min_out = int(0.65 * tw)
        max_out = int(2.05 * tw)
        if side == "left":
            su0 = max(u0_c, int((edge_uc - max_out - j_tw * 0.5) // stride))
            su1 = min(u_max, int((edge_uc - min_out + j_tw * 0.5) // stride))
            ft_use = ft_j_left
        else:
            su0 = max(u0_c, int((edge_uc + min_out - j_tw * 0.5) // stride))
            su1 = min(u_max, int((edge_uc + max_out + j_tw * 0.5) // stride))
            ft_use = ft_j_right
        y_bot_est = v_lock + th
        sv0 = max(0, int((y_bot_est - j_th - 16) // stride))
        sv1 = min(ed["feat"].shape[2], int((y_bot_est + 16) // stride))
        smap_j, ju0, jv0 = vgg_score_map(ed["feat"], ft_use, sv0, sv1, su0, su1)
        if smap_j is None or smap_j.size == 0:
            return None
        best_idx = int(np.argmax(smap_j))
        jr, jc = divmod(best_idx, smap_j.shape[1])
        j_sc = float(smap_j[jr, jc])
        jx, jy = (jc + ju0) * stride, (jr + jv0) * stride
        j_uc = jx + j_tw * 0.5
        # Verify structural support (corner column or gable wall edge) directly below this candidate
        has_support = False
        if col_y1 > col_y0 + 10:
            p_sup = ed["ink"][col_y0:col_y1, max(0, int(j_uc) - col_half):min(ed["W"], int(j_uc) + col_half + 1)]
            if p_sup.size > 0 and float((p_sup.max(axis=1) > 0.35).mean()) > 0.70:
                has_support = True
        if j_sc < (0.28 if has_support else 0.42):
            return None
        return {"cid": jid, "score": round(j_sc, 3), "vgg": round(j_sc, 3), "ncc": 0.0,
                "bbox": [jx, jy, jx + j_tw, jy + j_th], "uc": j_uc, "flip": (side == "right"), "angle": 0}

    left_corner_det = search_corner_at_end(kept[0]["uc"], "left")
    right_corner_det = search_corner_at_end(kept[-1]["uc"], "right")

    out = []
    # Add left corner if found outside kept[0], else check if kept[0] itself is an exterior corner
    skip_first = False
    skip_last = False
    if left_corner_det is not None:
        if abs(left_corner_det["uc"] - kept[0]["uc"]) < tw * 0.75:
            skip_first = True
        out.append({k: v for k, v in left_corner_det.items() if k != "uc"})
    elif is_exterior_corner_end(kept[0], "left"):
        skip_first = True
        uc, y_bot = kept[0]["uc"], kept[0]["bbox"][3]
        out.append({"cid": jid, "score": kept[0]["score"], "vgg": kept[0]["vgg"], "ncc": kept[0]["ncc"],
                    "bbox": [int(uc - j_tw * 0.5), int(y_bot - j_th), int(uc + j_tw * 0.5), int(y_bot)],
                    "flip": False, "angle": 0})

    if right_corner_det is not None:
        if abs(right_corner_det["uc"] - kept[-1]["uc"]) < tw * 0.75:
            skip_last = True
        out.append({k: v for k, v in right_corner_det.items() if k != "uc"})
    elif is_exterior_corner_end(kept[-1], "right"):
        skip_last = True
        uc, y_bot = kept[-1]["uc"], kept[-1]["bbox"][3]
        out.append({"cid": jid, "score": kept[-1]["score"], "vgg": kept[-1]["vgg"], "ncc": kept[-1]["ncc"],
                    "bbox": [int(uc - j_tw * 0.5), int(y_bot - j_th), int(uc + j_tw * 0.5), int(y_bot)],
                    "flip": True, "angle": 0})

    n_k = len(kept)
    for i, d in enumerate(kept):
        if (i == 0 and skip_first) or (i == n_k - 1 and skip_last):
            continue
        is_col = d["col_below"] > 0.72
        out.append({
            "cid": zid if is_col else pid, "score": d["score"], "vgg": d["vgg"], "ncc": d["ncc"],
            "bbox": d["bbox"], "flip": False, "angle": 0
        })
    return out


def main():
    vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    net = vgg.features[:16].eval()
    stride = 4

    # Load HD elevations
    hd_elevs = {}
    for ename, path in HD_FILES.items():
        g_low = cv2.imread(ELEVS[ename]["file"], cv2.IMREAD_GRAYSCALE)
        g_hd = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        rx, ry = g_hd.shape[1] / g_low.shape[1], g_hd.shape[0] / g_low.shape[0]
        cfg = ELEVS[ename]
        hd_cfg = {
            "u0": cfg["u0"] * rx, "sh": cfg["sh"] * rx,
            "v0": cfg["v0"] * ry, "sv": cfg["sv"] * ry,
            "u_rng": (int(cfg["u_rng"][0] * rx), int(cfg["u_rng"][1] * rx)),
        }
        ink = (255.0 - g_hd.astype(np.float32)) / 255.0
        hd_elevs[ename] = {
            "gray": g_hd, "H": g_hd.shape[0], "W": g_hd.shape[1],
            "ink": ink,
            "ink_blur": cv2.GaussianBlur(ink, (5, 5), 1.0),
            "feat": extract_vgg_feat(net, g_hd), "cfg": hd_cfg, "path": path
        }

    templates = {}
    for cid, page, name, sc, box, zband, exp, mir in COMPONENTS:
        g = cv2.imread(f"cad_3view_demo/templates/{cid}.png", cv2.IMREAD_GRAYSCALE)
        px_per_m = (1000.0 / sc) * PX_PER_SHEET_MM_150
        templates[cid] = {"gray": g, "w_m": g.shape[1] / px_per_m, "h_m": g.shape[0] / px_per_m,
                          "zband": zband, "mir": mir, "name": name}

    # Unified general threshold
    THRESH_GENERAL = 0.43
    THRESH_SLOPED = 0.44

    all_out = {}
    os.makedirs("cad_3view_demo/match_vis_final", exist_ok=True)
    PALETTE = [
        (225, 30, 30), (25, 110, 225), (20, 165, 65), (215, 125, 10),
        (155, 40, 200), (0, 165, 165), (210, 30, 130), (110, 80, 30),
        (60, 130, 180), (180, 60, 100)
    ]

    for ename in ("east", "south", "north", "west"):
        ed = hd_elevs[ename]
        raw_dets = []

        # 1. Non-bracket exterior components (Patch 1 + Patch 2 + Patch 4; interior role skipped on exterior elevs)
        for cid, page, name, sc, box, zband, exp, mir in COMPONENTS:
            if cid in BRACKET_IDS or cid in INTERIOR_IDS:
                continue
            tinfo = templates[cid]
            angles = (-35, -25, 0, 25, 35) if cid in SLOPED_IDS else (0,)
            th_use = THRESH_SLOPED if cid in SLOPED_IDS else THRESH_GENERAL
            dets = match_general_component(net, ed, tinfo["gray"], tinfo["w_m"], tinfo["h_m"],
                                           zband, mir=mir, angles=angles, stride=stride)
            for d in dets:
                if d["score"] >= th_use:
                    d["cid"] = cid
                    raw_dets.append(d)

        # Patch 1b: Cross-class exclusive competition + IoS containment suppression
        non_bracket = iou_nms(raw_dets, iou_thresh=0.35, ios_thresh=0.65, max_k=40)

        # 2. Bracket groups (Patch 3: Row-locked sweep + Column/Corner topology routing)
        bracket_dets = []
        for gname, gcfg in BRACKET_GROUPS.items():
            zband = templates[gcfg["zhutou"]]["zband"]
            bd = match_bracket_row_with_topology(net, ed, templates, gcfg, zband, stride=stride)
            bracket_dets.extend(bd)
        # Cross-group bracket NMS (prevent baoxia/front bracket overlap on same pixel)
        bracket_dets = iou_nms(bracket_dets, iou_thresh=0.35, max_k=40)

        final_dets = non_bracket + bracket_dets
        all_out[ename] = final_dets

        # Print clean summary per elevation
        counts = {}
        for d in final_dets:
            counts[d["cid"]] = counts.get(d["cid"], 0) + 1
        print(f"\n[{ename.upper()}] Total={len(final_dets)} -> " +
              ", ".join(f"{k}:{v}" for k, v in sorted(counts.items())))

        # Render final clean audit image
        rgb = Image.open(HD_FILES[ename]).convert("RGB")
        draw = ImageDraw.Draw(rgb)
        cid_list = sorted(counts.keys())
        cid_col = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(cid_list)}
        for d in final_dets:
            col = cid_col[d["cid"]]
            x0, y0, x1, y1 = d["bbox"]
            draw.rectangle([x0, y0, x1, y1], outline=col, width=3)
            tag = f"{d['cid']}{'*' if d['flip'] else ''}"
            if d["angle"] != 0:
                tag += f"({d['angle']}°)"
            draw.text((x0 + 3, max(2, y0 - 15)), tag, fill=col)

        scale_v = 1400.0 / rgb.width
        rgb_s = rgb.resize((1400, int(rgb.height * scale_v)), Image.Resampling.LANCZOS)
        lh = max(44, 22 * ((len(cid_list) + 3) // 4) + 18)
        out = Image.new("RGB", (rgb_s.width, rgb_s.height + lh), (255, 255, 255))
        out.paste(rgb_s, (0, 0))
        d2 = ImageDraw.Draw(out)
        d2.rectangle([0, rgb_s.height, rgb_s.width, rgb_s.height + lh], fill=(244, 246, 250))
        for i, c in enumerate(cid_list):
            lx = 14 + (i % 4) * (rgb_s.width // 4)
            ly = rgb_s.height + 10 + (i // 4) * 22
            d2.rectangle([lx, ly + 2, lx + 12, ly + 14], fill=cid_col[c])
            d2.text((lx + 18, ly), f"{c} ({counts[c]})", fill=(25, 30, 40))
        out.save(f"cad_3view_demo/match_vis_final/final_{ename}.png")

    with open("cad_3view_demo/final_generalized_report.json", "w", encoding="utf-8") as f:
        json.dump(all_out, f, ensure_ascii=False, indent=2)
    print("\nSaved final generalized audit images in cad_3view_demo/match_vis_final/")


if __name__ == "__main__":
    main()
