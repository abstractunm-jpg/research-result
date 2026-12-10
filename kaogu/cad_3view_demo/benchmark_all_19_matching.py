#!/usr/bin/env python3
"""
Benchmark: Cross-Scale CAD Detail-to-Elevation Matching across all 19 components (SJ-21 .. SJ-39)
Tests automated template extraction, physical scaling, multi-elevation NCC matching (with mirror),
and exports visual audit sheets for thorough human/agent inspection.
"""

import json
import math
import os
from PIL import Image, ImageDraw, ImageFilter

# 150 DPI -> 150 / 25.4 = 5.90551 px per sheet-mm
# So at 1:N scale, 1 real meter (1000 mm) = (1000 / N) * (150 / 25.4) px on the 150-DPI detail sheet!
PX_PER_SHEET_MM_150 = 150.0 / 25.4

# Exact front-elevation crop boxes (normalized [x0, y0, x1, y1] on 150-DPI page)
# Excluding outer dimension chains & title block, keeping the pure elevation view of each component.
# Also note true drawing scale_denom (note SJ-31 title block says 1:20 but drawing itself is 1:10!).
COMPONENTS = [
    # (id, page, name, scale_denom, crop_norm, elev_z_band_m, expected_elevs, mirror_test)
    ("SJ-21", 1,  "抱厦栏杆",       20, (0.258, 0.155, 0.640, 0.415), (0.0, 2.2),  ["east"],                False),
    ("SJ-22", 2,  "抱厦门(室内)",    40, (0.186, 0.068, 0.440, 0.520), (0.0, 5.5),  [],                      False),
    ("SJ-23", 3,  "前殿窗",         30, (0.195, 0.105, 0.425, 0.428), (1.0, 4.8),  ["south", "north"],      False),
    ("SJ-24", 4,  "前殿门",         50, (0.188, 0.072, 0.442, 0.468), (0.0, 6.2),  ["south", "north"],      False),
    ("SJ-25", 5,  "后殿单扇门",      30, (0.188, 0.056, 0.365, 0.482), (0.0, 4.3),  ["south", "north"],      False),
    ("SJ-26", 6,  "后殿圆窗1(直棂)", 30, (0.165, 0.068, 0.422, 0.460), (0.6, 4.8),  ["south", "north"],      False),
    ("SJ-27", 7,  "后殿圆窗2(卷草)", 30, (0.165, 0.068, 0.422, 0.460), (0.6, 4.8),  ["south", "north"],      False),
    ("SJ-28", 8,  "后殿门",         50, (0.182, 0.072, 0.442, 0.485), (0.0, 6.4),  ["south", "north"],      False),
    ("SJ-29", 9,  "后殿门罩(室内)",  40, (0.228, 0.085, 0.545, 0.478), (0.0, 5.0),  [],                      False),
    ("SJ-30", 10, "抱厦柱头科",      10, (0.618, 0.145, 0.815, 0.345), (3.7, 5.0),  ["east", "south", "north"], False),
    ("SJ-31", 11, "抱厦平身科",      10, (0.642, 0.135, 0.858, 0.335), (3.7, 5.0),  ["east", "south", "north"], False),
    ("SJ-32", 12, "抱厦角科",        15, (0.285, 0.080, 0.465, 0.335), (3.7, 5.0),  ["east", "south", "north"], True),
    ("SJ-33", 13, "前殿柱头科",      10, (0.650, 0.215, 0.815, 0.335), (4.6, 6.4),  ["south", "north"],      False),
    ("SJ-34", 14, "前殿平身科",      10, (0.612, 0.205, 0.780, 0.325), (4.6, 6.4),  ["south", "north"],      False),
    ("SJ-35", 15, "前殿角科",        10, (0.665, 0.160, 0.825, 0.325), (4.6, 6.4),  ["south", "north"],      True),
    ("SJ-36", 16, "前殿脊(鸱吻)",    20, (0.490, 0.022, 0.635, 0.285), (10.5, 13.5),["east", "west", "south", "north"], True),
    ("SJ-37", 17, "后殿正脊(全脊)",  30, (0.175, 0.032, 0.820, 0.395), (14.0, 17.6),["east", "west"],        False),
    ("SJ-38", 18, "后殿垂脊(垂兽)",  40, (0.165, 0.255, 0.260, 0.405), (5.5, 16.5), ["south", "north"],      True),
    ("SJ-39", 19, "南大寺披水",      20, (0.115, 0.295, 0.315, 0.605), (2.2, 4.8),  ["east"],                True),
]

# Elevation calibration from scene_config.json
ELEVS = {
    "east":  {"file": "cad_3view_demo/elevations/east.jpg",  "u0": 512.25, "sh": 26.184, "v0": 475.0, "sv": 26.036, "u_rng": (170, 860)},
    "west":  {"file": "cad_3view_demo/elevations/west.jpg",  "u0": 507.00, "sh": 26.157, "v0": 499.0, "sv": 26.095, "u_rng": (170, 860)},
    "south": {"file": "cad_3view_demo/elevations/south.jpg", "u0": 173.50, "sh": 17.075, "v0": 327.0, "sv": 16.988, "u_rng": (110, 895)},
    "north": {"file": "cad_3view_demo/elevations/north.jpg", "u0": 852.50, "sh": 17.075, "v0": 332.0, "sv": 16.988, "u_rng": (110, 895)},
}

def extract_templates():
    os.makedirs("cad_3view_demo/templates", exist_ok=True)
    cols = 5
    rows = 4
    cw, ch = 260, 210
    sheet = Image.new("RGB", (cols * cw, rows * ch), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)

    templates = {}
    for idx, (cid, page, name, sc, box, zband, exp, mir) in enumerate(COMPONENTS):
        p_path = f"cad_3view_demo/details/page-{page:02d}.png"
        im = Image.open(p_path).convert("L")
        W, H = im.size
        crop = im.crop((int(W * box[0]), int(H * box[1]), int(W * box[2]), int(H * box[3])))
        # Physical size in meters of this crop
        px_per_m_detail = (1000.0 / sc) * PX_PER_SHEET_MM_150
        w_m = crop.width / px_per_m_detail
        h_m = crop.height / px_per_m_detail
        crop.save(f"cad_3view_demo/templates/{cid}.png")
        templates[cid] = {
            "crop": crop, "w_m": w_m, "h_m": h_m,
            "name": name, "scale": sc, "zband": zband, "expected": exp, "mirror": mir
        }

        # Paste onto preview grid
        r_idx, c_idx = idx // cols, idx % cols
        scale_fit = min((cw - 20) / crop.width, (ch - 42) / crop.height)
        nw, nh = max(1, int(crop.width * scale_fit)), max(1, int(crop.height * scale_fit))
        thumb = crop.resize((nw, nh), Image.Resampling.LANCZOS).convert("RGB")
        x0 = c_idx * cw + (cw - nw) // 2
        y0 = r_idx * ch + 34 + (ch - 42 - nh) // 2
        sheet.paste(thumb, (x0, y0))
        draw.rectangle([c_idx*cw+2, r_idx*ch+2, (c_idx+1)*cw-3, (r_idx+1)*ch-3], outline=(210, 215, 225), width=1)
        draw.text((c_idx*cw + 8, r_idx*ch + 8), f"{cid} (1:{sc}) {w_m:.2f}x{h_m:.2f}m", fill=(20, 30, 50))

    sheet.save("cad_3view_demo/templates_preview.png")
    print(f"Extracted {len(templates)} templates -> cad_3view_demo/templates_preview.png")
    return templates


def ncc_match_in_band(ink, W, H, tmpl_im, u_min, u_max, v_min, v_max, step=2):
    """Fast 2-stage (coarse step, refine step=1) continuous-ink NCC matcher (preserves thin CAD lines!)."""
    tw, th = tmpl_im.size
    if tw < 5 or th < 5 or u_max - u_min <= tw or v_max - v_min <= th:
        return []
    tpix = tmpl_im.load()
    # Adaptive pixel stride inside template for fast speed on huge templates (e.g. SJ-37 210x85px)
    area = tw * th
    p_stride = 3 if area > 9000 else (2 if area > 2000 else 1)
    pts = []
    for dy in range(0, th, p_stride):
        for dx in range(0, tw, p_stride):
            # Continuous ink intensity (0=white, 1=black) -> never loses faint downscaled CAD lines!
            pts.append((dx, dy, (255.0 - tpix[dx, dy]) / 255.0))
    n_pts = len(pts)
    t_mean = sum(v for _, _, v in pts) / n_pts
    t_zero = [(dx, dy, v - t_mean) for dx, dy, v in pts]
    t_norm = math.sqrt(sum(v * v for _, _, v in t_zero)) + 1e-6
    if t_norm < 1e-4:
        return []

    def eval_at(u, v):
        p_sum = 0.0
        for dx, dy, _ in t_zero:
            p_sum += ink[v + dy][u + dx]
        p_mean = p_sum / n_pts
        dot = 0.0
        p_sq = 0.0
        for dx, dy, tv in t_zero:
            dv = ink[v + dy][u + dx] - p_mean
            dot += dv * tv
            p_sq += dv * dv
        return dot / (t_norm * (math.sqrt(p_sq) + 1e-6))

    # Coarse search
    c_step = 3 if area > 4000 else step
    cand = []
    for v in range(v_min, v_max - th, c_step):
        for u in range(u_min, u_max - tw, c_step):
            cand.append((eval_at(u, v), u, v))
    cand.sort(reverse=True)

    # Local refine top candidates + NMS
    refined = []
    min_du = max(14, int(tw * 0.72))
    min_dv = max(14, int(th * 0.72))
    for s0, u0, v0 in cand[:200]:
        if s0 < 0.14:
            break
        if any(abs(u0 - ru) < min_du and abs(v0 - rv) < min_dv for _, ru, rv in refined):
            continue
        best_s, best_u, best_v = s0, u0, v0
        for dv in range(-c_step + 1, c_step):
            for du in range(-c_step + 1, c_step):
                uu, vv = u0 + du, v0 + dv
                if u_min <= uu < u_max - tw and v_min <= vv < v_max - th:
                    sc = eval_at(uu, vv)
                    if sc > best_s:
                        best_s, best_u, best_v = sc, uu, vv
        if all(abs(best_u - ru) >= min_du or abs(best_v - rv) >= min_dv for _, ru, rv in refined):
            refined.append((best_s, best_u, best_v))
        if len(refined) >= 25:
            break
    refined.sort(reverse=True)
    return refined


def run_benchmark():
    templates = extract_templates()

    # Load all 4 elevations
    elev_data = {}
    for ename, cfg in ELEVS.items():
        im = Image.open(cfg["file"]).convert("L")
        W, H = im.size
        pix = im.load()
        ink = [[(255.0 - pix[x, y]) / 255.0 for x in range(W)] for y in range(H)]
        elev_data[ename] = {"im": im, "W": W, "H": H, "ink": ink, "cfg": cfg}

    report = {}
    os.makedirs("cad_3view_demo/match_vis", exist_ok=True)

    # Run every component on all 4 elevations (to test BOTH recall on target elevs AND false positives on others!)
    for cid, page, name, sc, box, zband, exp, mir in COMPONENTS:
        tinfo = templates[cid]
        crop = tinfo["crop"]
        w_m, h_m = tinfo["w_m"], tinfo["h_m"]
        comp_res = {"id": cid, "name": name, "scale": f"1:{sc}", "size_m": [round(w_m, 2), round(h_m, 2)],
                    "expected_elevs": exp, "matches": {}}

        for ename, ed in elev_data.items():
            cfg = ed["cfg"]
            W, H, ink = ed["W"], ed["H"], ed["ink"]
            # Resize template to exact physical scale on this elevation
            tw = max(4, int(round(w_m * cfg["sh"])))
            th = max(4, int(round(h_m * cfg["sv"])))
            # Pre-thicken thin CAD lines before heavy downscaling so 1:10 -> 1:100 strokes survive
            down_ratio = crop.width / max(1, tw)
            src_im = crop.filter(ImageFilter.MinFilter(5)) if down_ratio > 8 else (
                     crop.filter(ImageFilter.MinFilter(3)) if down_ratio > 3 else crop)
            tmpl_scaled = src_im.resize((tw, th), Image.Resampling.BOX)

            # Z search band -> v range (with generous padding, clamped cleanly)
            v_top = max(2, int(cfg["v0"] - (zband[1] + 0.6) * cfg["sv"]))
            v_bot = min(H - 2, int(cfg["v0"] - (zband[0] - 0.6) * cfg["sv"]))
            u_min, u_max = cfg["u_rng"]

            dets = ncc_match_in_band(ink, W, H, tmpl_scaled, u_min, u_max, v_top, v_bot, step=2)
            dets_tagged = [(s, u, v, False) for s, u, v in dets]
            if mir:
                tmpl_flip = tmpl_scaled.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                dets_f = ncc_match_in_band(ink, W, H, tmpl_flip, u_min, u_max, v_top, v_bot, step=2)
                dets_tagged.extend([(s, u, v, True) for s, u, v in dets_f])
                # Merge NMS between normal & mirrored
                dets_tagged.sort(reverse=True)
                merged = []
                min_du = max(14, int(tw * 0.72))
                min_dv = max(14, int(th * 0.72))
                for s, u, v, fl in dets_tagged:
                    if all(abs(u - mu) >= min_du or abs(v - mv) >= min_dv for _, mu, mv, _ in merged):
                        merged.append((s, u, v, fl))
                dets_tagged = merged

            top1 = dets_tagged[0][0] if dets_tagged else 0.0
            n_ge25 = sum(1 for s, _, _, _ in dets_tagged if s >= 0.25)
            n_ge30 = sum(1 for s, _, _, _ in dets_tagged if s >= 0.30)
            comp_res["matches"][ename] = {
                "tmpl_px": [tw, th],
                "top1_ncc": round(top1, 3),
                "count_ge_0.25": n_ge25,
                "count_ge_0.30": n_ge30,
                "top_dets": [{"ncc": round(s, 3), "u": u, "v": v, "flip": fl} for s, u, v, fl in dets_tagged[:8]]
            }

        report[cid] = comp_res
        summary_str = " | ".join(
            f"{e}:{comp_res['matches'][e]['top1_ncc']:.2f}({comp_res['matches'][e]['count_ge_0.25']})"
            for e in ("east", "south", "north", "west")
        )
        print(f"{cid} {name:12s} [{w_m:.2f}x{h_m:.2f}m] -> {summary_str}")

    with open("cad_3view_demo/benchmark_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Render 4 summary contact sheets (one per elevation, showing all relevant detections with score >= 0.25)
    PALETTE = [
        (225, 30, 30), (25, 110, 225), (20, 165, 65), (215, 125, 10),
        (155, 40, 200), (0, 165, 165), (210, 30, 130), (110, 80, 30)
    ]
    for ename in ("east", "south", "north", "west"):
        rgb = Image.open(ELEVS[ename]["file"]).convert("RGB")
        draw = ImageDraw.Draw(rgb)
        c_idx = 0
        legend_lines = []
        for cid, page, name, sc, box, zband, exp, mir in COMPONENTS:
            m = report[cid]["matches"][ename]
            # Show detections for expected elevations (score >= 0.22) OR strong false positives (score >= 0.35)
            dets = [d for d in m["top_dets"] if (ename in exp and d["ncc"] >= 0.22) or (ename not in exp and d["ncc"] >= 0.35)]
            if not dets:
                continue
            col = PALETTE[c_idx % len(PALETTE)]
            c_idx += 1
            tw, th = m["tmpl_px"]
            is_exp = ename in exp
            for rank, d in enumerate(dets[:6]):
                u, v = d["u"], d["v"]
                draw.rectangle([u, v, u + tw, v + th], outline=col, width=2 if is_exp else 1)
                tag = f"{cid}{'*' if d['flip'] else ''}:{d['ncc']:.2f}"
                draw.text((u + 2, max(2, v - 11)), tag, fill=col)
            legend_lines.append((col, f"{cid} ({'EXP' if is_exp else 'FP?'}): top={m['top1_ncc']:.2f}, n={len(dets)}"))

        # Add legend strip at bottom
        lh = max(36, 18 * ((len(legend_lines) + 2) // 3) + 14)
        out = Image.new("RGB", (rgb.width, rgb.height + lh), (255, 255, 255))
        out.paste(rgb, (0, 0))
        d2 = ImageDraw.Draw(out)
        d2.rectangle([0, rgb.height, rgb.width, rgb.height + lh], fill=(244, 246, 250))
        for i, (col, txt) in enumerate(legend_lines):
            lx = 12 + (i % 3) * (rgb.width // 3)
            ly = rgb.height + 8 + (i // 3) * 18
            d2.rectangle([lx, ly + 2, lx + 10, ly + 12], fill=col)
            d2.text((lx + 15, ly), txt, fill=(25, 30, 40))
        out.save(f"cad_3view_demo/match_vis/audit_{ename}.png")
    print("Saved visual audits: cad_3view_demo/match_vis/audit_{east,south,north,west}.png")


if __name__ == "__main__":
    run_benchmark()
