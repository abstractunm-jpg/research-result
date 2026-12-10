#!/usr/bin/env python3
"""
High-resolution 3-view CAD pixel-calibrated overlay & 3D multi-angle gallery verifier
for the 6 rebuilt Dougong nodes (SJ-30..SJ-35):
  - stage1_dougong_6_rebuilt_3view_verify.png : 6 rows x 3 views (Front, Side Section, Plan)
      1-px crease/silhouette lines overlaid directly on pixel-calibrated official 2018 CAD sheets:
        Red  = Dougong body
        Blue = Continuous ctx_* beam/column context stubs
        Cyan = Artificial —/\\— break-line cut_planes_m edges (masked out during photo matching)
  - stage1_dougong_6_rebuilt_3d_gallery.png   : 6 rows x 3 shaded 3D views
      (Outward-Front Iso | Under-Eave Upward Photo View | Pure Body SJ-XX_body.obj)
"""
import json
import math
import os
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

WORK_DIR = "/home/ctq/下载/work"
DET_DIR = os.path.join(WORK_DIR, "cad_3view_demo/details")
MOD_DIR = os.path.join(WORK_DIR, "stage1_components/models")
OUT_3VIEW = os.path.join(WORK_DIR, "stage1_components/stage1_dougong_6_rebuilt_3view_verify.png")
OUT_3DGAL = os.path.join(WORK_DIR, "stage1_components/stage1_dougong_6_rebuilt_3d_gallery.png")


def load_obj_grouped(obj_path):
    verts = []
    faces = []  # (i0, i1, i2, part)
    cur = "default"
    with open(obj_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("g "):
                cur = line.split()[1].strip()
            elif line.startswith("f "):
                toks = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
                for k in range(1, len(toks) - 1):
                    faces.append((toks[0], toks[k], toks[k + 1], cur))
    return np.array(verts, dtype=np.float64), faces


def extract_crease_edges(verts, faces, cos_thresh=0.92):
    """Extract crisp geometric feature/crease edges per part (eliminates flat coplanar triangulation clutter)."""
    v_mm = verts * 1000.0
    # Group faces by part so edges between different semantic parts stay clean
    part_faces = {}
    for i0, i1, i2, p in faces:
        part_faces.setdefault(p, []).append((i0, i1, i2))

    edges_out = []  # (p0_m, p1_m, part)
    for part, flist in part_faces.items():
        # Weld nearly identical vertices inside part for proper dihedral detection
        pts_used = sorted(set(idx for tri in flist for idx in tri))
        v_sub = np.round(v_mm[pts_used], 2)
        key_to_wid = {}
        orig_to_wid = {}
        w_coords = []
        for idx, k in zip(pts_used, map(tuple, v_sub)):
            if k not in key_to_wid:
                key_to_wid[k] = len(w_coords)
                w_coords.append(verts[idx])
            orig_to_wid[idx] = key_to_wid[k]
        w_coords = np.array(w_coords, dtype=np.float64)

        edge_norms = {}
        for i0, i1, i2 in flist:
            a, b, c = orig_to_wid[i0], orig_to_wid[i1], orig_to_wid[i2]
            if a == b or b == c or c == a:
                continue
            n = np.cross(w_coords[b] - w_coords[a], w_coords[c] - w_coords[a])
            nl = np.linalg.norm(n)
            if nl < 1e-12:
                continue
            n /= nl
            for u, v in ((a, b), (b, c), (c, a)):
                ek = (u, v) if u < v else (v, u)
                edge_norms.setdefault(ek, []).append(n)

        for (u, v), nlist in edge_norms.items():
            keep = False
            if len(nlist) == 1:
                keep = True
            else:
                # Keep if any pair of incident faces forms a dihedral angle > ~23 deg
                for a_i in range(len(nlist)):
                    for b_i in range(a_i + 1, len(nlist)):
                        if float(np.dot(nlist[a_i], nlist[b_i])) < cos_thresh:
                            keep = True
                            break
                    if keep:
                        break
            if keep:
                edges_out.append((w_coords[u], w_coords[v], part))
    return edges_out


def is_cut_edge(p0, p1, part, cut_planes):
    """True if BOTH endpoints lie on a registered artificial break-line cut plane for this part."""
    ax_map = {"x": 0, "y": 1, "z": 2}
    for cp in cut_planes:
        if part not in cp["groups"]:
            continue
        ax = ax_map[cp["axis"]]
        val = cp["value_m"]
        if abs(p0[ax] - val) < 0.004 and abs(p1[ax] - val) < 0.004:
            return True
    return False


def draw_ortho_overlay(page_gray, crop_box, origin_px, px_per_mm, proj_fn, edges, cut_planes, out_w, out_h):
    """Overlay 1-px color-coded edges directly onto cropped CAD view at exact calibrated px/mm."""
    x0, y0, x1, y1 = crop_box
    sub = page_gray[y0:y1, x0:x1]
    sh, sw = sub.shape
    scale = min((out_w - 8) / sw, (out_h - 8) / sh)
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    rs = cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_AREA)
    # Soften black CAD ink slightly to dark gray so 1-px red/blue lines pop clearly while ink stays crisp
    rgb = cv2.cvtColor(rs, cv2.COLOR_GRAY2BGR)
    rgb = np.clip(rgb.astype(np.float32) * 0.88 + 30.0, 0, 255).astype(np.uint8)

    ox, oy = origin_px
    # Draw ctx edges first (blue), then cut edges (cyan), then body edges on top (red)
    buckets = {"ctx": [], "cut": [], "body": []}
    for p0, p1, part in edges:
        if is_cut_edge(p0, p1, part, cut_planes):
            buckets["cut"].append((p0, p1))
        elif part.startswith("ctx_"):
            buckets["ctx"].append((p0, p1))
        else:
            buckets["body"].append((p0, p1))

    # BGR colors
    col_map = {"ctx": (220, 105, 30), "cut": (185, 195, 20), "body": (35, 35, 235)}
    for key in ("ctx", "cut", "body"):
        col = col_map[key]
        for p0, p1 in buckets[key]:
            u0_mm, v0_mm = proj_fn(p0 * 1000.0)
            u1_mm, v1_mm = proj_fn(p1 * 1000.0)
            px0 = (ox + u0_mm * px_per_mm - x0) * scale
            py0 = (oy - v0_mm * px_per_mm - y0) * scale
            px1 = (ox + u1_mm * px_per_mm - x0) * scale
            py1 = (oy - v1_mm * px_per_mm - y0) * scale
            if (max(px0, px1) < 0 or min(px0, px1) >= nw or max(py0, py1) < 0 or min(py0, py1) >= nh):
                continue
            cv2.line(rgb, (int(round(px0)), int(round(py0))),
                     (int(round(px1)), int(round(py1))), col, 1, cv2.LINE_AA)

    canvas = Image.new("RGB", (out_w, out_h), (255, 255, 255))
    canvas.paste(Image.fromarray(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)), ((out_w - nw) // 2, (out_h - nh) // 2))
    return canvas


def part_color_rgb(part):
    if part == "ctx_column_stub":
        return (168, 66, 60)
    if part.startswith("ctx_pingbanfang") or part.startswith("ctx_efang"):
        return (152, 128, 98)
    if part.startswith("ctx_"):
        return (112, 92, 74)
    if "zuodou" in part or "dou" in part or "vase" in part:
        return (204, 148, 82)
    if "ang" in part or "shuatou" in part or "corner_45_arm" in part:
        return (58, 138, 122)
    return (172, 56, 48)


def render_shaded_3d(verts, faces, cam_dir, width=360, height=290):
    center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    v_rel = verts - center
    cdir = np.array(cam_dir, dtype=np.float64)
    cdir /= np.linalg.norm(cdir)
    fwd = -cdir
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, fwd)
    light = np.array([-0.35, 0.72, 0.58])
    light /= np.linalg.norm(light)

    cx = v_rel @ right
    cy = v_rel @ true_up
    cz = v_rel @ fwd

    scale = min(width, height) * 0.80 / (max(cx.max() - cx.min(), cy.max() - cy.min()) + 1e-6)
    sx = width * 0.5 + (cx - 0.5 * (cx.max() + cx.min())) * scale
    sy = height * 0.5 - (cy - 0.5 * (cy.max() + cy.min())) * scale

    f_idx = np.array([[i0, i1, i2] for i0, i1, i2, _ in faces], dtype=np.int32)
    f_col = np.array([part_color_rgb(p) for _, _, _, p in faces], dtype=np.float32)
    z_mean = (cz[f_idx[:, 0]] + cz[f_idx[:, 1]] + cz[f_idx[:, 2]]) / 3.0
    order = np.argsort(z_mean)[::-1]

    v0, v1, v2 = verts[f_idx[:, 0]], verts[f_idx[:, 1]], verts[f_idx[:, 2]]
    norms = np.cross(v1 - v0, v2 - v0)
    norms /= (np.linalg.norm(norms, axis=1, keepdims=True) + 1e-12)
    shade = 0.36 + 0.64 * np.abs(norms @ light)

    canvas = np.full((height, width, 3), 246, dtype=np.uint8)
    for fi in order:
        i0, i1, i2 = f_idx[fi]
        pts = np.array([[int(round(sx[i0])), int(round(sy[i0]))],
                        [int(round(sx[i1])), int(round(sy[i1]))],
                        [int(round(sx[i2])), int(round(sy[i2]))]], dtype=np.int32)
        c = np.clip(f_col[fi] * shade[fi], 0, 255).astype(int)
        cv2.fillConvexPoly(canvas, pts, (int(c[2]), int(c[1]), int(c[0])), lineType=cv2.LINE_AA)
    return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))


# Exact pixel-calibrated view specs for each of the 6 Dougong models (matched to official 2018 sheets!)
# Note: proj_fn maps (x_mm, y_mm, z_mm) -> (u_mm_right, v_mm_up) on the CAD page!
SPECS = [
    ("SJ-30", "page-11.png", 0.59073, "SJ-30 Baoxia Col-Top (page-11, swapped title; +310mm col)", [
        ("Front Elev (X,Z)", (1485, 95, 2235, 765), (1862.0, 562.0), lambda p: (p[0], p[2])),
        ("Side Sec (Y,Z)",   (600, 95, 1085, 765),  (791.0,  562.0), lambda p: (p[1], p[2])),
        ("Plan (X,-Y)",      (1485, 900, 2235, 1410),(1862.0, 1196.0), lambda p: (p[0], -p[1])),
    ]),
    ("SJ-31", "page-10.png", 0.59073, "SJ-31 Baoxia Inter-Col (page-10, swapped title; NO col)", [
        ("Front Elev (X,Z)", (1405, 75, 2155, 725), (1780.5, 540.5), lambda p: (p[0], p[2])),
        ("Side Sec (Y,Z)",   (550, 75, 1135, 725),  (841.5,  540.5), lambda p: (p[1], p[2])),
        ("Plan (X,-Y)",      (1405, 835, 2155, 1445),(1780.5, 1130.0), lambda p: (p[0], -p[1])),
    ]),
    ("SJ-32", "page-12.png", 0.39470, "SJ-32 Baoxia Corner (page-12, 1:15, 0.00mm sym; +310mm col)", [
        ("Front Elev (X,Z)", (695, 125, 1165, 610), (936.5,  442.0), lambda p: (p[0], p[2])),
        ("Side Sec (-Y,Z)",  (1640, 125, 2130, 580),(1877.0, 442.5), lambda p: (-p[1], p[2])),
        ("Plan (X,-Y)",      (695, 870, 1165, 1345),(936.5, 1091.0), lambda p: (p[0], -p[1])),
    ]),
    ("SJ-33", "page-13.png", 0.59073, "SJ-33 Front Col-Top (page-13; +250mm purlin, +230mm col, no rear beam)", [
        ("Front Elev (X,Z)", (1495, 215, 2135, 865),(1815.5, 570.0), lambda p: (p[0], p[2])),
        ("Side Sec (Y,Z)",   (580, 215, 920, 865),  (712.0,  570.0), lambda p: (p[1], p[2])),
        ("Plan (X,-Y)",      (1545, 1010, 2085, 1390),(1815.5, 1183.0), lambda p: (p[0], -p[1])),
    ]),
    ("SJ-34", "page-14.png", 0.59073, "SJ-34 Front Inter-Col (page-14; +250mm purlin, NO col)", [
        ("Front Elev (X,Z)", (1485, 230, 1990, 775),(1731.0, 586.0), lambda p: (p[0], p[2])),
        ("Side Sec (Y,Z)",   (645, 230, 1040, 775), (843.0,  586.0), lambda p: (p[1], p[2])),
        ("Plan (X,-Y)",      (1485, 1000, 1990, 1400),(1731.0, 1201.0), lambda p: (p[0], -p[1])),
    ]),
    ("SJ-35", "page-15.png", 0.59073, "SJ-35 Front Corner (page-15, 0.00mm sym; +250mm purlin, S-efang, +230mm col)", [
        ("Front Left (-X,Z)", (500, 110, 1040, 760), (819.0, 464.5), lambda p: (-p[0], p[2])),
        ("Front Right (Y,Z)", (1625, 110, 2085, 760),(1861.0, 464.5), lambda p: (p[1], p[2])),
        ("Plan (-X,-Y)",      (1625, 895, 2095, 1390),(1861.0, 1169.0), lambda p: (-p[0], -p[1])),
    ]),
]


def main():
    tw, th = 430, 320
    hdr_h = 28
    sheet = Image.new("RGB", (3 * tw, 6 * (th + hdr_h) + 34), (255, 255, 255))
    sdraw = ImageDraw.Draw(sheet)
    sdraw.text((12, 8),
               "Rebuilt 6 Dougong 3-View Exact CAD Overlay | 1px RED = Body | 1px BLUE = Continuous ctx_* Stubs | 1px CYAN = Break-Line Cut Planes",
               fill=(20, 25, 35))

    gw, gh = 400, 310
    gal = Image.new("RGB", (3 * gw, 6 * (gh + hdr_h) + 34), (255, 255, 255))
    gdraw = ImageDraw.Draw(gal)
    gdraw.text((12, 8),
               "Rebuilt 6 Dougong 3D Gallery | Col 1: Outward-Front Iso (Full) | Col 2: Under-Eave Upward Photo Angle (Full) | Col 3: Body-Only (SJ-XX_body.obj)",
               fill=(20, 25, 35))

    for r_i, (cid, pg_fn, s_px, title, views) in enumerate(SPECS):
        g_pg = cv2.imread(os.path.join(DET_DIR, pg_fn), cv2.IMREAD_GRAYSCALE)
        obj_p = os.path.join(MOD_DIR, cid, f"{cid}.obj")
        body_p = os.path.join(MOD_DIR, cid, f"{cid}_body.obj")
        meta = json.load(open(os.path.join(MOD_DIR, cid, f"{cid}.json"), encoding="utf-8"))

        verts, faces = load_obj_grouped(obj_p)
        b_verts, b_faces = load_obj_grouped(body_p)
        edges = extract_crease_edges(verts, faces)
        cut_planes = meta.get("cut_planes_m", [])

        # Quantitative verification printout
        sym_str = ""
        if cid in ("SJ-32", "SJ-35"):
            v_sw = np.column_stack([-verts[:, 1], -verts[:, 0], verts[:, 2]])
            d, _ = cKDTree(verts).query(v_sw, k=1)
            sym_str = f" | sym_max={d.max()*1000:.3f}mm"
        print(f"{cid}: full={meta['size_m']} body={meta['body_size_m']} "
              f"z=[{meta['bbox_min_m'][2]:+.3f},{meta['bbox_max_m'][2]:+.3f}] "
              f"body_z=[{meta['body_bbox_min_m'][2]:+.3f},{meta['body_bbox_max_m'][2]:+.3f}] "
              f"cuts={len(cut_planes)} creases={len(edges)}{sym_str}")

        y_top = 34 + r_i * (th + hdr_h)
        sdraw.rectangle([0, y_top, 3 * tw - 1, y_top + hdr_h - 1], fill=(238, 242, 248))
        sdraw.text((10, y_top + 7),
                   f"{title} | full={meta['size_m'][0]*1000:.0f}x{meta['size_m'][1]*1000:.0f}x{meta['size_m'][2]*1000:.0f}mm "
                   f"body={meta['body_size_m'][0]*1000:.0f}x{meta['body_size_m'][1]*1000:.0f}x{meta['body_size_m'][2]*1000:.0f}mm{sym_str}",
                   fill=(20, 28, 42))
        for c_i, (vlbl, box, orig, pfn) in enumerate(views):
            tile = draw_ortho_overlay(g_pg, box, orig, s_px, pfn, edges, cut_planes, tw - 4, th - 22)
            sheet.paste(tile, (c_i * tw + 2, y_top + hdr_h + 20))
            sdraw.text((c_i * tw + 8, y_top + hdr_h + 4), vlbl, fill=(50, 60, 75))
            sdraw.rectangle([c_i * tw, y_top + hdr_h, (c_i + 1) * tw - 1, y_top + hdr_h + th - 1],
                            outline=(215, 220, 228), width=1)

        # 3D multi-angle gallery row
        yg = 34 + r_i * (gh + hdr_h)
        gdraw.rectangle([0, yg, 3 * gw - 1, yg + hdr_h - 1], fill=(238, 242, 248))
        gdraw.text((10, yg + 7), f"{title}{sym_str}", fill=(20, 28, 42))
        cams = [
            ("Outward-Front Iso (Full + ctx_*)", (-0.52, 0.80, 0.34), verts, faces),
            ("Under-Eave Upward Photo Angle",    (-0.48, 0.84, -0.34), verts, faces),
            ("Body-Only Export (SJ-XX_body.obj)",(-0.52, 0.80, 0.34), b_verts, b_faces),
        ]
        for c_i, (clbl, cdir, vv, ff) in enumerate(cams):
            im3 = render_shaded_3d(vv, ff, cdir, gw - 6, gh - 22)
            gal.paste(im3, (c_i * gw + 3, yg + hdr_h + 20))
            gdraw.text((c_i * gw + 8, yg + hdr_h + 4), clbl, fill=(50, 60, 75))
            gdraw.rectangle([c_i * gw, yg + hdr_h, (c_i + 1) * gw - 1, yg + hdr_h + gh - 1],
                            outline=(215, 220, 228), width=1)

    sheet.save(OUT_3VIEW)
    gal.save(OUT_3DGAL)
    print(f"Saved -> {OUT_3VIEW}")
    print(f"Saved -> {OUT_3DGAL}")


if __name__ == "__main__":
    main()
