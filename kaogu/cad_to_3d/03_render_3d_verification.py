#!/usr/bin/env python3
"""
Step 3: Render high-resolution 3D perspective views, under-eave close-ups,
and side-by-side 'Original SfM vs. SfM + CAD 3D Reconstruction' verification panels.
"""
import os
import math
import struct
from PIL import Image, ImageDraw

OUT_DIR = "/home/ctq/下载/work/cad_to_3d/output"

def load_ply(path):
    with open(path, "rb") as f:
        n = 0
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            if line == "end_header":
                break
        raw = f.read()
    pts = []
    for i in range(n):
        pts.append(struct.unpack_from("<fffBBB", raw, i * 15))
    return pts

def look_at_matrix(cam_pos, target, up=(0.0, 0.0, 1.0)):
    # Camera looks along +Z_cam = normalize(target - cam_pos)
    fx, fy, fz = target[0]-cam_pos[0], target[1]-cam_pos[1], target[2]-cam_pos[2]
    fn = math.sqrt(fx*fx + fy*fy + fz*fz)
    fx, fy, fz = fx/fn, fy/fn, fz/fn
    # Right = normalize(forward x up)
    rx = fy*up[2] - fz*up[1]
    ry = fz*up[0] - fx*up[2]
    rz = fx*up[1] - fy*up[0]
    rn = math.sqrt(rx*rx + ry*ry + rz*rz)
    rx, ry, rz = rx/rn, ry/rn, rz/rn
    # True up = right x forward (points up in world -> -Y in image)
    ux = ry*fz - rz*fy
    uy = rz*fx - rx*fz
    uz = rx*fy - ry*fx
    return (rx, ry, rz), (ux, uy, uz), (fx, fy, fz)

def render_perspective(pts, cam_pos, target, W=800, H=520, fov_deg=48.0, bg=(18, 22, 30), pt_radius=1):
    R, U, F = look_at_matrix(cam_pos, target)
    focal = (W * 0.5) / math.tan(math.radians(fov_deg * 0.5))
    cx, cy = W * 0.5, H * 0.5
    im = Image.new("RGB", (W, H), bg)
    pix = im.load()
    zbuf = [1e9] * (W * H)

    cpx, cpy, cpz = cam_pos
    rx, ry, rz = R
    ux, uy, uz = U
    fx, fy, fz = F

    for x, y, z, r, g, b in pts:
        dx, dy, dz = x - cpx, y - cpy, z - cpz
        zc = dx*fx + dy*fy + dz*fz
        if zc <= 0.5:
            continue
        xc = dx*rx + dy*ry + dz*rz
        yc = dx*ux + dy*uy + dz*uz
        u = int(cx + focal * xc / zc)
        v = int(cy - focal * yc / zc)
        if pt_radius == 1:
            if 0 <= u < W and 0 <= v < H:
                idx = v * W + u
                if zc < zbuf[idx]:
                    zbuf[idx] = zc
                    pix[u, v] = (r, g, b)
        else:
            for dv in range(-pt_radius + 1, pt_radius):
                vv = v + dv
                if not (0 <= vv < H): continue
                for du in range(-pt_radius + 1, pt_radius):
                    uu = u + du
                    if not (0 <= uu < W): continue
                    idx = vv * W + uu
                    if zc < zbuf[idx]:
                        zbuf[idx] = zc
                        pix[uu, vv] = (r, g, b)
    return im

def main():
    print("Loading reconstructed PLY files...")
    wire = load_ply(os.path.join(OUT_DIR, "cad_3d_wireframe.ply"))
    comp = load_ply(os.path.join(OUT_DIR, "cad_3d_components.ply"))
    secs = load_ply(os.path.join(OUT_DIR, "cad_3d_sections.ply"))
    merged = load_ply(os.path.join(OUT_DIR, "merged_sfm_plus_cad.ply"))

    # Extract pure SfM part from merged (everything before wire+comp)
    n_sfm = len(merged) - len(wire) - len(comp)
    sfm_only = merged[:n_sfm]
    cad_all = wire + comp
    cad_with_sec = wire + comp + secs

    # --- Figure 1: Pure CAD 3D Reconstruction Showcase (2x2 multi-angle 3D perspective) ---
    # Hall center in ENU is approx (-19.0, -5.8, 5.0)
    v1 = render_perspective(cad_all, (-50.0, -40.0, 18.0), (-19.0, -6.0, 5.0), 800, 520, fov_deg=48, pt_radius=1)
    v2 = render_perspective(cad_all, (18.0, -34.0, 14.0), (-14.0, -5.8, 4.5), 800, 520, fov_deg=46, pt_radius=1)
    # Close-up under-eave South Rear Hall (showing colonnade + carved brackets + recessed circular windows + swept soffit!)
    v3 = render_perspective(cad_all, (-22.0, -25.5, 3.2), (-29.5, -14.5, 3.0), 800, 520, fov_deg=44, pt_radius=2)
    # Close-up East Baoxia porch dougong cluster + grand stairs + inner sections!
    v4 = render_perspective(cad_with_sec, (15.0, -16.5, 4.8), (1.0, -5.5, 3.2), 800, 520, fov_deg=44, pt_radius=2)

    fig1 = Image.new("RGB", (1600, 1040), (18, 22, 30))
    fig1.paste(v1, (0, 0))
    fig1.paste(v2, (800, 0))
    fig1.paste(v3, (0, 520))
    fig1.paste(v4, (800, 520))
    dr = ImageDraw.Draw(fig1)
    dr.text((16, 12), "1. SW Isometric: 3D Structural Lines + Complex Components (from 12 CAD Drawings)", fill=(240,240,240))
    dr.text((816, 12), "2. SE Isometric: Baoxia Roll-Top + Front Hall + Rear Hall in Metric ENU Frame", fill=(240,240,240))
    dr.text((16, 532), "3. Under-Eave Close-Up (South): Outer Colonnade + Gold Brackets + Blue Recessed Circular Windows + Soffit", fill=(255,220,120))
    dr.text((816, 532), "4. East Porch Close-Up: Dougong Cluster + Stairs + Internal Timber Frame Sections (2-2 & 5-5)", fill=(255,220,120))
    p1 = os.path.join(OUT_DIR, "02_cad_3d_reconstruction_views.png")
    fig1.save(p1)
    print("Saved:", p1)

    # --- Figure 2: Before vs After Under-Eave Completion (SfM Only vs SfM + CAD 3D) ---
    # View A: South-West low-angle under-eave view
    c_pos_a, tgt_a = (-20.0, -29.0, 3.8), (-29.5, -13.0, 3.8)
    s_a1 = render_perspective(sfm_only, c_pos_a, tgt_a, 800, 500, fov_deg=48, bg=(248,248,250), pt_radius=1)
    s_a2 = render_perspective(merged,   c_pos_a, tgt_a, 800, 500, fov_deg=48, bg=(248,248,250), pt_radius=1)
    # View B: West elevation low-angle under-eave view
    c_pos_b, tgt_b = (-55.0, -18.0, 4.2), (-38.5, -6.0, 3.5)
    s_b1 = render_perspective(sfm_only, c_pos_b, tgt_b, 800, 500, fov_deg=46, bg=(248,248,250), pt_radius=1)
    s_b2 = render_perspective(merged,   c_pos_b, tgt_b, 800, 500, fov_deg=46, bg=(248,248,250), pt_radius=1)

    fig2 = Image.new("RGB", (1600, 1000), (248, 248, 250))
    fig2.paste(s_a1, (0, 0))
    fig2.paste(s_a2, (800, 0))
    fig2.paste(s_b1, (0, 500))
    fig2.paste(s_b2, (800, 500))
    dr2 = ImageDraw.Draw(fig2)
    dr2.text((16, 12), "BEFORE: Original Outdoor SfM Point Cloud (South Under-Eave Void)", fill=(20,20,20))
    dr2.text((816, 12), "AFTER: SfM + 3D CAD Structural Lines & Under-Eave Components (Aligned 1:1 in ENU)", fill=(200,20,20))
    dr2.text((16, 512), "BEFORE: Original Outdoor SfM Point Cloud (West Gallery Under-Eave Void)", fill=(20,20,20))
    dr2.text((816, 512), "AFTER: SfM + 3D CAD Columns, Brackets, Soffit & Mihrab Niche", fill=(200,20,20))
    p2 = os.path.join(OUT_DIR, "03_sfm_vs_cad_completion.png")
    fig2.save(p2)
    print("Saved:", p2)

    # --- Figure 3: Exact West-to-East CloudCompare Check + 3D 垂兽/仙人走兽 Close-Up! ---
    # 1) Exact West-to-East full view (matching user's CloudCompare screenshot!) showing merged SfM + CAD
    w_match = render_perspective(merged, (-84.0, -6.22, 6.8), (-25.0, -6.22, 6.8), 800, 620, fov_deg=34, bg=(12, 42, 62), pt_radius=1)
    # 2) Zoomed close-up of Rear Hall NW diagonal ridge carrying 垂兽 + 10 仙人走兽!
    beast_zoom1 = render_perspective(cad_all, (-50.0, 14.0, 12.5), (-37.5, 2.0, 8.8), 800, 310, fov_deg=34, bg=(18, 22, 30), pt_radius=2)
    # 3) Zoomed close-up of Baoxia East diagonal ridge 垂兽 + 5 走兽 + Front Hall Xieshan wing!
    beast_zoom2 = render_perspective(cad_all, (12.0, -24.0, 8.2), (0.0, -14.5, 5.8), 800, 310, fov_deg=32, bg=(18, 22, 30), pt_radius=2)

    fig3 = Image.new("RGB", (1600, 620), (18, 22, 30))
    fig3.paste(w_match, (0, 0))
    fig3.paste(beast_zoom1, (800, 0))
    fig3.paste(beast_zoom2, (800, 310))
    dr3 = ImageDraw.Draw(fig3)
    dr3.text((16, 12), "1. West-to-East Alignment Check (True Xieshan Front Hall + Centered ENU Alignment)", fill=(255,240,180))
    dr3.text((816, 12), "2. Close-Up: Rear Hall Diagonal Hip Ridge 垂兽 (Chuishou) + 10 仙人走兽 (Zoushou) in 3D!", fill=(255,180,240))
    dr3.text((816, 322), "3. Close-Up: Front Hall Xieshan Wing + Baoxia Roll-Top Diagonal 垂兽 & 5 走兽 in 3D!", fill=(255,180,240))
    p3 = os.path.join(OUT_DIR, "04_v2_xieshan_and_ridge_beasts_check.png")
    fig3.save(p3)
    print("Saved:", p3)

if __name__ == "__main__":
    main()
