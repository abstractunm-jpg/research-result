#!/usr/bin/env python3
"""
CAD 3-View -> 3D Parametric Reconstruction & Orthographic Verification Demo
Target: Jinan Great Southern Mosque, SJ-30 Baoxia Zhutouke (抱厦柱头科大样图)
Paradigm: VLM Dimension Parsing -> Parametric 3D CAD Mesh -> 3-View Projection Verification (Ortho2CAD / CADReasoner style)
Zero third-party dependencies beyond Pillow (PIL).
"""

import math
import os
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# 1. Mesh builder (Triangle soup with per-face RGB and part semantic tag)
# ---------------------------------------------------------------------------
class MeshBuilder:
    def __init__(self):
        self.verts = []      # [(x, y, z), ...] in mm
        self.faces = []      # [(i0, i1, i2, (r,g,b), part_name), ...]

    def add_vert(self, x, y, z):
        self.verts.append((float(x), float(y), float(z)))
        return len(self.verts) - 1

    def add_quad(self, p0, p1, p2, p3, color, part):
        i0 = self.add_vert(*p0)
        i1 = self.add_vert(*p1)
        i2 = self.add_vert(*p2)
        i3 = self.add_vert(*p3)
        self.faces.append((i0, i1, i2, color, part))
        self.faces.append((i0, i2, i3, color, part))

    def add_box(self, x0, x1, y0, y1, z0, z1, color, part):
        # 8 corners
        v000 = (x0, y0, z0)
        v100 = (x1, y0, z0)
        v110 = (x1, y1, z0)
        v010 = (x0, y1, z0)
        v001 = (x0, y0, z1)
        v101 = (x1, y0, z1)
        v111 = (x1, y1, z1)
        v011 = (x0, y1, z1)
        # 6 faces (CCW outward)
        self.add_quad(v000, v010, v110, v100, color, part)  # bottom
        self.add_quad(v001, v101, v111, v011, color, part)  # top
        self.add_quad(v000, v100, v101, v001, color, part)  # y0
        self.add_quad(v100, v110, v111, v101, color, part)  # x1
        self.add_quad(v110, v010, v011, v111, color, part)  # y1
        self.add_quad(v010, v000, v001, v011, color, part)  # x0

    def add_frustum(self, cx, cy, z0, z1, wx0, wy0, wx1, wy1, color, part):
        """Rectangular frustum (used for Douqi 斗欹 tapered bottom of Dou)."""
        b0 = (cx - wx0/2, cy - wy0/2, z0)
        b1 = (cx + wx0/2, cy - wy0/2, z0)
        b2 = (cx + wx0/2, cy + wy0/2, z0)
        b3 = (cx - wx0/2, cy + wy0/2, z0)
        t0 = (cx - wx1/2, cy - wy1/2, z1)
        t1 = (cx + wx1/2, cy - wy1/2, z1)
        t2 = (cx + wx1/2, cy + wy1/2, z1)
        t3 = (cx - wx1/2, cy + wy1/2, z1)
        self.add_quad(b0, b3, b2, b1, color, part)
        self.add_quad(t0, t1, t2, t3, color, part)
        self.add_quad(b0, b1, t1, t0, color, part)
        self.add_quad(b1, b2, t2, t1, color, part)
        self.add_quad(b2, b3, t3, t2, color, part)
        self.add_quad(b3, b0, t0, t3, color, part)

    def add_extrude_yz(self, poly_yz, x0, x1, color, part):
        """Extrude a 2D CCW polygon in (y, z) along X from x0 to x1."""
        n = len(poly_yz)
        # Ensure CCW in (y, z)
        area = 0.0
        for i in range(n):
            y1, z1 = poly_yz[i]
            y2, z2 = poly_yz[(i + 1) % n]
            area += (y1 * z2 - y2 * z1)
        if area < 0:
            poly_yz = list(reversed(poly_yz))
        # Side walls
        for i in range(n):
            ya, za = poly_yz[i]
            yb, zb = poly_yz[(i + 1) % n]
            self.add_quad((x0, ya, za), (x1, ya, za), (x1, yb, zb), (x0, yb, zb), color, part)
        # Caps via ear-clipping triangulation (handles non-convex cloud scroll)
        tris = triangulate_polygon_2d(poly_yz)
        for a, b, c in tris:
            # x1 cap (+x normal)
            i0 = self.add_vert(x1, poly_yz[a][0], poly_yz[a][1])
            i1 = self.add_vert(x1, poly_yz[b][0], poly_yz[b][1])
            i2 = self.add_vert(x1, poly_yz[c][0], poly_yz[c][1])
            self.faces.append((i0, i1, i2, color, part))
            # x0 cap (-x normal)
            j0 = self.add_vert(x0, poly_yz[a][0], poly_yz[a][1])
            j1 = self.add_vert(x0, poly_yz[c][0], poly_yz[c][1])
            j2 = self.add_vert(x0, poly_yz[b][0], poly_yz[b][1])
            self.faces.append((j0, j1, j2, color, part))

    def add_extrude_xz(self, poly_xz, y0, y1, color, part):
        """Extrude a 2D polygon in (x, z) along Y from y0 to y1."""
        n = len(poly_xz)
        area = 0.0
        for i in range(n):
            x1, z1 = poly_xz[i]
            x2, z2 = poly_xz[(i + 1) % n]
            area += (x1 * z2 - x2 * z1)
        if area < 0:
            poly_xz = list(reversed(poly_xz))
        for i in range(n):
            xa, za = poly_xz[i]
            xb, zb = poly_xz[(i + 1) % n]
            self.add_quad((xa, y0, za), (xb, y0, za), (xb, y1, zb), (xa, y1, zb), color, part)
        tris = triangulate_polygon_2d(poly_xz)
        for a, b, c in tris:
            # y0 cap (-y normal)
            i0 = self.add_vert(poly_xz[a][0], y0, poly_xz[a][1])
            i1 = self.add_vert(poly_xz[b][0], y0, poly_xz[b][1])
            i2 = self.add_vert(poly_xz[c][0], y0, poly_xz[c][1])
            self.faces.append((i0, i1, i2, color, part))
            # y1 cap (+y normal)
            j0 = self.add_vert(poly_xz[a][0], y1, poly_xz[a][1])
            j1 = self.add_vert(poly_xz[c][0], y1, poly_xz[c][1])
            j2 = self.add_vert(poly_xz[b][0], y1, poly_xz[b][1])
            self.faces.append((j0, j1, j2, color, part))

    def add_cylinder_x(self, x0, x1, cy, cz, radius, segs, color, part):
        """Cylinder aligned with X axis (used for purlin 檐檩)."""
        ring0 = []
        ring1 = []
        for i in range(segs):
            ang = 2.0 * math.pi * i / segs
            y = cy + radius * math.cos(ang)
            z = cz + radius * math.sin(ang)
            ring0.append((x0, y, z))
            ring1.append((x1, y, z))
        c0 = self.add_vert(x0, cy, cz)
        c1 = self.add_vert(x1, cy, cz)
        for i in range(segs):
            ni = (i + 1) % segs
            self.add_quad(ring0[i], ring1[i], ring1[ni], ring0[ni], color, part)
            a0 = self.add_vert(*ring0[i])
            b0 = self.add_vert(*ring0[ni])
            self.faces.append((c0, b0, a0, color, part))
            a1 = self.add_vert(*ring1[i])
            b1 = self.add_vert(*ring1[ni])
            self.faces.append((c1, a1, b1, color, part))

    def save_obj(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("# SJ-30 Baoxia Zhutouke (抱厦柱头科) 3D CAD Model (units: meters)\n")
            for x, y, z in self.verts:
                f.write(f"v {x/1000.0:.6f} {y/1000.0:.6f} {z/1000.0:.6f}\n")
            cur_part = None
            for i0, i1, i2, col, part in self.faces:
                if part != cur_part:
                    f.write(f"g {part}\n")
                    cur_part = part
                f.write(f"f {i0+1} {i1+1} {i2+1}\n")

    def save_ply(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {len(self.verts)}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write(f"element face {len(self.faces)}\n")
            f.write("property list uchar int vertex_indices\n")
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            f.write("end_header\n")
            for x, y, z in self.verts:
                f.write(f"{x/1000.0:.6f} {y/1000.0:.6f} {z/1000.0:.6f}\n")
            for i0, i1, i2, (r, g, b), _ in self.faces:
                f.write(f"3 {i0} {i1} {i2} {r} {g} {b}\n")


def _cross2d(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _point_in_tri(p, a, b, c):
    c1 = _cross2d(a, b, p)
    c2 = _cross2d(b, c, p)
    c3 = _cross2d(c, a, p)
    return c1 >= -1e-9 and c2 >= -1e-9 and c3 >= -1e-9


def triangulate_polygon_2d(pts):
    """Simple ear-clipping triangulation for a CCW 2D polygon."""
    idx = list(range(len(pts)))
    tris = []
    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        found = False
        m = len(idx)
        for i in range(m):
            ia = idx[(i - 1) % m]
            ib = idx[i]
            ic = idx[(i + 1) % m]
            a, b, c = pts[ia], pts[ib], pts[ic]
            if _cross2d(a, b, c) <= 1e-9:
                continue
            ok = True
            for j in range(m):
                ij = idx[j]
                if ij in (ia, ib, ic):
                    continue
                if _point_in_tri(pts[ij], a, b, c):
                    ok = False
                    break
            if ok:
                tris.append((ia, ib, ic))
                idx.pop(i)
                found = True
                break
        if not found:
            break
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return tris


# ---------------------------------------------------------------------------
# 2. Parametric SJ-30 Baoxia Zhutouke Builder (strict mm dimensions from CAD)
# ---------------------------------------------------------------------------
def add_shibadou(mb, cx, cy, z_base, color, part):
    """Standard 18-Dou (十八斗): 105x105 top, height 70 = 25(douqi) + 30(douping) + 15(douer)."""
    mb.add_frustum(cx, cy, z_base, z_base + 25, 62, 62, 105, 105, color, part)
    mb.add_box(cx - 52.5, cx + 52.5, cy - 52.5, cy + 52.5, z_base + 25, z_base + 70, color, part)


def make_curved_gong_profile_xz(half_len, z0, z1, r_corner=26):
    """Curved-end bracket arm (拱) profile in XZ plane."""
    pts = []
    # Bottom straight segment with rounded ends
    pts.append((-half_len + r_corner, z0))
    pts.append((half_len - r_corner, z0))
    # Right bottom arc
    for k in range(1, 6):
        ang = -math.pi/2 + (math.pi/2) * k / 5.0
        pts.append((half_len - r_corner + r_corner * math.cos(ang),
                    z0 + r_corner + r_corner * math.sin(ang)))
    pts.append((half_len, z1))
    pts.append((-half_len, z1))
    # Left bottom arc
    for k in range(1, 6):
        ang = math.pi + (math.pi/2) * k / 5.0
        pts.append((-half_len + r_corner + r_corner * math.cos(ang),
                    z0 + r_corner + r_corner * math.sin(ang)))
    return pts


def make_curved_gong_profile_yz(y_min, y_max, z0, z1, r_corner=26):
    pts = []
    pts.append((y_min + r_corner, z0))
    pts.append((y_max - r_corner, z0))
    for k in range(1, 6):
        ang = -math.pi/2 + (math.pi/2) * k / 5.0
        pts.append((y_max - r_corner + r_corner * math.cos(ang),
                    z0 + r_corner + r_corner * math.sin(ang)))
    pts.append((y_max, z1))
    pts.append((y_min, z1))
    for k in range(1, 6):
        ang = math.pi + (math.pi/2) * k / 5.0
        pts.append((y_min + r_corner + r_corner * math.cos(ang),
                    z0 + r_corner + r_corner * math.sin(ang)))
    return pts


def make_cloud_shuatou_profile_yz():
    """
    Symmetric cloud-scroll Shuatou (卷云耍头) in YZ plane, matching SJ-30 side elevation:
    Total Y span = [-452.5, +452.5] (905 mm), Z span = [300, 495].
    """
    right_top = [
        (0, 495), (215, 495), (242, 488), (260, 468),
        (285, 488), (325, 496), (365, 488), (395, 468),
        (424, 456), (446, 434), (452.5, 405),
        (446, 372), (425, 342), (395, 318),
        (355, 304), (305, 300), (245, 300), (212, 305), (0, 305)
    ]
    poly = list(right_top)
    for y, z in reversed(right_top[1:-1]):
        poly.append((-y, z))
    return poly


def build_sj30_dougong():
    mb = MeshBuilder()

    # Palette (clean heritage architectural colors)
    COL_DOU   = (196, 138, 78)   # warm timber gold (斗)
    COL_GONG  = (176, 68, 52)    # traditional vermilion red (拱)
    COL_ANG   = (72, 128, 114)   # mineral cyan-green (昂/耍头)
    COL_BEAM  = (142, 92, 58)    # darker timber (枋/檩)
    COL_BASE  = (115, 82, 62)    # Pingbanfang / column head

    # ------------------------------------------------------------------
    # 0. Reference base below Z=0 (平板枋 + 柱头/额枋, for context)
    # ------------------------------------------------------------------
    mb.add_box(-650, 650, -160, 160, -90, 0, COL_BASE, "pingbanfang")
    mb.add_box(-55, 55, -55, 55, -260, -90, COL_BASE, "column_tenon")

    # ------------------------------------------------------------------
    # 1. Z = 0 .. 180: Zuodou (坐斗/大斗)
    #    Width X=185 ([-92.5, 92.5]), Depth Y=215 ([-107.5, 107.5])
    #    Douqi z=0..60, Doushen z=60..145, Douer z=145..180
    # ------------------------------------------------------------------
    mb.add_frustum(0, 0, 0, 60, 110, 135, 185, 215, COL_DOU, "zuodou")
    mb.add_box(-92.5, 92.5, -107.5, 107.5, 60, 180, COL_DOU, "zuodou")

    # ------------------------------------------------------------------
    # 2. Z = 145 .. 225: Layer 1 Gong (一层华拱 Y向 + 正心瓜拱 X向) + 斜下昂
    # ------------------------------------------------------------------
    # 2a. Huagong (华拱, along Y): spans y = [-212.5, +212.5], thickness X=60 ([-30, 30])
    hua_poly = make_curved_gong_profile_yz(-212.5, 212.5, 145, 225, r_corner=24)
    mb.add_extrude_yz(hua_poly, -30, 30, COL_GONG, "layer1_huagong")

    # 2b. Zhengxin Guagong (正心瓜拱, along X): spans x = [-262.5, +262.5], thickness Y=60 ([-30, 30])
    gua_poly = make_curved_gong_profile_xz(262.5, 145, 225, r_corner=24)
    mb.add_extrude_xz(gua_poly, -30, 30, COL_GONG, "layer1_guagong")

    # 2c. Downward Ang beak (斜下昂嘴, along +Y on right side of side view)
    ang_poly = [
        (107.5, 145), (382, 82), (420, 108), (212.5, 225), (107.5, 225)
    ]
    mb.add_extrude_yz(ang_poly, -30, 30, COL_ANG, "layer1_ang_beak")

    # ------------------------------------------------------------------
    # 3. Z = 225 .. 295: Layer 1 Shibadou (第一层十八斗, 5 units)
    # ------------------------------------------------------------------
    for cx, cy in [(0, 0), (-210, 0), (210, 0), (0, -160), (0, 160)]:
        add_shibadou(mb, cx, cy, 225, COL_DOU, "layer1_shibadou")

    # ------------------------------------------------------------------
    # 4. Z = 295 .. 360: Layer 2 Gong (第二层正心万拱 + 内外拽厢拱)
    # ------------------------------------------------------------------
    # 4a. Zhengxin Wangong (正心万拱, along X, y=0): spans x = [-407.5, +407.5], z = 295..360
    wan_poly = make_curved_gong_profile_xz(407.5, 295, 360, r_corner=22)
    mb.add_extrude_xz(wan_poly, -30, 30, COL_GONG, "layer2_zhengxin_wangong")

    # 4b. Inner & Outer Xiangong (里外拽瓜拱/厢拱, along X at y=±160): spans x = [-262.5, +262.5]
    xiang_poly = make_curved_gong_profile_xz(262.5, 295, 360, r_corner=22)
    mb.add_extrude_xz(xiang_poly, -160 - 30, -160 + 30, COL_GONG, "layer2_inner_gong")
    mb.add_extrude_xz(xiang_poly,  160 - 30,  160 + 30, COL_GONG, "layer2_outer_gong")

    # 4c. Cloud-scroll Shuatou (卷云耍头, along Y, x=[-30, 30], spanning y=[-452.5, +452.5], z=286..502)
    shua_poly = make_cloud_shuatou_profile_yz()
    mb.add_extrude_yz(shua_poly, -30, 30, COL_ANG, "layer2_cloud_shuatou")

    # ------------------------------------------------------------------
    # 5. Z = 360 .. 430: Layer 2 Shibadou (第二层十八斗, 9 units)
    # ------------------------------------------------------------------
    # Central row (y=0): x = -360, -210, 0, +210, +360
    for cx in (-360, -210, 0, 210, 360):
        add_shibadou(mb, cx, 0, 360, COL_DOU, "layer2_shibadou_center")
    # Inner & outer rows (y=±160): x = -210, 0, +210
    for cy in (-160, 160):
        for cx in (-210, 0, 210):
            add_shibadou(mb, cx, cy, 360, COL_DOU, "layer2_shibadou_side")

    # ------------------------------------------------------------------
    # 6. Z = 430 .. 515: Three Fang beams (里拽枋 / 正心枋 / 挑檐枋)
    # ------------------------------------------------------------------
    for cy, name in [(-160, "inner_fang"), (0, "zhengxin_fang"), (160, "tiaoyan_fang")]:
        mb.add_box(-650, 650, cy - 30, cy + 30, 430, 515, COL_BEAM, name)

    # ------------------------------------------------------------------
    # 7. Z = 515 .. 755: Yanlin Purlin (檐檩, cylinder D=240 mm, cz=635)
    # ------------------------------------------------------------------
    mb.add_cylinder_x(-650, 650, 0, 635, 120.0, 32, COL_BEAM, "yanlin_purlin")

    return mb


# ---------------------------------------------------------------------------
# 3. Pure-Python Z-Buffer 3D Software Renderer (Perspective + Orthographic)
# ---------------------------------------------------------------------------
def _sub(a, b):
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])

def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])

def _dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def _norm(a):
    l = math.sqrt(_dot(a, a))
    return (a[0]/l, a[1]/l, a[2]/l) if l > 1e-12 else (0.0, 0.0, 1.0)


def render_shaded_view(mb, width, height, cam_pos, target, up=(0, 0, 1),
                       ortho_scale=None, bg=(248, 249, 251)):
    """Fast scanline Z-buffer renderer with Lambert + ambient shading."""
    fwd = _norm(_sub(target, cam_pos))
    right = _norm(_cross(fwd, up))
    true_up = _cross(right, fwd)
    light_dir = _norm((0.45, -0.65, 0.72))

    # Transform all vertices to camera space
    cam_v = []
    for x, y, z in mb.verts:
        dx, dy, dz = x - cam_pos[0], y - cam_pos[1], z - cam_pos[2]
        cx = dx*right[0] + dy*right[1] + dz*right[2]
        cy = dx*true_up[0] + dy*true_up[1] + dz*true_up[2]
        cz = dx*fwd[0] + dy*fwd[1] + dz*fwd[2]
        cam_v.append((cx, cy, cz))

    # Project to screen
    fov_f = width * 1.15
    scr = []
    for cx, cy, cz in cam_v:
        if ortho_scale is not None:
            sx = width * 0.5 + cx * ortho_scale
            sy = height * 0.5 - cy * ortho_scale
            scr.append((sx, sy, cz))
        else:
            d = max(cz, 1.0)
            sx = width * 0.5 + (cx / d) * fov_f
            sy = height * 0.5 - (cy / d) * fov_f
            scr.append((sx, sy, cz))

    img = Image.new("RGB", (width, height), bg)
    pix = img.load()
    zbuf = [1e18] * (width * height)

    for i0, i1, i2, col, _ in mb.faces:
        v0, v1, v2 = mb.verts[i0], mb.verts[i1], mb.verts[i2]
        n = _norm(_cross(_sub(v1, v0), _sub(v2, v0)))
        # Two-sided shading for robustness
        ndotl = abs(_dot(n, light_dir))
        shade = 0.36 + 0.64 * ndotl
        r = min(255, int(col[0] * shade))
        g = min(255, int(col[1] * shade))
        b = min(255, int(col[2] * shade))

        p0, p1, p2 = scr[i0], scr[i1], scr[i2]
        minx = max(0, int(math.floor(min(p0[0], p1[0], p2[0]))))
        maxx = min(width - 1, int(math.ceil(max(p0[0], p1[0], p2[0]))))
        miny = max(0, int(math.floor(min(p0[1], p1[1], p2[1]))))
        maxy = min(height - 1, int(math.ceil(max(p0[1], p1[1], p2[1]))))
        if minx > maxx or miny > maxy:
            continue

        denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(denom) < 1e-6:
            continue
        inv_d = 1.0 / denom

        for py in range(miny, maxy + 1):
            row_off = py * width
            y_c = py + 0.5
            for px in range(minx, maxx + 1):
                x_c = px + 0.5
                w0 = ((p1[1] - p2[1]) * (x_c - p2[0]) + (p2[0] - p1[0]) * (y_c - p2[1])) * inv_d
                if w0 < -1e-4:
                    continue
                w1 = ((p2[1] - p0[1]) * (x_c - p2[0]) + (p0[0] - p2[0]) * (y_c - p2[1])) * inv_d
                if w1 < -1e-4:
                    continue
                w2 = 1.0 - w0 - w1
                if w2 < -1e-4:
                    continue
                z = w0 * p0[2] + w1 * p1[2] + w2 * p2[2]
                idx = row_off + px
                if z < zbuf[idx]:
                    zbuf[idx] = z
                    pix[px, py] = (r, g, b)

    return img


# ---------------------------------------------------------------------------
# 4. CAD 3-View Overlay Verification (Project 3D onto exact CAD crops)
# ---------------------------------------------------------------------------
def project_3d_overlay_on_cad(mb, cad_path, out_path):
    """
    Auto-locate key CAD anchor coordinates on SJ-30 rendered sheet, then overlay
    our 3D orthographic projections (Red) directly on top of the CAD black lines.
    """
    cad = Image.open(cad_path).convert("RGB")
    W, H = cad.size

    # Crop regions matching the 3 orthographic views
    side_box  = (int(W*0.14), int(H*0.04), int(W*0.47), int(H*0.52))
    front_box = (int(W*0.49), int(H*0.04), int(W*0.88), int(H*0.48))
    plan_box  = (int(W*0.47), int(H*0.47), int(W*0.88), int(H*0.86))

    side_im  = cad.crop(side_box)
    front_im = cad.crop(front_box)
    plan_im  = cad.crop(plan_box)

    # Measure exact scale (px / mm) from the 755mm vertical dimension bar on side_im
    # Find the vertical extent of the purlin top (thick circle) & zuodou base on side_im
    # Note: In SJ-30 1:10 scale at 200 DPI, let's compute exact mm-to-px scale directly!
    # A3/A2 sheet? Let's detect the leftmost 755mm dimension line ticks automatically.
    def find_scale_and_origin_side(im):
        # Use the exact 755mm vertical dimension bar on the left of side_im (x in [5%..11%])
        sw, sh = im.size
        pix = im.load()
        # Find leftmost vertical dimension line (755mm total height)
        best_x = max(range(int(sw*0.04), int(sw*0.11)),
                     key=lambda x: sum(1 for y in range(int(sh*0.01), int(sh*0.65)) if pix[x, y][0] < 100))
        ys_dim = [y for y in range(int(sh*0.01), int(sh*0.65)) if pix[best_x, y][0] < 100]
        top_y_px = min(ys_dim) + 2
        z0_y_px = max(ys_dim) - 2
        px_per_mm = (z0_y_px - top_y_px) / 755.0

        # Detect horizontal center from the purlin circle (x in [48%..72%], y in [2%..23%])
        xs = []
        for y in range(int(sh*0.02), int(sh*0.23)):
            for x in range(int(sw*0.48), int(sw*0.72)):
                if pix[x, y][0] < 60:
                    xs.append(x)
        cx_px = 0.5 * (min(xs) + max(xs))
        return cx_px, z0_y_px, px_per_mm

    def find_origin_front(im, px_per_mm):
        # Find top horizontal purlin line (Z=755) and center of zuodou (X=0)
        sw, sh = im.size
        pix = im.load()
        # Top horizontal line of purlin in middle band x in [30%..80%]
        top_y = None
        for y in range(int(sh*0.02), int(sh*0.15)):
            dark = sum(1 for x in range(int(sw*0.30), int(sw*0.80)) if pix[x, y][0] < 80)
            if dark > (sw * 0.45):
                top_y = y
                break
        z0_y_px = top_y + 755.0 * px_per_mm
        # Center of central vertical gong/shuatou in z=[300..500]
        y_lo = int(z0_y_px - 480 * px_per_mm)
        y_hi = int(z0_y_px - 360 * px_per_mm)
        # Find central shuatou vertical edges around x in [50%..65%]
        col_scores = []
        for x in range(int(sw*0.48), int(sw*0.68)):
            c = sum(1 for y in range(y_lo, y_hi) if pix[x, y][0] < 80)
            col_scores.append((c, x))
        # Find two strongest vertical lines (x = ±30 mm of shuatou)
        strong = [x for c, x in col_scores if c > (y_hi - y_lo) * 0.65]
        cx_px = 0.5 * (min(strong) + max(strong)) if strong else sw * 0.585
        return cx_px, z0_y_px

    def find_origin_plan(im, px_per_mm):
        # Find center of central vertical shuatou (X=0) and central horizontal gong (Y=0)
        sw, sh = im.size
        pix = im.load()
        # Horizontal thick central line (Y=0) in x in [30%..90%], y in [30%..60%]
        best_y = max(range(int(sh*0.35), int(sh*0.58)),
                     key=lambda y: sum(1 for x in range(int(sw*0.28), int(sw*0.92)) if pix[x, y][0] < 80))
        # Vertical shuatou lines (X=±30mm) in y in [5%..25%]
        y_lo, y_hi = int(sh*0.06), int(sh*0.24)
        strong_x = [x for x in range(int(sw*0.50), int(sw*0.70))
                    if sum(1 for y in range(y_lo, y_hi) if pix[x, y][0] < 80) > (y_hi - y_lo) * 0.65]
        cx_px = 0.5 * (min(strong_x) + max(strong_x)) if strong_x else sw * 0.60
        return cx_px, float(best_y)

    scx, sz0, s_px = find_scale_and_origin_side(side_im)
    fcx, fz0 = find_origin_front(front_im, s_px)
    pcx, pcy = find_origin_plan(plan_im, s_px)

    # Helper to draw 3D silhouette/wireframe edges onto a CAD view
    def draw_wireframe(base_im, proj_fn, color=(230, 45, 45)):
        im = base_im.copy()
        draw = ImageDraw.Draw(im)
        # Draw unique edges of quads/triangles (skip internal triangulation diagonals on flat faces?
        # Even cleaner: draw boundary + sharp feature edges!)
        # Build edge -> face normals map
        edge_normals = {}
        for i0, i1, i2, _, part in mb.faces:
            if part in ("pingbanfang", "column_tenon"):
                continue
            v0, v1, v2 = mb.verts[i0], mb.verts[i1], mb.verts[i2]
            n = _norm(_cross(_sub(v1, v0), _sub(v2, v0)))
            for a, b in ((i0, i1), (i1, i2), (i2, i0)):
                p_a = tuple(round(c, 2) for c in mb.verts[a])
                p_b = tuple(round(c, 2) for c in mb.verts[b])
                key = (p_a, p_b) if p_a < p_b else (p_b, p_a)
                edge_normals.setdefault(key, []).append(n)
        for (pa, pb), norms in edge_normals.items():
            # Keep boundary edges or crease edges (angle > 18 deg)
            keep = False
            if len(norms) == 1:
                keep = True
            else:
                for i in range(len(norms)):
                    for j in range(i + 1, len(norms)):
                        if _dot(norms[i], norms[j]) < 0.94:
                            keep = True
                            break
                    if keep:
                        break
            if keep:
                u0, v0 = proj_fn(*pa)
                u1, v1 = proj_fn(*pb)
                draw.line([(u0, v0), (u1, v1)], fill=color, width=2)
        return im

    ov_side  = draw_wireframe(side_im,  lambda x, y, z: (scx + y * s_px, sz0 - z * s_px))
    ov_front = draw_wireframe(front_im, lambda x, y, z: (fcx + x * s_px, fz0 - z * s_px))
    ov_plan  = draw_wireframe(plan_im,  lambda x, y, z: (pcx + x * s_px, pcy - y * s_px))

    # Compose 3 panels side-by-side
    th = 680
    panels = []
    for im, title in [(ov_side, "Side Elevation (YZ) Overlay"),
                      (ov_front, "Front Elevation (XZ) Overlay"),
                      (ov_plan, "Reflected Plan (XY) Overlay")]:
        scale = th / im.height
        nw = int(im.width * scale)
        r_im = im.resize((nw, th), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (nw + 20, th + 50), (255, 255, 255))
        canvas.paste(r_im, (10, 42))
        d = ImageDraw.Draw(canvas)
        d.text((14, 12), title + "   [Black: CAD, Red: 3D Projection]", fill=(20, 20, 20))
        panels.append(canvas)

    total_w = sum(p.width for p in panels)
    out = Image.new("RGB", (total_w, th + 50), (255, 255, 255))
    x_off = 0
    for p in panels:
        out.paste(p, (x_off, 0))
        x_off += p.width
    out.save(out_path)
    return s_px


def main():
    os.makedirs("cad_3view_demo", exist_ok=True)
    mb = build_sj30_dougong()
    print(f"Built SJ-30 3D Dougong: {len(mb.verts)} vertices, {len(mb.faces)} triangles")

    obj_path = "cad_3view_demo/sj30_baoxia_zhutouke.obj"
    ply_path = "cad_3view_demo/sj30_baoxia_zhutouke.ply"
    mb.save_obj(obj_path)
    mb.save_ply(ply_path)
    print(f"Saved: {obj_path}, {ply_path}")

    # Render 4-panel 3D preview
    views = [
        ("3D Isometric (Front-Right)", (1450, 1550, 950),  (0, 0, 310)),
        ("3D Upward Eave View",        (1200, 1400, -180), (0, 0, 320)),
        ("3D Side-Rear Isometric",     (-1450, 1450, 820), (0, 0, 310)),
        ("3D Top-Front Overview",      (950, -1550, 1350), (0, 0, 310)),
    ]
    pw, ph = 640, 520
    grid = Image.new("RGB", (pw * 2, ph * 2), (255, 255, 255))
    for idx, (label, cam, tgt) in enumerate(views):
        im = render_shaded_view(mb, pw, ph, cam, tgt)
        d = ImageDraw.Draw(im)
        d.rectangle([(0, 0), (pw, 32)], fill=(238, 241, 246))
        d.text((12, 9), label, fill=(25, 30, 40))
        gx = (idx % 2) * pw
        gy = (idx // 2) * ph
        grid.paste(im, (gx, gy))
    preview_path = "cad_3view_demo/sj30_3d_preview.png"
    grid.save(preview_path)
    print(f"Saved 3D preview: {preview_path}")

    # Orthographic 3-view CAD overlay verification
    ov_path = "cad_3view_demo/sj30_3view_overlay_check.png"
    s_px = project_3d_overlay_on_cad(mb, "cad_3view_demo/sj30-10.png", ov_path)
    print(f"Saved 3-view CAD overlay: {ov_path} (scale={s_px:.3f} px/mm)")


if __name__ == "__main__":
    main()
