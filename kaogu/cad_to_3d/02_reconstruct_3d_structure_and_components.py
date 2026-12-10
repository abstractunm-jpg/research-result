#!/usr/bin/env python3
"""
Step 2 (v3 - TRUE 3D VOLUMETRIC COMPLEX COMPONENTS):
Eliminates flat 2D card cutouts by reconstructing TRUE 3D volumetric surfaces directly from
multi-view orthographic CAD drawings using 3 principled 3D geometric lifting operators:

  1. Surface of Revolution (轴对称旋转体) -> 宝顶 (Baoding spherical/urn finial) & column bases
     using closed interior silhouette from West elevation + circular plan from Roof view.
  2. 2-View Orthographic Visual Hull Voxel Carving (双正交视图体素雕刻):
       V(x, y, z) = M_view1(Pi_1(x,y,z)) AND M_view2(Pi_2(x,y,z))
     -> 抱厦斗拱群 (Baoxia Dougong: East(Y,Z) ∩ Sec22_Baoxia(X,Z) 1:50!)
     -> 正吻与正脊 (Rear/Front Chiwen: West/East(Y,Z) ∩ South/Sec22(X,Z)!)
  3. Closed-Silhouette Medial-Axis 3D Inflation (闭合剪影距离场圆雕膨胀):
     -> 垂兽 & 仙人走兽 (all 10 diagonal ridges) & 雀替/门窗浮雕 -> closed rounded 3D bodies!
"""
import os
import math
import struct
from collections import deque
from PIL import Image

UPLOAD_DIR = "/home/ctq/.gemini/antigravity/brain/872d00ec-1c95-41c4-ae19-bf4a5bc9a535/.user_uploaded"
OUT_DIR = "/home/ctq/下载/work/cad_to_3d/output"
os.makedirs(OUT_DIR, exist_ok=True)

CAD_TO_ENU = {
    "pivot_x": 8.155,
    "pivot_y": 0.0,
    "enu_x": -30.65,
    "enu_y": -6.22,
    "enu_z0": -0.78,
    "yaw_deg": 1.45,
    "scale": 1.000,
}

DRAWING_CALIB = {
    "south": {
        "file": "media_1796195936599_2463fddb.jpg",
        "axis": "X", "sign_h": +1.0,
        "u0": 173.5, "scale_h": 17.075,
        "v0": 327.0, "scale_v": 16.988,
        "text_boxes": [(4.0, 12.6, 10.2, 11.4), (23.5, 30.8, 7.2, 8.6), (35.0, 41.2, 5.4, 6.4)],
    },
    "north": {
        "file": "media_1796195936602_e72f55cd.jpg",
        "axis": "X", "sign_h": -1.0,
        "u0": 852.5, "scale_h": 17.075,
        "v0": 332.0, "scale_v": 16.988,
        "text_boxes": [(2.2, 14.0, 9.8, 11.2), (22.5, 30.5, 7.0, 8.8), (35.0, 40.5, 5.2, 6.2)],
    },
    "east": {
        "file": "media_1796195936597_abc29a00.jpg",
        "axis": "Y", "sign_h": +1.0,
        "u0": 512.25, "scale_h": 26.184,
        "v0": 475.0, "scale_v": 26.036,
        "text_boxes": [(-6.5, 6.5, 7.6, 10.6), (-5.0, 5.5, 4.9, 6.9), (-7.8, -1.5, 4.75, 5.25), (1.2, 7.8, 4.75, 5.25)],
    },
    "west": {
        "file": "media_1796195936603_5b1f48d4.jpg",
        "axis": "Y", "sign_h": -1.0,
        "u0": 507.0, "scale_h": 26.157,
        "v0": 499.0, "scale_v": 26.095,
        "text_boxes": [(-6.5, 6.5, 8.6, 10.3), (-6.5, 5.5, 7.2, 8.2), (-6.5, 1.5, 6.3, 7.1), (-4.2, 4.2, 3.0, 3.85)],
    },
    "sec22_hou": {
        "file": "media_1796195936578_f9219e75.jpg",
        "axis": "X", "sign_h": +1.0,
        "u0": 286.0, "scale_h": 26.167,
        "v0": 507.0, "scale_v": 26.095,
        "text_boxes": [(-2.5, 6.0, 10.2, 14.8), (4.8, 12.2, 3.0, 5.0), (-4.5, -1.2, 2.8, 5.0)],
    },
    "sec55_hou": {
        "file": "media_1796195936618_e0a665a8.jpg",
        "axis": "Y", "sign_h": +1.0,
        "u0": 511.0, "scale_h": 26.265,
        "v0": 504.0, "scale_v": 26.153,
        "text_boxes": [(4.5, 10.5, 11.8, 13.6)],
    },
    "sec22_baoxia": {
        "file": "media_1796195936586_9344ffa3.jpg",
        "axis": "X", "sign_h": +1.0,
        "u0": 277.0 - 35.195 * 51.356, "scale_h": 51.356,
        "v0": 472.0, "scale_v": 51.420,
        "text_boxes": [(37.5, 44.5, 6.6, 7.9), (41.8, 46.5, 3.5, 5.0)],
    },
}

AXIS_X = {
    "1": 0.000, "2": 5.260, "3": 11.050, "4": 16.280, "5": 19.590,
    "6": 22.995, "7": 26.810, "8": 30.640, "9": 34.025, "10": 35.195,
    "11": 39.365, "12": 40.725,
}
AXIS_Y = {
    "A": -9.290, "B": -6.090, "C": -2.900, "D": -2.220,
    "E": 2.260, "F": 2.820, "G": 6.090, "H": 9.290,
}

def cad_to_enu(xc, yc, zc):
    rad = math.radians(CAD_TO_ENU["yaw_deg"])
    c, s = math.cos(rad), math.sin(rad)
    dx = (xc - CAD_TO_ENU["pivot_x"]) * CAD_TO_ENU["scale"]
    dy = (yc - CAD_TO_ENU["pivot_y"]) * CAD_TO_ENU["scale"]
    xe = c * dx - s * dy + CAD_TO_ENU["enu_x"]
    ye = s * dx + c * dy + CAD_TO_ENU["enu_y"]
    ze = zc * CAD_TO_ENU["scale"] + CAD_TO_ENU["enu_z0"]
    return xe, ye, ze

def write_ply(path, points_rgb):
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(points_rgb)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    buf = bytearray(len(points_rgb) * 15)
    for idx, (x, y, z, r, g, b) in enumerate(points_rgb):
        struct.pack_into("<fffBBB", buf, idx * 15, x, y, z, r, g, b)
    with open(path, "wb") as f:
        f.write(header)
        f.write(buf)
    print(f"Wrote {len(points_rgb):7d} pts -> {path}")

def load_cleaned_binary(view_name, thresh=185):
    cfg = DRAWING_CALIB[view_name]
    im = Image.open(os.path.join(UPLOAD_DIR, cfg["file"])).convert("L")
    W, H = im.size
    pix = im.load()
    ink = [[False] * W for _ in range(H)]
    for v in range(H):
        zm = (cfg["v0"] - v) / cfg["scale_v"]
        for u in range(W):
            if pix[u, v] >= thresh:
                continue
            hm = (u - cfg["u0"]) / cfg["scale_h"] * cfg["sign_h"]
            if not any(h0 <= hm <= h1 and z0 <= zm <= z1 for h0, h1, z0, z1 in cfg["text_boxes"]):
                ink[v][u] = True
    return W, H, ink, cfg, pix

# ---------------------------------------------------------------------------
# CORE 2D->3D VOLUMETRIC OPERATORS
# ---------------------------------------------------------------------------
def fill_closed_silhouette(sub_ink, close_radius=1, flood_bottom=False):
    """
    Convert a 2D line-drawing ink patch into a SOLID filled foreground silhouette mask:
    1) Morphological closing seals tiny 1px JPEG gaps in CAD contours.
    2) Flood-fill exterior background from borders (top/left/right, and optionally bottom for hanging brackets!).
    3) Everything not reached by exterior flood-fill is TRUE SOLID INTERIOR!
    """
    h = len(sub_ink)
    w = len(sub_ink[0]) if h else 0
    if h == 0 or w == 0:
        return []
    closed = [[False] * w for _ in range(h)]
    for r in range(h):
        for c in range(w):
            if sub_ink[r][c]:
                for dr in range(-close_radius, close_radius + 1):
                    rr = r + dr
                    if 0 <= rr < h:
                        for dc in range(-close_radius, close_radius + 1):
                            cc = c + dc
                            if 0 <= cc < w:
                                closed[rr][cc] = True

    ext = [[False] * w for _ in range(h)]
    q = deque()
    for c in range(w):
        if not closed[0][c]:
            ext[0][c] = True; q.append((0, c))
        if flood_bottom and not closed[h - 1][c] and not ext[h - 1][c]:
            ext[h - 1][c] = True; q.append((h - 1, c))
    for r in range(h):
        if not closed[r][0] and not ext[r][0]:
            ext[r][0] = True; q.append((r, 0))
        if not closed[r][w - 1] and not ext[r][w - 1]:
            ext[r][w - 1] = True; q.append((r, w - 1))
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w and not ext[rr][cc] and not closed[rr][cc]:
                ext[rr][cc] = True
                q.append((rr, cc))

    return [[not ext[r][c] for c in range(w)] for r in range(h)]

def compute_2d_distance_inside(solid):
    """Exact 2-pass Chamfer/Manhattan-Euclidean distance from boundary inside a solid binary mask."""
    h = len(solid)
    w = len(solid[0]) if h else 0
    INF = 1e6
    dt = [[0.0 if not solid[r][c] else INF for c in range(w)] for r in range(h)]
    # Forward pass
    for r in range(h):
        for c in range(w):
            if dt[r][c] == 0.0: continue
            best = dt[r][c]
            if r > 0: best = min(best, dt[r-1][c] + 1.0)
            if c > 0: best = min(best, dt[r][c-1] + 1.0)
            if r > 0 and c > 0: best = min(best, dt[r-1][c-1] + 1.414)
            if r > 0 and c + 1 < w: best = min(best, dt[r-1][c+1] + 1.414)
            dt[r][c] = best
    # Backward pass
    for r in range(h - 1, -1, -1):
        for c in range(w - 1, -1, -1):
            if dt[r][c] == 0.0: continue
            best = dt[r][c]
            if r + 1 < h: best = min(best, dt[r+1][c] + 1.0)
            if c + 1 < w: best = min(best, dt[r][c+1] + 1.0)
            if r + 1 < h and c + 1 < w: best = min(best, dt[r+1][c+1] + 1.414)
            if r + 1 < h and c > 0: best = min(best, dt[r+1][c-1] + 1.414)
            dt[r][c] = best
    return dt

def reconstruct_surface_of_revolution(ink, W, H, cfg, h_range, z_range, center_x, center_y,
                                      n_theta=36, color=(255, 110, 210)):
    """
    OPERATOR 1 — True 3D Surface of Revolution (轴对称 3D 旋转体):
    Extracts the closed solid silhouette of an axisymmetric finial (宝顶), measures its exact
    outer radius r(z) at every pixel row z, and revolves it 360° around (center_x, center_y)
    to produce a plump, closed, watertight 3D spherical/urn finial surface!
    """
    u_a = int(round(cfg["u0"] + cfg["sign_h"] * h_range[0] * cfg["scale_h"]))
    u_b = int(round(cfg["u0"] + cfg["sign_h"] * h_range[1] * cfg["scale_h"]))
    u0, u1 = max(0, min(u_a, u_b)), min(W - 1, max(u_a, u_b))
    v0 = max(0, int(round(cfg["v0"] - z_range[1] * cfg["scale_v"])))
    v1 = min(H - 1, int(round(cfg["v0"] - z_range[0] * cfg["scale_v"])))

    sub = [[ink[v][u] for u in range(u0, u1 + 1)] for v in range(v0, v1 + 1)]
    solid = fill_closed_silhouette(sub, close_radius=1)
    sh, sw = len(solid), len(solid[0])

    # Measure horizontal radius r(z) at every row, with vertical interpolation for crisp sampling
    radii = []
    for r in range(sh):
        cols = [c for c in range(sw) if solid[r][c]]
        if not cols:
            continue
        zm = (cfg["v0"] - (v0 + r)) / cfg["scale_v"]
        radius_m = 0.5 * (max(cols) - min(cols) + 1) / cfg["scale_h"]
        radii.append((zm, radius_m))

    out = []
    # Sample densely along meridians and parallels (interpolating between adjacent rows for seamless 3D shell!)
    for i in range(len(radii)):
        z_cur, r_cur = radii[i]
        # Sub-step 2x vertically for ultra-smooth 3D sphere appearance
        sub_list = [(z_cur, r_cur)]
        if i + 1 < len(radii):
            z_nxt, r_nxt = radii[i + 1]
            sub_list.append((0.5 * (z_cur + z_nxt), 0.5 * (r_cur + r_nxt)))
        for zm, rad in sub_list:
            n_t = max(8, int(n_theta * max(0.25, rad / 0.45)))
            for it in range(n_t):
                ang = 2.0 * math.pi * it / n_t
                # Subtle directional shading in RGB so 3D sphericity pops clearly!
                shade = 0.78 + 0.22 * math.cos(ang - 0.7)
                px = center_x + rad * math.cos(ang)
                py = center_y + rad * math.sin(ang)
                out.append((px, py, zm, int(color[0]*shade), int(color[1]*shade), int(color[2]*shade)))
    return out

def reconstruct_2view_visual_hull(ink_yz, cfg_yz, ink_xz, cfg_xz,
                                  x_range, y_range, z_range,
                                  voxel_size=0.035, color=(245, 180, 45),
                                  fill_yz=True, fill_xz=True,
                                  flood_bottom_yz=False, flood_bottom_xz=False, close_radius=1):
    def make_mask(ink, cfg, h_min, h_max, z_min, z_max, do_fill, fb):
        W, H = len(ink[0]), len(ink)
        u_a = int(round(cfg["u0"] + cfg["sign_h"] * h_min * cfg["scale_h"]))
        u_b = int(round(cfg["u0"] + cfg["sign_h"] * h_max * cfg["scale_h"]))
        u0, u1 = max(0, min(u_a, u_b)), min(W - 1, max(u_a, u_b))
        v0 = max(0, int(round(cfg["v0"] - z_max * cfg["scale_v"])))
        v1 = min(H - 1, int(round(cfg["v0"] - z_min * cfg["scale_v"])))
        sub = [[ink[v][u] for u in range(u0, u1 + 1)] for v in range(v0, v1 + 1)]
        m = fill_closed_silhouette(sub, close_radius=close_radius, flood_bottom=fb) if do_fill else sub
        return m, u0, v0

    myz, u0_yz, v0_yz = make_mask(ink_yz, cfg_yz, y_range[0], y_range[1], z_range[0], z_range[1], fill_yz, flood_bottom_yz)
    mxz, u0_xz, v0_xz = make_mask(ink_xz, cfg_xz, x_range[0], x_range[1], z_range[0], z_range[1], fill_xz, flood_bottom_xz)
    hyz, wyz = len(myz), len(myz[0])
    hxz, wxz = len(mxz), len(mxz[0])

    nx = max(2, int(math.ceil((x_range[1] - x_range[0]) / voxel_size)))
    ny = max(2, int(math.ceil((y_range[1] - y_range[0]) / voxel_size)))
    nz = max(2, int(math.ceil((z_range[1] - z_range[0]) / voxel_size)))

    # Precompute voxel index -> mask lookup
    xs = [x_range[0] + (x_range[1] - x_range[0]) * (ix + 0.5) / nx for ix in range(nx)]
    ys = [y_range[0] + (y_range[1] - y_range[0]) * (iy + 0.5) / ny for iy in range(ny)]
    zs = [z_range[0] + (z_range[1] - z_range[0]) * (iz + 0.5) / nz for iz in range(nz)]

    # Build 3D boolean occupancy grid V[iz][iy][ix]
    V = [[[False] * nx for _ in range(ny)] for _ in range(nz)]
    for iz, zm in enumerate(zs):
        vyz = int(round(cfg_yz["v0"] - zm * cfg_yz["scale_v"])) - v0_yz
        vxz = int(round(cfg_xz["v0"] - zm * cfg_xz["scale_v"])) - v0_xz
        if not (0 <= vyz < hyz and 0 <= vxz < hxz):
            continue
        row_yz = myz[vyz]
        row_xz = mxz[vxz]
        # Pre-check x-occupancy for this z
        x_ok = []
        for ix, xm in enumerate(xs):
            uxz = int(round(cfg_xz["u0"] + cfg_xz["sign_h"] * xm * cfg_xz["scale_h"])) - u0_xz
            x_ok.append(0 <= uxz < wxz and row_xz[uxz])
        if not any(x_ok):
            continue
        for iy, ym in enumerate(ys):
            uyz = int(round(cfg_yz["u0"] + cfg_yz["sign_h"] * ym * cfg_yz["scale_h"])) - u0_yz
            if not (0 <= uyz < wyz and row_yz[uyz]):
                continue
            for ix in range(nx):
                if x_ok[ix]:
                    V[iz][iy][ix] = True

    # Extract ONLY 3D outer boundary surface voxels (6-connected exterior neighbor check)
    out = []
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                if not V[iz][iy][ix]:
                    continue
                is_surf = (
                    ix == 0 or ix == nx - 1 or iy == 0 or iy == ny - 1 or iz == 0 or iz == nz - 1
                    or not V[iz][iy][ix - 1] or not V[iz][iy][ix + 1]
                    or not V[iz][iy - 1][ix] or not V[iz][iy + 1][ix]
                    or not V[iz - 1][iy][ix] or not V[iz + 1][iy][ix]
                )
                if is_surf:
                    # Subtle normal-based shading for crisp 3D depth perception
                    nx_n = (0 if ix+1<nx and V[iz][iy][ix+1] else 1) - (0 if ix>0 and V[iz][iy][ix-1] else 1)
                    nz_n = (0 if iz+1<nz and V[iz+1][iy][ix] else 1) - (0 if iz>0 and V[iz-1][iy][ix] else 1)
                    shade = max(0.68, min(1.0, 0.84 + 0.08 * nx_n + 0.08 * nz_n))
                    out.append((xs[ix], ys[iy], zs[iz],
                                int(color[0]*shade), int(color[1]*shade), int(color[2]*shade)))
    return out

def inflate_closed_silhouette_3d(ink, W, H, cfg, h_range, z_range,
                                 map_hz_to_base_and_normal,
                                 max_half_thick=0.22, color=(255, 100, 215),
                                 exclude_below_fn=None, close_radius=1):
    """
    OPERATOR 3 — Closed-Silhouette Medial-Axis 3D Volumetric Inflation (圆雕球面膨胀):
    Turns any 2D closed architectural silhouette (正吻, 垂兽, 仙人走兽, 雀替) into a CLOSED,
    ROUNDED 3D VOLUMETRIC SHELL whose front & back surfaces smoothly bulge from 0 at the outline
    to full 3D girth along the medial axis:
        offset(u, v) = ± max_half_thick * sqrt(d_norm * (2 - d_norm))
    AND stitches the perimeter rim so the 3D shell is completely closed from EVERY angle!
    """
    u_a = int(round(cfg["u0"] + cfg["sign_h"] * h_range[0] * cfg["scale_h"]))
    u_b = int(round(cfg["u0"] + cfg["sign_h"] * h_range[1] * cfg["scale_h"]))
    u0, u1 = max(0, min(u_a, u_b)), min(W - 1, max(u_a, u_b))
    v0 = max(0, int(round(cfg["v0"] - z_range[1] * cfg["scale_v"])))
    v1 = min(H - 1, int(round(cfg["v0"] - z_range[0] * cfg["scale_v"])))
    if u1 <= u0 or v1 <= v0:
        return []

    # Build ink subgrid (optionally clipping below roof slope so only ornaments above roof are solid!)
    sh, sw = v1 - v0 + 1, u1 - u0 + 1
    sub = [[False] * sw for _ in range(sh)]
    for r in range(sh):
        zm = (cfg["v0"] - (v0 + r)) / cfg["scale_v"]
        for c in range(sw):
            if not ink[v0 + r][u0 + c]:
                continue
            hm = ((u0 + c) - cfg["u0"]) / cfg["scale_h"] * cfg["sign_h"]
            if exclude_below_fn is not None:
                z_lo, z_hi = exclude_below_fn(hm)
                if not (z_lo <= zm <= z_hi):
                    continue
            sub[r][c] = True

    solid = fill_closed_silhouette(sub, close_radius=close_radius)
    dt = compute_2d_distance_inside(solid)
    d_max = max((dt[r][c] for r in range(sh) for c in range(sw)), default=1.0)
    if d_max < 1.0:
        return []
    # Clamp local effective max radius so small figurines stay plumply spherical (ratio ~1:1 with width!)
    px_per_m = 0.5 * (cfg["scale_h"] + cfg["scale_v"])
    cap_px = max(2.0, min(d_max, max_half_thick * px_per_m))

    out = []
    for r in range(sh):
        zm = (cfg["v0"] - (v0 + r)) / cfg["scale_v"]
        for c in range(sw):
            d = dt[r][c]
            if d <= 0.0:
                continue
            hm = ((u0 + c) - cfg["u0"]) / cfg["scale_h"] * cfg["sign_h"]
            res = map_hz_to_base_and_normal(hm, zm)
            if res is None:
                continue
            bx, by, bz, nx, ny = res
            # Smooth elliptical/spherical dome profile: 0 at edge, full girth at medial axis!
            d_norm = min(1.0, d / cap_px)
            half_t = (cap_px / px_per_m) * math.sqrt(d_norm * (2.0 - d_norm))
            # Boundary pixels stitch the side rim smoothly across [-half_t, +half_t]
            if d <= 1.5:
                n_rim = 3
                for k in range(n_rim):
                    off = -half_t + (2.0 * half_t) * k / max(1, n_rim - 1)
                    out.append((bx + nx*off, by + ny*off, bz, int(color[0]*0.82), int(color[1]*0.82), int(color[2]*0.82)))
            else:
                # Front & back inflated 3D dome surfaces with subtle lighting shade!
                shade_f = 0.78 + 0.22 * d_norm
                shade_b = 0.70 + 0.20 * d_norm
                out.append((bx + nx*half_t, by + ny*half_t, bz,
                            int(color[0]*shade_f), int(color[1]*shade_f), int(color[2]*shade_f)))
                out.append((bx - nx*half_t, by - ny*half_t, bz,
                            int(color[0]*shade_b), int(color[1]*shade_b), int(color[2]*shade_b)))
    return out

# ---------------------------------------------------------------------------
# Standard Geometric Helpers (Wireframe, Cylinders, Plinth, Walls)
# ---------------------------------------------------------------------------
def sample_segment_3d(p0, p1, step=0.04, color=(255, 60, 60)):
    dx, dy, dz = p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]
    n = max(2, int(math.ceil(math.sqrt(dx*dx + dy*dy + dz*dz) / step)))
    return [(p0[0]+dx*(i/n), p0[1]+dy*(i/n), p0[2]+dz*(i/n), color[0], color[1], color[2]) for i in range(n + 1)]

def sample_polyline_3d(pts, step=0.04, color=(255, 60, 60)):
    out = []
    for i in range(len(pts) - 1):
        out.extend(sample_segment_3d(pts[i], pts[i+1], step=step, color=color))
    return out

def fit_poly_curve(pts, deg=2):
    if len(pts) <= deg + 1:
        return lambda x: pts[0][1] if pts else 0.0
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    xc, xr = 0.5*(min(xs)+max(xs)), max(1e-6, 0.5*(max(xs)-min(xs)))
    xn = [(x - xc)/xr for x in xs]
    m = deg + 1
    A = [[0.0]*m for _ in range(m)]; b = [0.0]*m
    for u, y in zip(xn, ys):
        pows = [u**k for k in range(2*deg + 1)]
        for i in range(m):
            b[i] += pows[i]*y
            for j in range(m): A[i][j] += pows[i+j]
    for i in range(m):
        piv = max(range(i, m), key=lambda r: abs(A[r][i]))
        A[i], A[piv] = A[piv], A[i]; b[i], b[piv] = b[piv], b[i]
        for r in range(i+1, m):
            f = A[r][i]/(A[i][i]+1e-12)
            for c in range(i, m): A[r][c] -= f*A[i][c]
            b[r] -= f*b[i]
    coeff = [0.0]*m
    for i in range(m-1, -1, -1):
        coeff[i] = (b[i] - sum(A[i][c]*coeff[c] for c in range(i+1, m)))/(A[i][i]+1e-12)
    return lambda x: sum(coeff[k]*(((x-xc)/xr)**k) for k in range(m))

def extract_upper_roof_profile(ink, W, H, cfg, h_min, h_max, z_min, z_max, step_m=0.10):
    raw = []
    for i in range(int((h_max - h_min)/step_m) + 1):
        hm = h_min + i*step_m
        u = int(round(cfg["u0"] + cfg["sign_h"]*hm*cfg["scale_h"]))
        if not (0 <= u < W): continue
        v_top = max(0, int(round(cfg["v0"] - z_max*cfg["scale_v"])))
        v_bot = min(H - 1, int(round(cfg["v0"] - z_min*cfg["scale_v"])))
        for v in range(v_top, v_bot + 1):
            if ink[v][u]:
                raw.append((hm, (cfg["v0"] - v)/cfg["scale_v"]))
                break
    smoothed = []
    for i in range(len(raw)):
        zs = sorted(raw[j][1] for j in range(max(0, i-4), min(len(raw), i+5)))
        smoothed.append((raw[i][0], zs[max(0, int(len(zs)*0.20))]))
    return smoothed

def build_cylinder(cx, cy, z0, z1, radius, step_z=0.07, n_theta=18, color=(195, 65, 50)):
    out = []
    nz = max(2, int((z1 - z0) / step_z))
    for iz in range(nz + 1):
        z = z0 + (z1 - z0) * iz / nz
        for it in range(n_theta):
            ang = 2.0 * math.pi * it / n_theta
            out.append((cx + radius*math.cos(ang), cy + radius*math.sin(ang), z, color[0], color[1], color[2]))
    return out

def build_box_surface(x0, x1, y0, y1, z0, z1, step=0.18, color=(175, 175, 180)):
    out = []
    nx, ny, nz = max(1, int((x1-x0)/step)), max(1, int((y1-y0)/step)), max(1, int((z1-z0)/step))
    for ix in range(nx+1):
        x = x0 + (x1-x0)*ix/nx
        for iy in range(ny+1):
            y = y0 + (y1-y0)*iy/ny
            out.append((x, y, z1, *color)); out.append((x, y, z0, *color))
        for iz in range(nz+1):
            z = z0 + (z1-z0)*iz/nz
            out.append((x, y0, z, *color)); out.append((x, y1, z, *color))
    for iy in range(ny+1):
        y = y0 + (y1-y0)*iy/ny
        for iz in range(nz+1):
            z = z0 + (z1-z0)*iz/nz
            out.append((x0, y, z, *color)); out.append((x1, y, z, *color))
    return out

def backproject_elevation_band(ink, W, H, cfg, h_range, z_range, plane_axis, plane_coord,
                               thickness=0.16, n_layers=3, color=(70, 175, 245),
                               exclude_h_centers=None, exclude_half_w=0.25):
    out = []
    u_a = int(round(cfg["u0"] + cfg["sign_h"]*h_range[0]*cfg["scale_h"]))
    u_b = int(round(cfg["u0"] + cfg["sign_h"]*h_range[1]*cfg["scale_h"]))
    u0, u1 = max(0, min(u_a, u_b)), min(W-1, max(u_a, u_b))
    v0 = max(0, int(round(cfg["v0"] - z_range[1]*cfg["scale_v"])))
    v1 = min(H-1, int(round(cfg["v0"] - z_range[0]*cfg["scale_v"])))
    offsets = [0.0] if n_layers <= 1 else [-thickness/2.0 + thickness*k/(n_layers-1) for k in range(n_layers)]
    for v in range(v0, v1 + 1):
        zm = (cfg["v0"] - v)/cfg["scale_v"]
        for u in range(u0, u1 + 1):
            if not ink[v][u]: continue
            hm = (u - cfg["u0"])/cfg["scale_h"]*cfg["sign_h"]
            if exclude_h_centers and any(abs(hm - hc) < exclude_half_w for hc in exclude_h_centers):
                continue
            for off in offsets:
                if plane_axis == "Y": out.append((hm, plane_coord + off, zm, *color))
                else: out.append((plane_coord + off, hm, zm, *color))
    return out

def main():
    print("=== Loading & cleaning CAD drawings ===")
    Ws, Hs, ink_s, cfg_s, _ = load_cleaned_binary("south", thresh=185)
    Wn, Hn, ink_n, cfg_n, _ = load_cleaned_binary("north", thresh=185)
    We, He, ink_e, cfg_e, _ = load_cleaned_binary("east", thresh=185)
    Ww, Hw, ink_w, cfg_w, _ = load_cleaned_binary("west", thresh=185)
    W22, H22, ink_22, cfg_22, _ = load_cleaned_binary("sec22_hou", thresh=185)
    W55, H55, ink_55, cfg_55, _ = load_cleaned_binary("sec55_hou", thresh=185)
    Wbx, Hbx, ink_bx, cfg_bx, _ = load_cleaned_binary("sec22_baoxia", thresh=185)

    wireframe_cad = []
    components_cad = []
    volumetric_showcase = []  # Dedicated PLY for inspecting true 3D volumetric details!

    COL_RIDGE, COL_EAVE, COL_RIB = (255, 45, 45), (255, 145, 0), (255, 95, 95)
    COL_BEAM, COL_COLAX, COL_PLINTH = (0, 200, 255), (50, 220, 90), (180, 180, 255)

    # -----------------------------------------------------------------------
    # PART A: EXACT 3D STRUCTURAL WIREFRAME (Rear + Xieshan Front + Baoxia)
    # -----------------------------------------------------------------------
    rear_west_slope_raw = extract_upper_roof_profile(ink_s, Ws, Hs, cfg_s, -2.8, 7.6, 6.2, 15.6, 0.15)
    rear_west_y_raw     = extract_upper_roof_profile(ink_w, Ww, Hw, cfg_w, 3.6, 12.1, 6.2, 15.6, 0.15)
    front_west_raw      = extract_upper_roof_profile(ink_s, Ws, Hs, cfg_s, 19.0, 26.5, 5.6, 11.8, 0.15)
    front_east_raw      = extract_upper_roof_profile(ink_s, Ws, Hs, cfg_s, 27.1, 34.8, 5.6, 11.8, 0.15)
    baoxia_raw          = extract_upper_roof_profile(ink_s, Ws, Hs, cfg_s, 35.0, 42.5, 4.6, 7.5, 0.12)

    fit_rear_w  = fit_poly_curve(rear_west_slope_raw, deg=2)
    fit_rear_wy = fit_poly_curve(rear_west_y_raw, deg=2)
    fit_front_w = fit_poly_curve(front_west_raw, deg=2)
    fit_front_e = fit_poly_curve(front_east_raw, deg=2)
    fit_baoxia  = fit_poly_curve(baoxia_raw, deg=3)

    x_rr, y_rr_half, z_rr = 8.155, 3.30, 15.35
    rear_x_west, rear_x_east = -3.08, 19.60
    rear_y_south, rear_y_north = -12.22, +12.22
    z_eave_mid_rear, z_eave_corner_rear = 6.19, 7.45

    wireframe_cad.extend(sample_segment_3d((x_rr, -y_rr_half, z_rr), (x_rr, +y_rr_half, z_rr), 0.04, COL_RIDGE))

    def rear_hip_z(t):
        y_eval = y_rr_half + (rear_y_north - y_rr_half) * t
        z_fit = fit_rear_wy(y_eval)
        z0_f, z1_f = fit_rear_wy(y_rr_half), fit_rear_wy(rear_y_north)
        u_norm = (z_fit - z1_f) / max(1e-6, z0_f - z1_f)
        return z_eave_corner_rear + (z_rr - z_eave_corner_rear) * max(0.0, min(1.0, u_norm))

    def rear_mid_z(t):
        x_eval = x_rr - (x_rr - rear_x_west) * t
        z_fit = fit_rear_w(x_eval)
        z0_f, z1_f = fit_rear_w(x_rr), fit_rear_w(rear_x_west)
        u_norm = (z_fit - z1_f) / max(1e-6, z0_f - z1_f)
        return z_eave_mid_rear + (z_rr - z_eave_mid_rear) * max(0.0, min(1.0, u_norm))

    def rear_eave_z(s_norm):
        return z_eave_mid_rear + (z_eave_corner_rear - z_eave_mid_rear) * (abs(s_norm) ** 2.5)

    for p_top, p_cor in [
        ((x_rr, -y_rr_half, z_rr), (rear_x_west, rear_y_south, z_eave_corner_rear)),
        ((x_rr, +y_rr_half, z_rr), (rear_x_west, rear_y_north, z_eave_corner_rear)),
        ((x_rr, -y_rr_half, z_rr), (rear_x_east, rear_y_south, z_eave_corner_rear)),
        ((x_rr, +y_rr_half, z_rr), (rear_x_east, rear_y_north, z_eave_corner_rear)),
    ]:
        wireframe_cad.extend(sample_polyline_3d(
            [(p_top[0]+(p_cor[0]-p_top[0])*(k/44.0), p_top[1]+(p_cor[1]-p_top[1])*(k/44.0), rear_hip_z(k/44.0)) for k in range(45)],
            0.04, COL_RIDGE))

    for x_end in [-2.45, 19.00]:
        wireframe_cad.extend(sample_polyline_3d([(x_rr+(x_end-x_rr)*(k/30.0), 0.0, rear_mid_z(k/30.0)) for k in range(31)], 0.05, COL_RIB))
    for y_end, y_start in [(-11.50, -y_rr_half), (+11.50, +y_rr_half)]:
        wireframe_cad.extend(sample_polyline_3d([(x_rr, y_start+(y_end-y_start)*(k/30.0), rear_mid_z(k/30.0)) for k in range(31)], 0.05, COL_RIB))
    for sign_y in [-1.0, +1.0]:
        wireframe_cad.extend(sample_polyline_3d([
            (0.5*(rear_x_west+rear_x_east)+0.5*(rear_x_east-rear_x_west)*(-1+2*k/50.0),
             sign_y*(11.50+0.72*(abs(-1+2*k/50.0)**2.6)), rear_eave_z(-1+2*k/50.0)) for k in range(51)], 0.04, COL_EAVE))
    for x_mid, x_cor in [(-2.45, rear_x_west), (19.00, rear_x_east)]:
        wireframe_cad.extend(sample_polyline_3d([
            (x_mid+(x_cor-x_mid)*(abs(-1+2*k/50.0)**2.6),
             rear_y_north*(-1+2*k/50.0), rear_eave_z(-1+2*k/50.0)) for k in range(51)], 0.04, COL_EAVE))

    # Front Hall Xieshan Wireframe
    x_fr, z_fr, y_fr_gable = 26.85, 11.59, 9.75
    x_boji_w, x_boji_e, z_boji = 22.85, 30.85, 8.20
    front_x_w, front_x_e = 18.60, 35.10
    front_y_eave_mid, front_y_eave_cor = 11.75, 12.25
    z_fr_eave_mid, z_fr_eave_cor = 5.65, 6.85

    wireframe_cad.extend(sample_segment_3d((x_fr, -y_fr_gable, z_fr), (x_fr, +y_fr_gable, z_fr), 0.04, COL_RIDGE))
    for y_side in [-y_fr_gable, +y_fr_gable]:
        wireframe_cad.extend(sample_polyline_3d([(x_boji_w+(x_fr-x_boji_w)*(k/20.0), y_side, z_boji+(z_fr-z_boji)*((k/20.0)**1.15)) for k in range(21)], 0.04, COL_RIDGE))
        wireframe_cad.extend(sample_polyline_3d([(x_fr+(x_boji_e-x_fr)*(k/20.0), y_side, z_boji+(z_fr-z_boji)*(((20-k)/20.0)**1.15)) for k in range(21)], 0.04, COL_RIDGE))
        wireframe_cad.extend(sample_segment_3d((x_boji_w, y_side, z_boji), (x_boji_e, y_side, z_boji), 0.04, COL_EAVE))

    def front_qiang_z(t):
        return z_boji*(1-t) + z_fr_eave_cor*t - 0.30*t*(1-t)

    for p0, p1 in [
        ((x_boji_w, -y_fr_gable, z_boji), (front_x_w, -front_y_eave_cor, z_fr_eave_cor)),
        ((x_boji_w, +y_fr_gable, z_boji), (front_x_w, +front_y_eave_cor, z_fr_eave_cor)),
        ((x_boji_e, -y_fr_gable, z_boji), (front_x_e, -front_y_eave_cor, z_fr_eave_cor)),
        ((x_boji_e, +y_fr_gable, z_boji), (front_x_e, +front_y_eave_cor, z_fr_eave_cor)),
    ]:
        wireframe_cad.extend(sample_polyline_3d([(p0[0]+(p1[0]-p0[0])*(k/28.0), p0[1]+(p1[1]-p0[1])*(k/28.0), front_qiang_z(k/28.0)) for k in range(29)], 0.04, COL_RIDGE))

    for sign_y in [-1.0, +1.0]:
        wireframe_cad.extend(sample_polyline_3d([
            (0.5*(front_x_w+front_x_e)+0.5*(front_x_e-front_x_w)*(-1+2*k/44.0),
             sign_y*(front_y_eave_mid+(front_y_eave_cor-front_y_eave_mid)*(abs(-1+2*k/44.0)**2.4)),
             z_fr_eave_mid+(z_fr_eave_cor-z_fr_eave_mid)*(abs(-1+2*k/44.0)**2.4)) for k in range(45)], 0.04, COL_EAVE))

    # Baoxia Wireframe
    bx_w, bx_e, by_ridge, by_eave = 34.70, 42.55, 7.25, 11.20
    wireframe_cad.extend(sample_segment_3d((37.45, -by_ridge, 6.93), (37.45, +by_ridge, 6.93), 0.04, COL_RIDGE))
    def baoxia_diag_z(t):
        return max(4.95, min(7.10, fit_baoxia(37.45 + (bx_e - 37.45)*t) + 0.45*(t**2.0)))
    for sign_y in [-1.0, +1.0]:
        wireframe_cad.extend(sample_polyline_3d([(37.45+(bx_e-37.45)*(k/28.0), sign_y*(by_ridge+(by_eave-by_ridge)*(k/28.0)), baoxia_diag_z(k/28.0)) for k in range(29)], 0.04, COL_RIDGE))
    wireframe_cad.extend(sample_polyline_3d([(bx_e, by_eave*(-1+2*k/40.0), 4.65+0.90*(abs(-1+2*k/40.0)**2.4)) for k in range(41)], 0.04, COL_EAVE))

    # -----------------------------------------------------------------------
    # PART B: TRUE 3D VOLUMETRIC COMPLEX COMPONENTS!
    # -----------------------------------------------------------------------
    print("=== Operator 1: 3D Surface of Revolution -> 宝顶 (Central Spherical/Urn Finial) ===")
    # West elevation central finial Y in [-0.75, +0.75], Z in [15.32, 17.20] -> 360° solid of revolution!
    baoding_3d = reconstruct_surface_of_revolution(
        ink_w, Ww, Hw, cfg_w, (-0.75, +0.75), (15.32, 17.20),
        center_x=x_rr, center_y=0.0, n_theta=48, color=(255, 115, 220))
    print(f"  Baoding 3D solid of revolution: {len(baoding_3d)} surface pts")
    components_cad.extend(baoding_3d)
    volumetric_showcase.extend(baoding_3d)

    print("=== Operator 2: 2-View Visual Hull Carving -> 正吻 (Chiwen) & 抱厦 3D 斗拱 (Stepped Dougong) ===")
    # 2A. Rear Hall Twin Chiwen (正吻) — carved from West(Y,Z) AND Sec22_hou(X,Z) (or inflated smooth 3D body!)
    #     Look at Sec22_hou(X,Z): Rear ridge crest & chiwen X-thickness spans X in [7.72, 8.59] (~0.87m thick at base, 0.36m at top)!
    chiwen_l = reconstruct_2view_visual_hull(
        ink_w, cfg_w, ink_22, cfg_22,
        x_range=(7.60, 8.70), y_range=(-4.15, -1.75), z_range=(14.40, 17.15),
        voxel_size=0.04, color=(245, 85, 185), fill_yz=True, fill_xz=True)
    chiwen_r = reconstruct_2view_visual_hull(
        ink_w, cfg_w, ink_22, cfg_22,
        x_range=(7.60, 8.70), y_range=(+1.75, +4.15), z_range=(14.40, 17.15),
        voxel_size=0.04, color=(245, 85, 185), fill_yz=True, fill_xz=True)
    # Rear ridge carved central decorative beam (Y in [-1.85, +1.85], Z in [14.55, 15.40])
    rear_ridge_beam = reconstruct_2view_visual_hull(
        ink_w, cfg_w, ink_22, cfg_22,
        x_range=(7.70, 8.60), y_range=(-1.85, +1.85), z_range=(14.55, 15.38),
        voxel_size=0.045, color=(220, 75, 165), fill_yz=True, fill_xz=True)
    print(f"  Rear Chiwen + Ridge 2-View Visual Hull: {len(chiwen_l)+len(chiwen_r)+len(rear_ridge_beam)} surface pts")
    components_cad.extend(chiwen_l); components_cad.extend(chiwen_r); components_cad.extend(rear_ridge_beam)
    volumetric_showcase.extend(chiwen_l); volumetric_showcase.extend(chiwen_r); volumetric_showcase.extend(rear_ridge_beam)

    # 2B. Baoxia East Porch 3D Stepped Dougong Cluster (抱厦东立面真三维斗拱!):
    #     Flood-fill from BOTH top & bottom borders so air gaps between adjacent dougong clusters stay open!
    baoxia_dougong_3d = reconstruct_2view_visual_hull(
        ink_e, cfg_e, ink_bx, cfg_bx,
        x_range=(40.30, 41.55), y_range=(-10.80, +10.80), z_range=(3.95, 4.68),
        voxel_size=0.032, color=(250, 185, 45),
        fill_yz=True, fill_xz=True, flood_bottom_yz=True, flood_bottom_xz=True, close_radius=0)
    print(f"  Baoxia 3D Stepped Dougong (East ∩ Sec22 1:50): {len(baoxia_dougong_3d)} surface pts")
    components_cad.extend(baoxia_dougong_3d)
    volumetric_showcase.extend(baoxia_dougong_3d)
    # Keep Baoxia lower lintel & quebti (Z in [3.10, 3.95]) cleanly at X=40.725
    components_cad.extend(backproject_elevation_band(
        ink_e, We, He, cfg_e, (-10.8, 10.8), (3.10, 3.95), "X", 40.725, 0.20, 3, (230, 160, 45)))

    print("=== Operator 3: Closed-Silhouette Medial-Axis 3D Volumetric Inflation -> 垂兽, 仙人走兽, 前殿正吻 ===")
    # 3A. Front Hall Ridge Twin Chiwen & Central Ridge (inflated smooth 3D volume on X=x_fr)
    def map_front_ridge(ym, zm):
        return (x_fr, ym, zm, 1.0, 0.0)
    front_ridge_3d = inflate_closed_silhouette_3d(
        ink_e, We, He, cfg_e, (-10.05, +10.05), (10.85, 12.60),
        map_front_ridge, max_half_thick=0.28, color=(240, 85, 185), close_radius=1)
    components_cad.extend(front_ridge_3d)

    # 3B. Diagonal Ridge 垂兽 (Chuishou) + 仙人走兽 (Zoushou) as CLOSED ROUNDED 3D VOLUMETRIC BODIES!
    def make_diag_mapper(p0, p1, axis_name, mirror_x=None):
        x0, y0 = p0[0], p0[1]; x1, y1 = p1[0], p1[1]
        dx, dy = x1 - x0, y1 - y0
        rlen = math.sqrt(dx*dx + dy*dy) + 1e-9
        nx, ny = -dy/rlen, dx/rlen
        h0 = x0 if axis_name == "X" else y0
        dh = (x1 - x0) if axis_name == "X" else (y1 - y0)
        def mapper(hm, zm):
            t = (hm - h0) / dh
            if not (0.04 <= t <= 1.02):
                return None
            px = x0 + dx * t
            py = y0 + dy * t
            if mirror_x is not None:
                px = 2.0 * mirror_x - px
                return (px, py, zm, -nx, ny)
            return (px, py, zm, nx, ny)
        return mapper

    def make_ridge_band_fn(p0, p1, z_fn, axis_name, band_below, band_above):
        h0 = p0[0] if axis_name == "X" else p0[1]
        dh = (p1[0] - p0[0]) if axis_name == "X" else (p1[1] - p0[1])
        def fn(hm):
            t = max(0.0, min(1.0, (hm - h0) / dh))
            zb = z_fn(t)
            return (zb - band_below, zb + band_above)
        return fn

    n_beast_start = len(components_cad)
    # Rear Hall 4 diagonal ridges (垂兽 + 10 仙人走兽 — closed rounded 3D sculptures!)
    for (p0, p1, ink_v, Wv, Hv, cfg_v, h_rng, b_lo, b_hi) in [
        ((x_rr, -y_rr_half), (rear_x_west, rear_y_south), ink_w, Ww, Hw, cfg_w, (rear_y_south, -y_rr_half-0.4), 0.14, 1.45),
        ((x_rr, +y_rr_half), (rear_x_west, rear_y_north), ink_w, Ww, Hw, cfg_w, (+y_rr_half+0.4, rear_y_north), 0.14, 1.45),
        ((x_rr, -y_rr_half), (rear_x_east, rear_y_south), ink_s, Ws, Hs, cfg_s, (x_rr+1.0, rear_x_east), 0.12, 1.40),
        ((x_rr, +y_rr_half), (rear_x_east, rear_y_north), ink_n, Wn, Hn, cfg_n, (x_rr+1.0, rear_x_east), 0.12, 1.40),
    ]:
        pts_b = inflate_closed_silhouette_3d(
            ink_v, Wv, Hv, cfg_v, h_rng, (6.5, 16.0),
            make_diag_mapper(p0, p1, cfg_v["axis"]),
            max_half_thick=0.22, color=(255, 105, 220),
            exclude_below_fn=make_ridge_band_fn(p0, p1, rear_hip_z, cfg_v["axis"], b_lo, b_hi),
            close_radius=1)
        components_cad.extend(pts_b)
        volumetric_showcase.extend(pts_b)

    # Front Hall 4 Xieshan diagonal ridges (垂兽 + 走兽 — closed rounded 3D sculptures!)
    for sign_y in [-1.0, +1.0]:
        p0, p1 = (x_boji_e, sign_y*y_fr_gable), (front_x_e, sign_y*front_y_eave_cor)
        h_rng = (min(p0[1], p1[1]), max(p0[1], p1[1]))
        # Shift slightly inward away from vertical gable edge
        h_rng = (h_rng[0]+0.25, h_rng[1]) if sign_y > 0 else (h_rng[0], h_rng[1]-0.25)
        for mx in [None, x_fr]:
            pts_f = inflate_closed_silhouette_3d(
                ink_e, We, He, cfg_e, h_rng, (6.2, 9.6),
                make_diag_mapper(p0, p1, "Y", mirror_x=mx),
                max_half_thick=0.18, color=(255, 105, 220),
                exclude_below_fn=make_ridge_band_fn(p0, p1, front_qiang_z, "Y", 0.12, 0.95),
                close_radius=1)
            components_cad.extend(pts_f)
            volumetric_showcase.extend(pts_f)

    # Baoxia 2 East diagonal ridges (垂兽 + 5 走兽 from 1:50 Baoxia 2-2 — closed rounded 3D sculptures!)
    for sign_y in [-1.0, +1.0]:
        p0, p1 = (37.45, sign_y*by_ridge), (bx_e, sign_y*by_eave)
        pts_bx = inflate_closed_silhouette_3d(
            ink_bx, Wbx, Hbx, cfg_bx, (39.3, bx_e+0.1), (5.0, 7.3),
            make_diag_mapper(p0, p1, "X"),
            max_half_thick=0.16, color=(255, 105, 220),
            exclude_below_fn=make_ridge_band_fn(p0, p1, baoxia_diag_z, "X", 0.08, 1.05),
            close_radius=1)
        components_cad.extend(pts_bx)
        volumetric_showcase.extend(pts_bx)
    print(f"  3D Inflated Ridge Beasts & Figurines (all 10 diagonal ridges): {len(components_cad) - n_beast_start} surface pts")

    # -----------------------------------------------------------------------
    # PART C: Structural Columns, Under-Eave Brackets, Recessed Walls & Soffits
    # -----------------------------------------------------------------------
    COL_COLUMN, COL_BASE = (195, 65, 50), (215, 210, 200)
    col_specs = []
    rear_col_xs = [0.00, 1.80, 3.55, 5.26, 7.18, 9.12, 11.05, 12.80, 14.54, 16.28]
    for cx in rear_col_xs:
        col_specs.append((cx, -10.75, 0.0, 5.46, 0.19))
        col_specs.append((cx, +10.75, 0.0, 5.46, 0.19))
    west_col_ys = [-10.75, -9.29, -6.09, -2.90, +2.82, +6.09, +9.29, +10.75]
    for cy in west_col_ys:
        col_specs.append((-1.42, cy, 0.0, 5.46, 0.21))
    for ax in ["5", "6", "7", "8", "9"]:
        col_specs.append((AXIS_X[ax], -10.65, 0.0, 5.10, 0.20))
        col_specs.append((AXIS_X[ax], +10.65, 0.0, 5.10, 0.20))
    for ay in ["A", "B", "D", "E", "G", "H"]:
        col_specs.append((AXIS_X["12"], AXIS_Y[ay], 0.0, 3.99, 0.185))
        col_specs.append((AXIS_X["11"], AXIS_Y[ay], 0.0, 4.30, 0.185))
    for cx, cy, z0, z1, rad in col_specs:
        components_cad.extend(build_cylinder(cx, cy, z0 + 0.20, z1, rad, 0.07, 18, COL_COLUMN))
        components_cad.extend(build_cylinder(cx, cy, z0, z0 + 0.22, rad * 1.35, 0.07, 16, COL_BASE))
        wireframe_cad.extend(sample_segment_3d((cx, cy, z0), (cx, cy, z1), 0.06, COL_COLAX))

    # Other under-eave brackets (South, North, West) & recessed walls/fenestration
    COL_BRACKET, COL_FENEST = (245, 180, 40), (70, 175, 245)
    components_cad.extend(backproject_elevation_band(ink_s, Ws, Hs, cfg_s, (-1.8, 18.0), (3.15, 6.15), "Y", -10.75, 0.18, 3, COL_BRACKET))
    components_cad.extend(backproject_elevation_band(ink_n, Wn, Hn, cfg_n, (-1.8, 18.0), (3.15, 6.15), "Y", +10.75, 0.18, 3, COL_BRACKET))
    components_cad.extend(backproject_elevation_band(ink_s, Ws, Hs, cfg_s, (18.5, 34.5), (3.95, 5.55), "Y", -10.65, 0.18, 3, COL_BRACKET))
    components_cad.extend(backproject_elevation_band(ink_n, Wn, Hn, cfg_n, (18.5, 34.5), (3.95, 5.55), "Y", +10.65, 0.18, 3, COL_BRACKET))
    components_cad.extend(backproject_elevation_band(ink_s, Ws, Hs, cfg_s, (34.5, 42.0), (3.10, 4.95), "Y", -9.29, 0.18, 3, COL_BRACKET))
    components_cad.extend(backproject_elevation_band(ink_n, Wn, Hn, cfg_n, (34.5, 42.0), (3.10, 4.95), "Y", +9.29, 0.18, 3, COL_BRACKET))
    components_cad.extend(backproject_elevation_band(ink_w, Ww, Hw, cfg_w, (-11.4, 11.4), (3.40, 6.20), "X", -1.42, 0.22, 3, COL_BRACKET))
    components_cad.extend(backproject_elevation_band(ink_e, We, He, cfg_e, (-10.8, 10.8), (0.0, 3.45), "X", 40.725, 0.16, 3, (215, 130, 70)))

    sn_outer_cols = rear_col_xs + [AXIS_X[ax] for ax in ["5", "6", "7", "8", "9"]]
    components_cad.extend(backproject_elevation_band(ink_s, Ws, Hs, cfg_s, (0.0, 40.7), (0.0, 4.40), "Y", -9.29, 0.22, 3, COL_FENEST, sn_outer_cols, 0.26))
    components_cad.extend(backproject_elevation_band(ink_n, Wn, Hn, cfg_n, (0.0, 40.7), (0.0, 4.40), "Y", +9.29, 0.22, 3, COL_FENEST, sn_outer_cols, 0.26))
    components_cad.extend(backproject_elevation_band(ink_w, Ww, Hw, cfg_w, (-9.5, 9.5), (0.0, 4.60), "X", 0.00, 0.28, 3, COL_FENEST, west_col_ys, 0.28))

    # Swept Under-Eave Soffits & East Stairs
    COL_SOFFIT = (180, 145, 95)
    for sign_y in [-1.0, +1.0]:
        for ix in range(95):
            xk = -2.5 + 21.5*ix/94.0
            s_n = max(-1.0, min(1.0, (xk - 8.2)/10.8))
            y_tip = 11.50 + 0.72*(abs(s_n)**2.6)
            z_tip = rear_eave_z(s_n) - 0.42
            for iy in range(12):
                t = iy/11.0
                components_cad.append((xk, sign_y*(9.29+(y_tip-9.29)*t), (5.46+0.25*(abs(s_n)**2.0))*(1-t)+z_tip*t, *COL_SOFFIT))
    for iy in range(95):
        yk = -12.1 + 24.2*iy/94.0
        s_n = max(-1.0, min(1.0, yk/12.22))
        x_tip = -2.45 + (rear_x_west - (-2.45))*(abs(s_n)**2.6)
        z_tip = rear_eave_z(s_n) - 0.42
        for ix in range(12):
            t = ix/11.0
            components_cad.append((x_tip*t, yk, 5.46*(1-t)+z_tip*t, *COL_SOFFIT))
    for sign_y in [-1.0, +1.0]:
        for ix in range(70):
            xk = 18.8 + 16.2*ix/69.0
            s_n = max(-1.0, min(1.0, (xk - 26.85)/8.25))
            y_tip = front_y_eave_mid + (front_y_eave_cor-front_y_eave_mid)*(abs(s_n)**2.4)
            z_tip = z_fr_eave_mid + (z_fr_eave_cor-z_fr_eave_mid)*(abs(s_n)**2.4) - 0.38
            for iy in range(10):
                t = iy/9.0
                components_cad.append((xk, sign_y*(9.29+(y_tip-9.29)*t), 5.10*(1-t)+z_tip*t, *COL_SOFFIT))
    for iy in range(85):
        yk = -11.1 + 22.2*iy/84.0
        s_n = max(-1.0, min(1.0, yk/by_eave))
        z_tip = 4.30 + 0.85*(abs(s_n)**2.4)
        for ix in range(12):
            t = ix/11.0
            components_cad.append((39.36+(bx_e-39.36)*t, yk, 4.20*(1-t)+z_tip*t, *COL_SOFFIT))

    for st in range(11):
        sx0 = 40.9 + st * 0.37
        components_cad.extend(build_box_surface(sx0, sx0 + 0.37, -6.5, 6.5, -(st+1)*0.16, -st*0.16, 0.18, (175, 175, 180)))

    # Transform to ENU & Write PLYs
    wire_enu = [(*cad_to_enu(x, y, z), r, g, b) for x, y, z, r, g, b in wireframe_cad]
    comp_enu = [(*cad_to_enu(x, y, z), r, g, b) for x, y, z, r, g, b in components_cad]
    vol_enu  = [(*cad_to_enu(x, y, z), r, g, b) for x, y, z, r, g, b in volumetric_showcase]

    write_ply(os.path.join(OUT_DIR, "cad_3d_wireframe.ply"), wire_enu)
    write_ply(os.path.join(OUT_DIR, "cad_3d_components.ply"), comp_enu)
    write_ply(os.path.join(OUT_DIR, "cad_3d_volumetric_details.ply"), vol_enu)

    ply_path = os.path.join(UPLOAD_DIR, "media_1796196734422_4e51a91f.ply")
    with open(ply_path, "rb") as f:
        while f.readline().strip() != b"end_header": pass
        raw = f.read()
    sfm_crop = []
    for i in range(752038):
        x, y, z, r, g, b = struct.unpack_from("<fffBBB", raw, i * 15)
        if -48 <= x <= 14 and -22 <= y <= 10 and -3.5 <= z <= 18.5:
            sfm_crop.append((x, y, z, r, g, b))
    write_ply(os.path.join(OUT_DIR, "merged_sfm_plus_cad.ply"), sfm_crop + wire_enu + comp_enu)
    print("DONE v3 (TRUE 3D VOLUMETRIC)!")

if __name__ == "__main__":
    main()
