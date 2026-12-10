#!/usr/bin/env python3
"""
Stage 1 — Unified 3D Component Library Builder (All 17 Exterior CAD Detail Drawings: SJ-21..SJ-39, excl. SJ-22/29/40)
Unified output format per component:
  - <ID>.obj  : Metric (meters) triangle mesh with semantic part groups (`g <part>`)
  - <ID>.ply  : Dense uniformly-sampled point cloud with outward normals (nx,ny,nz) & semantic RGB
  - <ID>.json : Standardized metadata (id, name, family, role, bbox_m, scale_cad, stats)
Plus visual verification sheets:
  - stage1_17_models_3d_gallery.png     : Shaded 3D isometric gallery of all 17 reconstructed models
  - stage1_17_cad_overlay_verify.png    : Orthographic front projection vs original CAD detail check
"""

import json
import math
import os
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# 1. Unified Metric Mesh + Dense Point Cloud Sampler
# ---------------------------------------------------------------------------
class UnifiedMesh:
    """Builds triangle meshes in mm internally, exports in meters (.obj + .ply point cloud + .json)."""
    def __init__(self, cid, name, family, role, scale_cad):
        self.cid = cid
        self.name = name
        self.family = family
        self.role = role
        self.scale_cad = scale_cad
        self.verts = []   # (x, y, z) in mm
        self.faces = []   # (i0, i1, i2, (r,g,b), part)
        self.cut_planes_mm = []
        self.extra_meta = {}

    def add_cut_plane(self, axis, value_mm, normal, groups, note="cad_break_line"):
        """Register an artificial CAD drawing break-line (—/\\—) cut plane to ignore during photo edge matching."""
        self.cut_planes_mm.append({
            "axis": str(axis),
            "value_mm": float(value_mm),
            "normal": [float(normal[0]), float(normal[1]), float(normal[2])],
            "groups": list(groups),
            "note": str(note),
        })

    def mirror_parts_diag_xy(self, part_map):
        """Mirror all faces in `part_map` keys across the (-1,+1)/sqrt(2) diagonal: (x,y,z) -> (-y,-x,z).
        Flips triangle winding to preserve outward normals and guarantees 0.000 mm symmetry."""
        v_map = {}
        new_faces = []
        for i0, i1, i2, col, part in list(self.faces):
            if part not in part_map:
                continue
            dst_part = part_map[part]
            mi = []
            for idx in (i0, i1, i2):
                if idx not in v_map:
                    x, y, z = self.verts[idx]
                    v_map[idx] = self.add_vert(-y, -x, z)
                mi.append(v_map[idx])
            # det([[0,-1,0],[-1,0,0],[0,0,1]]) == -1 -> swap (mi[1], mi[2]) to keep outward normal
            new_faces.append((mi[0], mi[2], mi[1], col, dst_part))
        self.faces.extend(new_faces)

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
        if x1 <= x0 or y1 <= y0 or z1 <= z0:
            return
        v = [
            (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
            (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
        ]
        self.add_quad(v[0], v[3], v[2], v[1], color, part)
        self.add_quad(v[4], v[5], v[6], v[7], color, part)
        self.add_quad(v[0], v[1], v[5], v[4], color, part)
        self.add_quad(v[1], v[2], v[6], v[5], color, part)
        self.add_quad(v[2], v[3], v[7], v[6], color, part)
        self.add_quad(v[3], v[0], v[4], v[7], color, part)

    def add_frustum(self, cx, cy, z0, z1, wx0, wy0, wx1, wy1, color, part):
        b = [(cx-wx0/2, cy-wy0/2, z0), (cx+wx0/2, cy-wy0/2, z0),
             (cx+wx0/2, cy+wy0/2, z0), (cx-wx0/2, cy+wy0/2, z0)]
        t = [(cx-wx1/2, cy-wy1/2, z1), (cx+wx1/2, cy-wy1/2, z1),
             (cx+wx1/2, cy+wy1/2, z1), (cx-wx1/2, cy+wy1/2, z1)]
        self.add_quad(b[0], b[3], b[2], b[1], color, part)
        self.add_quad(t[0], t[1], t[2], t[3], color, part)
        for k in range(4):
            nk = (k + 1) % 4
            self.add_quad(b[k], b[nk], t[nk], t[k], color, part)

    def add_cylinder_x(self, x0, x1, cy, cz, r, segs, color, part):
        r0 = [(x0, cy + r*math.cos(2*math.pi*i/segs), cz + r*math.sin(2*math.pi*i/segs)) for i in range(segs)]
        r1 = [(x1, cy + r*math.cos(2*math.pi*i/segs), cz + r*math.sin(2*math.pi*i/segs)) for i in range(segs)]
        c0, c1 = self.add_vert(x0, cy, cz), self.add_vert(x1, cy, cz)
        for i in range(segs):
            ni = (i + 1) % segs
            self.add_quad(r0[i], r1[i], r1[ni], r0[ni], color, part)
            a0, b0 = self.add_vert(*r0[i]), self.add_vert(*r0[ni])
            self.faces.append((c0, b0, a0, color, part))
            a1, b1 = self.add_vert(*r1[i]), self.add_vert(*r1[ni])
            self.faces.append((c1, a1, b1, color, part))

    def add_cylinder_z(self, cx, cy, z0, z1, r, segs, color, part):
        """Vertical circular cylinder (use segs divisible by 8, e.g. 24, for exact 45-deg mirror symmetry)."""
        r0 = [(cx + r*math.cos(2*math.pi*i/segs), cy + r*math.sin(2*math.pi*i/segs), z0) for i in range(segs)]
        r1 = [(cx + r*math.cos(2*math.pi*i/segs), cy + r*math.sin(2*math.pi*i/segs), z1) for i in range(segs)]
        c0, c1 = self.add_vert(cx, cy, z0), self.add_vert(cx, cy, z1)
        for i in range(segs):
            ni = (i + 1) % segs
            self.add_quad(r0[i], r0[ni], r1[ni], r1[i], color, part)
            a0, b0 = self.add_vert(*r0[i]), self.add_vert(*r0[ni])
            self.faces.append((c0, b0, a0, color, part))
            a1, b1 = self.add_vert(*r1[i]), self.add_vert(*r1[ni])
            self.faces.append((c1, a1, b1, color, part))

    def add_ring_y(self, cx, cz, y0, y1, r_in, r_out, segs, color, part, ang0=0.0, ang1=2*math.pi):
        """Extruded circular ring/arch in XZ plane along Y (for circular windows & brick arches)."""
        for i in range(segs):
            a0 = ang0 + (ang1 - ang0) * i / segs
            a1 = ang0 + (ang1 - ang0) * (i + 1) / segs
            ci0, si0 = math.cos(a0), math.sin(a0)
            ci1, si1 = math.cos(a1), math.sin(a1)
            pi0 = (cx + r_in*ci0,  y0, cz + r_in*si0)
            po0 = (cx + r_out*ci0, y0, cz + r_out*si0)
            po1 = (cx + r_out*ci1, y0, cz + r_out*si1)
            pi1 = (cx + r_in*ci1,  y0, cz + r_in*si1)
            qi0 = (cx + r_in*ci0,  y1, cz + r_in*si0)
            qo0 = (cx + r_out*ci0, y1, cz + r_out*si0)
            qo1 = (cx + r_out*ci1, y1, cz + r_out*si1)
            qi1 = (cx + r_in*ci1,  y1, cz + r_in*si1)
            self.add_quad(pi0, po0, po1, pi1, color, part)  # front
            self.add_quad(qi0, qi1, qo1, qo0, color, part)  # back
            self.add_quad(po0, qo0, qo1, po1, color, part)  # outer
            self.add_quad(pi0, pi1, qi1, qi0, color, part)  # inner
        if abs((ang1 - ang0) - 2*math.pi) > 1e-3:
            # Cap ends of open arch
            for ang, flip in ((ang0, False), (ang1, True)):
                c, s = math.cos(ang), math.sin(ang)
                p0 = (cx + r_in*c, y0, cz + r_in*s)
                p1 = (cx + r_out*c, y0, cz + r_out*s)
                p2 = (cx + r_out*c, y1, cz + r_out*s)
                p3 = (cx + r_in*c, y1, cz + r_in*s)
                if flip:
                    self.add_quad(p0, p1, p2, p3, color, part)
                else:
                    self.add_quad(p0, p3, p2, p1, color, part)

    def add_revolve_z(self, cx, cy, rz_profile, segs, color, part):
        """360-degree surface of revolution around Z axis (for Baoding finial, vase, lotus pendant)."""
        n = len(rz_profile)
        rings = []
        for r, z in rz_profile:
            ring = [(cx + r*math.cos(2*math.pi*i/segs), cy + r*math.sin(2*math.pi*i/segs), z) for i in range(segs)]
            rings.append(ring)
        for k in range(n - 1):
            for i in range(segs):
                ni = (i + 1) % segs
                self.add_quad(rings[k][i], rings[k][ni], rings[k+1][ni], rings[k+1][i], color, part)

    def add_extrude_poly(self, poly_2d, axis, d0, d1, color, part, rot_z_deg=0.0, offset=(0.0, 0.0, 0.0)):
        """Extrude 2D polygon along 'x' (poly in YZ), 'y' (poly in XZ), or 'z' (poly in XY), with optional Z rotation."""
        pts = list(poly_2d)
        area = sum(pts[i][0]*pts[(i+1)%len(pts)][1] - pts[(i+1)%len(pts)][0]*pts[i][1] for i in range(len(pts)))
        if area < 0:
            pts = list(reversed(pts))
        ang = math.radians(rot_z_deg)
        ca, sa = math.cos(ang), math.sin(ang)
        ox, oy, oz = offset

        def to3d(a, b, d):
            if axis == 'x':
                x, y, z = d, a, b
            elif axis == 'y':
                x, y, z = a, d, b
            else:
                x, y, z = a, b, d
            if rot_z_deg != 0.0:
                xr = x * ca - y * sa
                yr = x * sa + y * ca
                return (xr + ox, yr + oy, z + oz)
            return (x + ox, y + oy, z + oz)

        n = len(pts)
        for i in range(n):
            pA, pB = pts[i], pts[(i + 1) % n]
            self.add_quad(to3d(pA[0], pA[1], d0), to3d(pB[0], pB[1], d0),
                          to3d(pB[0], pB[1], d1), to3d(pA[0], pA[1], d1), color, part)
        tris = triangulate_2d(pts)
        for a, b, c in tris:
            i0 = self.add_vert(*to3d(pts[a][0], pts[a][1], d1))
            i1 = self.add_vert(*to3d(pts[b][0], pts[b][1], d1))
            i2 = self.add_vert(*to3d(pts[c][0], pts[c][1], d1))
            self.faces.append((i0, i1, i2, color, part))
            j0 = self.add_vert(*to3d(pts[a][0], pts[a][1], d0))
            j1 = self.add_vert(*to3d(pts[c][0], pts[c][1], d0))
            j2 = self.add_vert(*to3d(pts[b][0], pts[b][1], d0))
            self.faces.append((j0, j1, j2, color, part))

    def add_silhouette_sculpture_xz(self, mask_im, x_min, x_max, z_min, z_max, thickness_mm, color, part,
                                    y_center=0.0, grid_res=72):
        """
        Smooth multi-layer beveled contour sculpture from 2D CAD silhouette (NO blocky voxel stairs, NO floating specks!).
        Extracts the largest connected component, smooths its contour, and builds 3 stepped beveled contour layers.
        """
        mh, mw = mask_im.shape
        m_bin = (mask_im > 127).astype(np.uint8)
        # Keep ONLY the largest connected component(s) >= 8% of largest area (eliminates all floating specks!)
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(m_bin, connectivity=8)
        if num_l <= 1:
            return
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_a = int(areas.max())
        clean = np.zeros_like(m_bin)
        for lbl in range(1, num_l):
            if stats[lbl, cv2.CC_STAT_AREA] >= max_a * 0.12:
                clean[labels == lbl] = 255
        # Smooth silhouette boundary with gentle Gaussian blur + threshold
        clean = (cv2.GaussianBlur(clean, (7, 7), 1.8) > 127).astype(np.uint8) * 255

        # Build 3 concentric beveled contour layers (outer thin -> mid -> inner thick core) for smooth 3D relief
        layers = [
            (0,  0.38 * thickness_mm),   # outer silhouette edge
            (5,  0.74 * thickness_mm),   # mid bevel
            (11, 1.00 * thickness_mm),   # inner core ridge
        ]
        for erode_r, thick in layers:
            if erode_r > 0:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*erode_r+1, 2*erode_r+1))
                layer_m = cv2.erode(clean, k, iterations=1)
            else:
                layer_m = clean
            cnts, _ = cv2.findContours(layer_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for cnt in cnts:
                if cv2.contourArea(cnt) < max_a * 0.05:
                    continue
                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, max(1.5, 0.0035 * peri), True)
                if len(approx) < 4:
                    continue
                poly_xz = []
                for pt in approx[:, 0, :]:
                    px, py = float(pt[0]), float(pt[1])
                    x = x_min + (px / max(1.0, mw - 1.0)) * (x_max - x_min)
                    z = z_max - (py / max(1.0, mh - 1.0)) * (z_max - z_min)
                    poly_xz.append((x, z))
                self.add_extrude_poly(poly_xz, 'y', y_center - thick*0.5, y_center + thick*0.5, color, part)

    def add_cad_relief_layer_xz(self, tmpl_path, crop_norm, x_min, x_max, z_min, z_max,
                                y0, y1, color, part, grid_res=155, circle_clip_r=None, circle_cz=None,
                                thicken=False, ink_thresh=218):
        """
        Extrudes crisp, genuinely pierced/openwork decorative lattice linework directly from the CAD detail drawing.
        Avoids blurring/plugging fine openwork by keeping high resolution and sharp thresholding.
        """
        g = cv2.imread(tmpl_path, cv2.IMREAD_GRAYSCALE)
        if g is None:
            return
        H, W = g.shape
        cx0, cy0, cx1, cy1 = crop_norm
        sub = g[int(H*cy0):int(H*cy1), int(W*cx0):int(W*cx1)]
        if sub.size == 0:
            return
        sh, sw = sub.shape
        scale = grid_res / max(sh, sw)
        gw = max(16, int(round(sw * scale)))
        gh = max(16, int(round(sh * scale)))
        src = cv2.erode(sub, np.ones((2, 2), np.uint8), iterations=1) if thicken else sub
        rs = cv2.resize(src, (gw, gh), interpolation=cv2.INTER_AREA)
        # Adaptive crisp threshold so fine openwork stays genuinely pierced (target ~25-40% ink occupancy)
        m_bin = (rs < ink_thresh).astype(np.uint8)
        if m_bin.mean() > 0.55:
            # Too dense -> tighten threshold automatically to preserve openwork holes!
            t_auto = int(np.percentile(rs, 32))
            m_bin = (rs < min(ink_thresh, max(60, t_auto))).astype(np.uint8)

        dx = (x_max - x_min) / gw
        dz = (z_max - z_min) / gh
        for r in range(gh):
            z1 = z_max - r * dz
            z0 = z1 - dz
            zc = 0.5 * (z0 + z1)
            for c in range(gw):
                if m_bin[r, c] == 0:
                    continue
                x0 = x_min + c * dx
                x1 = x0 + dx
                xc = 0.5 * (x0 + x1)
                if circle_clip_r is not None and circle_cz is not None:
                    if (xc*xc + (zc - circle_cz)**2) > circle_clip_r**2:
                        continue
                self.add_quad((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), color, part)
                self.add_quad((x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0), color, part)
                if c == 0 or m_bin[r, c-1] == 0:
                    self.add_quad((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), color, part)
                if c == gw - 1 or m_bin[r, c+1] == 0:
                    self.add_quad((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1), color, part)
                if r == 0 or m_bin[r-1, c] == 0:
                    self.add_quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), color, part)
                if r == gh - 1 or m_bin[r+1, c] == 0:
                    self.add_quad((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0), color, part)

    @staticmethod
    def _write_obj_and_ply(verts_m, faces_list, obj_path, ply_path, header_comment, num_points=12000):
        with open(obj_path, "w", encoding="utf-8") as f:
            f.write(f"# {header_comment}\n")
            for x, y, z in verts_m:
                f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
            cur_p = None
            for i0, i1, i2, _, part in faces_list:
                if part != cur_p:
                    f.write(f"g {part}\n")
                    cur_p = part
                f.write(f"f {i0+1} {i1+1} {i2+1}\n")

        f_idx = np.array([[i0, i1, i2] for i0, i1, i2, _, _ in faces_list], dtype=np.int32)
        f_col = np.array([col for _, _, _, col, _ in faces_list], dtype=np.uint8)
        v0 = verts_m[f_idx[:, 0]]
        v1 = verts_m[f_idx[:, 1]]
        v2 = verts_m[f_idx[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(cross, axis=1)
        normals = cross / (np.linalg.norm(cross, axis=1, keepdims=True) + 1e-12)
        probs = areas / (areas.sum() + 1e-12)
        rng = np.random.default_rng(42)
        chosen = rng.choice(len(faces_list), size=num_points, p=probs)
        r1 = np.sqrt(rng.random(num_points))[:, None]
        r2 = np.sqrt(1.0) * rng.random(num_points)[:, None]
        pts = (1.0 - r1) * v0[chosen] + r1 * (1.0 - r2) * v1[chosen] + r1 * r2 * v2[chosen]
        p_norm = normals[chosen]
        p_col = f_col[chosen]

        with open(ply_path, "w", encoding="utf-8") as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {num_points}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write("property float nx\nproperty float ny\nproperty float nz\n")
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
            for i in range(num_points):
                f.write(f"{pts[i,0]:.5f} {pts[i,1]:.5f} {pts[i,2]:.5f} "
                        f"{p_norm[i,0]:.4f} {p_norm[i,1]:.4f} {p_norm[i,2]:.4f} "
                        f"{p_col[i,0]} {p_col[i,1]} {p_col[i,2]}\n")

    def export_unified(self, out_dir, num_points=12000):
        os.makedirs(out_dir, exist_ok=True)
        verts_m = np.array(self.verts, dtype=np.float64) / 1000.0
        # 1. Export full .obj + .ply (metric, semantic groups; includes ctx_* stubs when present)
        obj_path = os.path.join(out_dir, f"{self.cid}.obj")
        ply_path = os.path.join(out_dir, f"{self.cid}.ply")
        hdr = f"{self.cid} {self.name} (units: meters, family={self.family}, role={self.role})"
        self._write_obj_and_ply(verts_m, self.faces, obj_path, ply_path, hdr, num_points=num_points)

        # 2. Export standardized metadata .json (plus clean body-only OBJ/PLY when ctx_* groups exist)
        bmin = verts_m.min(axis=0).tolist()
        bmax = verts_m.max(axis=0).tolist()
        all_parts = sorted(set(p for _, _, _, _, p in self.faces))
        ctx_parts = [p for p in all_parts if p.startswith("ctx_")]
        body_parts = [p for p in all_parts if not p.startswith("ctx_")]
        files_dict = {"mesh_obj": f"{self.cid}.obj", "pointcloud_ply": f"{self.cid}.ply"}

        meta = {
            "id": self.cid, "name": self.name, "family": self.family, "role": self.role,
            "scale_cad": self.scale_cad, "units": "meters",
            "bbox_min_m": [round(v, 4) for v in bmin],
            "bbox_max_m": [round(v, 4) for v in bmax],
            "size_m": [round(bmax[k] - bmin[k], 4) for k in range(3)],
            "num_verts": len(self.verts), "num_faces": len(self.faces), "num_points": num_points,
            "files": files_dict,
        }
        if ctx_parts and body_parts:
            b_vmap = {}
            b_verts = []
            b_faces = []
            for i0, i1, i2, col, part in self.faces:
                if part.startswith("ctx_"):
                    continue
                ni = []
                for idx in (i0, i1, i2):
                    if idx not in b_vmap:
                        b_vmap[idx] = len(b_verts)
                        b_verts.append(verts_m[idx])
                    ni.append(b_vmap[idx])
                b_faces.append((ni[0], ni[1], ni[2], col, part))
            b_verts_arr = np.array(b_verts, dtype=np.float64)
            b_obj = os.path.join(out_dir, f"{self.cid}_body.obj")
            b_ply = os.path.join(out_dir, f"{self.cid}_body.ply")
            self._write_obj_and_ply(
                b_verts_arr, b_faces, b_obj, b_ply,
                f"{hdr} [body-only, ctx_* excluded]", num_points=num_points,
            )
            bbmin = b_verts_arr.min(axis=0).tolist()
            bbmax = b_verts_arr.max(axis=0).tolist()
            files_dict["body_mesh_obj"] = f"{self.cid}_body.obj"
            files_dict["body_pointcloud_ply"] = f"{self.cid}_body.ply"
            meta.update({
                "has_context_stubs": True,
                "zuodou_pivot_m": [0.0, 0.0, 0.0],
                "body_bbox_min_m": [round(v, 4) for v in bbmin],
                "body_bbox_max_m": [round(v, 4) for v in bbmax],
                "body_size_m": [round(bbmax[k] - bbmin[k], 4) for k in range(3)],
                "body_num_verts": len(b_verts),
                "body_num_faces": len(b_faces),
                "body_groups": body_parts,
                "ctx_groups": ctx_parts,
                "cut_planes_m": [
                    {
                        "axis": cp["axis"],
                        "value_m": round(cp["value_mm"] / 1000.0, 4),
                        "normal": cp["normal"],
                        "groups": cp["groups"],
                        "note": cp["note"],
                    }
                    for cp in self.cut_planes_mm
                ],
            })
        if self.extra_meta:
            meta.update(self.extra_meta)

        json_path = os.path.join(out_dir, f"{self.cid}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return meta


def _cross2d(o, a, b):
    return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])

def triangulate_2d(pts):
    idx = list(range(len(pts)))
    tris, guard = [], 0
    while len(idx) > 3 and guard < 8000:
        guard += 1
        found = False
        m = len(idx)
        for i in range(m):
            ia, ib, ic = idx[(i-1)%m], idx[i], idx[(i+1)%m]
            a, b, c = pts[ia], pts[ib], pts[ic]
            if _cross2d(a, b, c) <= 1e-9:
                continue
            if all(_cross2d(a, b, pts[j]) < -1e-9 or _cross2d(b, c, pts[j]) < -1e-9 or _cross2d(c, a, pts[j]) < -1e-9
                   for j in idx if j not in (ia, ib, ic)):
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
# 2. Shared Architectural Color Palette & Sub-Assembly Helpers
# ---------------------------------------------------------------------------
C_WOOD_RED  = (165, 55, 45)    # 朱红木构 (门窗/拱/栏杆)
C_WOOD_GOLD = (196, 140, 82)   # 斗/柱头
C_WOOD_DARK = (128, 84, 52)    # 枋/檩/门槛
C_CYAN      = (68, 128, 114)   # 昂/耍头/挂落青绿彩画
C_BRICK     = (145, 152, 160)  # 青砖券拱/砖墙
C_TILE      = (95, 102, 110)   # 灰筒瓦/脊饰
C_FINIAL    = (188, 166, 122)  # 宝顶/吻兽琉璃灰陶
C_CTX_PURLIN = (112, 92, 74)   # 上部上下文: 檐檩/垫板/挑檐枋 (ctx_*)
C_CTX_BEAM   = (146, 124, 98)  # 下部上下文: 平板枋/大额枋 (ctx_*)
C_CTX_COL    = (162, 70, 64)   # 下部上下文: 柱头短柱 (ctx_column_stub)


def _curved_gong_2d(half_len, z0, z1, r=24):
    pts = [(-half_len + r, z0), (half_len - r, z0)]
    for k in range(1, 6):
        a = -math.pi/2 + (math.pi/2)*k/5.0
        pts.append((half_len - r + r*math.cos(a), z0 + r + r*math.sin(a)))
    pts += [(half_len, z1), (-half_len, z1)]
    for k in range(1, 6):
        a = math.pi + (math.pi/2)*k/5.0
        pts.append((-half_len + r + r*math.cos(a), z0 + r + r*math.sin(a)))
    return pts


def _scalloped_gong_2d(x_neg, x_pos, z0, z1, r=24, dip=10.0, end_flat=85.0, center_hw=35.0,
                       round_left=True, round_right=True):
    """Curved Dougong gong profile with subtle upper span dip (拱眼) matching official 2018 CAD drawings."""
    pts = []
    xl0 = (x_neg + r) if round_left else x_neg
    xr0 = (x_pos - r) if round_right else x_pos
    pts.append((xl0, z0))
    pts.append((xr0, z0))
    if round_right:
        for k in range(1, 6):
            a = -math.pi/2 + (math.pi/2)*k/5.0
            pts.append((x_pos - r + r*math.cos(a), z0 + r + r*math.sin(a)))
    pts.append((x_pos, z1))
    # Upper scalloped contour (right side -> center -> left side)
    if dip > 0.5 and (x_pos - end_flat) > (center_hw + 22.0):
        pts += [
            (x_pos - end_flat, z1),
            (x_pos - end_flat - 14.0, z1 - dip),
            (center_hw + 14.0, z1 - dip),
            (center_hw, z1),
        ]
    if dip > 0.5 and (-x_neg - end_flat) > (center_hw + 22.0):
        pts += [
            (-center_hw, z1),
            (-center_hw - 14.0, z1 - dip),
            (x_neg + end_flat + 14.0, z1 - dip),
            (x_neg + end_flat, z1),
        ]
    pts.append((x_neg, z1))
    if round_left:
        for k in range(1, 6):
            a = math.pi + (math.pi/2)*k/5.0
            pts.append((x_neg + r + r*math.cos(a), z0 + r + r*math.sin(a)))
    return pts


def _add_dou(m, cx, cy, z0, wx, h_qi, h_body, color, part, wy=None, bot_ratio_x=0.68, bot_ratio_y=0.68):
    if wy is None:
        wy = wx
    m.add_frustum(cx, cy, z0, z0 + h_qi, wx * bot_ratio_x, wy * bot_ratio_y, wx, wy, color, part)
    m.add_box(cx - wx/2, cx + wx/2, cy - wy/2, cy + wy/2, z0 + h_qi, z0 + h_qi + h_body, color, part)


def _add_front_leaf_ear(m, sign_x, y_half, color, part, rot_z_deg=0.0):
    """Carved inner cloud-leaf ear lobe (如意拱眼) inside SJ-33/34/35 zhengxin_gong (per page-13/14/15)."""
    # Right side (x in [+131, +229], z in [161, 214] mm), mirrored when sign_x < 0
    prof_r = [
        (134.0, 174.0), (144.0, 161.0), (218.0, 161.0), (229.0, 174.0),
        (229.0, 206.0), (216.0, 211.0), (186.0, 211.0), (160.0, 215.0),
        (140.0, 210.0), (131.0, 194.0),
    ]
    prof = prof_r if sign_x > 0 else [(-x, z) for x, z in reversed(prof_r)]
    m.add_extrude_poly(prof, 'y', -y_half, y_half, color, part, rot_z_deg=rot_z_deg)


def _traced_baoxia_scroll_yz(y_neg, y_pos=452.5, z_bot=280.0, z_top=500.0, double_sided=False):
    """Pixel-traced Baoxia cloud-scroll Shuatou outer polygon (from page-10/11/12.png, z in [z_bot, z_top])."""
    dz = float(z_top - z_bot)
    # Normalized right scroll from y=185 -> y_pos=452.5 (exact CAD 3-lobe cloud silhouette)
    top_pts = [
        (0.0,   1.000), (218.0, 1.000), (235.0, 0.975), (250.0, 0.910),
        (268.0, 0.960), (295.0, 0.990), (324.0, 1.000), (355.0, 0.958),
        (376.0, 0.910), (392.0, 0.865), (406.0, 0.848), (422.0, 0.808),
        (438.0, 0.742), (452.5, 0.610),
    ]
    bot_pts = [
        (452.5, 0.430), (438.0, 0.295), (421.0, 0.232), (406.0, 0.145),
        (390.0, 0.085), (374.0, 0.048), (352.0, 0.022), (312.0, 0.010),
        (260.0, 0.000), (0.0,   0.000),
    ]
    sy = float(y_pos) / 452.5
    right_top = [(y * sy, z_bot + v * dz) for y, v in top_pts]
    right_bot = [(y * sy, z_bot + v * dz) for y, v in bot_pts]
    if double_sided:
        sl = abs(float(y_neg)) / 452.5
        left_bot = [(-y * sl, z_bot + v * dz) for y, v in reversed(bot_pts[:-1])]
        left_top = [(-y * sl, z_bot + v * dz) for y, v in reversed(top_pts[1:])]
        return right_top + right_bot + left_bot + left_top
    return [(float(y_neg), z_top)] + right_top[1:] + right_bot[:-1] + [(float(y_neg), z_bot)]


def _traced_sj33_scroll_yz(y_neg=-107.5, y_pos=308.0, z_bot=90.0, z_top=365.0):
    """Pixel-traced SJ-33 (page-13.png) outward cloud-scroll beam head; rear cleanly terminated at y_neg."""
    right = [
        (107.5, 365.0), (178.0, 365.0), (192.0, 363.0), (202.0, 357.0),
        (228.0, 359.0), (255.0, 355.0), (278.0, 344.0), (296.0, 330.0),
        (308.0, 305.0), (308.0, 240.0), (298.0, 204.0), (282.0, 182.0),
        (260.0, 162.0), (235.0, 144.0), (222.0, 136.0), (213.0, 116.0),
        (194.0, 110.0), (176.0, 110.0), (168.0,  90.0), (107.5,  90.0),
    ]
    sy = (y_pos - 107.5) / (308.0 - 107.5)
    sz = (z_top - z_bot) / (365.0 - 90.0)
    scaled = [(107.5 + (y - 107.5) * sy, z_bot + (z - 90.0) * sz) for y, z in right]
    return [(float(y_neg), z_top)] + scaled + [(float(y_neg), z_bot)]


def _traced_sj34_scroll_yz(half_d=300.0, z_bot=90.0, z_top=345.0):
    """Pixel-traced SJ-34 (page-14.png) symmetric twin-lobe cloud scroll (z in [90, 345], y in [-300, +300])."""
    top_r = [
        (  0.0, 345.0), (112.0, 336.0), (132.0, 332.0), (154.0, 325.0),
        (174.0, 308.0), (186.0, 290.0), (204.0, 306.0), (228.0, 310.0),
        (254.0, 306.0), (276.0, 295.0), (292.0, 279.0), (300.0, 256.0),
    ]
    bot_r = [
        (300.0, 215.0), (290.0, 190.0), (276.0, 179.0), (266.0, 174.0),
        (258.0, 144.0), (244.0, 125.0), (222.0, 113.0), (210.0,  90.0),
        (  0.0,  90.0),
    ]
    sy = float(half_d) / 300.0
    sz = (z_top - z_bot) / (345.0 - 90.0)
    rt = [(y * sy, z_bot + (z - 90.0) * sz) for y, z in top_r]
    rb = [(y * sy, z_bot + (z - 90.0) * sz) for y, z in bot_r]
    lb = [(-y * sy, z_bot + (z - 90.0) * sz) for y, z in reversed(bot_r[:-1])]
    lt = [(-y * sy, z_bot + (z - 90.0) * sz) for y, z in reversed(top_r[1:])]
    return rt + rb + lb + lt


def _traced_sj35_efang_xz(x_in=435.0):
    """Pixel-traced SJ-35 (page-15.png)大额枋 profile along X with overhanging S-scrolled 霸王拳 end at -X."""
    return [
        (float(x_in), -270.0),
        (-175.0, -270.0), (-171.0, -263.0), (-180.0, -253.0), (-193.0, -243.0),
        (-202.0, -230.0), (-209.0, -212.0), (-214.0, -192.0), (-216.0, -182.0),
        (-237.0, -172.0), (-246.0, -162.0), (-250.0, -150.0), (-250.0,  -90.0),
        (float(x_in),  -90.0),
    ]


def _cloud_shuatou_profile(y_neg, y_pos, z0, z1, double_sided=None):
    """Proportional symmetric or one-sided cloud-scroll Shuatou profile strictly bounded to [y_neg, y_pos] x [z0, z1]."""
    dz = float(z1 - z0)
    norm_scroll = [
        (0.000, 1.000), (0.475, 1.000), (0.535, 0.964), (0.575, 0.867),
        (0.630, 0.969), (0.718, 1.000), (0.807, 0.969), (0.873, 0.867),
        (0.937, 0.805), (0.986, 0.692), (1.000, 0.520),
        (0.986, 0.369), (0.939, 0.215), (0.873, 0.092), (0.785, 0.021),
        (0.541, 0.000), (0.000, 0.026),
    ]
    right = [(u * y_pos, z0 + v * dz) for u, v in norm_scroll]
    is_dbl = (y_neg <= -0.85 * y_pos) if double_sided is None else bool(double_sided)
    if is_dbl:
        scale_l = abs(y_neg) / max(1e-6, float(y_pos))
        poly = list(right)
        for y, z in reversed(right[1:-1]):
            poly.append((-y * scale_l, z))
        return poly
    return [(y_neg, z0 + 0.026 * dz)] + list(reversed(right[1:-1])) + [(y_neg, z1)]


def _add_flat_spring_arch_y(m, z_spr, z_c, y0, y1, r_in, r_out, segs, color, part):
    """Watertight circular segmental brick arch in XZ extruded along Y with horizontal springing cut at z=z_spr."""
    sin_in = max(-0.999, min(0.999, (z_spr - z_c) / r_in))
    sin_out = max(-0.999, min(0.999, (z_spr - z_c) / r_out))
    a_in0, a_in1 = math.asin(sin_in), math.pi - math.asin(sin_in)
    a_out0, a_out1 = math.asin(sin_out), math.pi - math.asin(sin_out)
    for i in range(segs):
        t0, t1 = i / segs, (i + 1) / segs
        ai0, ai1 = a_in0 + (a_in1 - a_in0) * t0, a_in0 + (a_in1 - a_in0) * t1
        ao0, ao1 = a_out0 + (a_out1 - a_out0) * t0, a_out0 + (a_out1 - a_out0) * t1
        pi0 = (r_in * math.cos(ai0), y0, z_c + r_in * math.sin(ai0))
        pi1 = (r_in * math.cos(ai1), y0, z_c + r_in * math.sin(ai1))
        po0 = (r_out * math.cos(ao0), y0, z_c + r_out * math.sin(ao0))
        po1 = (r_out * math.cos(ao1), y0, z_c + r_out * math.sin(ao1))
        qi0, qi1 = (pi0[0], y1, pi0[2]), (pi1[0], y1, pi1[2])
        qo0, qo1 = (po0[0], y1, po0[2]), (po1[0], y1, po1[2])
        m.add_quad(pi0, po0, po1, pi1, color, part)
        m.add_quad(qi0, qi1, qo1, qo0, color, part)
        m.add_quad(po0, qo0, qo1, po1, color, part)
        m.add_quad(pi0, pi1, qi1, qi0, color, part)
        if i == 0:
            m.add_quad(pi0, qi0, qo0, po0, color, part)
        if i == segs - 1:
            m.add_quad(pi1, po1, qo1, qi1, color, part)


def _extract_clean_silhouette(tmpl_path, fill_holes=True):
    """Extract clean filled foreground silhouette from a CAD template PNG."""
    g = cv2.imread(tmpl_path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return np.ones((64, 64), dtype=np.uint8) * 255
    ink = (g < 200).astype(np.uint8) * 255
    # Close small line gaps to form watertight interior
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k, iterations=2)
    if fill_holes:
        h, w = closed.shape
        flood = closed.copy()
        mask = np.zeros((h + 2, w + 2), np.uint8)
        # Flood fill from all 4 borders
        for x in range(w):
            if flood[0, x] == 0: cv2.floodFill(flood, mask, (x, 0), 128)
            if flood[h-1, x] == 0: cv2.floodFill(flood, mask, (x, h-1), 128)
        for y in range(h):
            if flood[y, 0] == 0: cv2.floodFill(flood, mask, (0, y), 128)
            if flood[y, w-1] == 0: cv2.floodFill(flood, mask, (w-1, y), 128)
        filled = np.where(flood == 128, 0, 255).astype(np.uint8)
        # Keep largest connected component(s)
        return filled
    return closed


# ---------------------------------------------------------------------------
# 3. Builders for All 17 Exterior Components (Strict CAD mm Dimensions)
# ---------------------------------------------------------------------------
def build_sj21(tmpl_dir):
    """SJ-21 抱厦栏杆大样图 (1:20): 3150 x 1515 x 150 mm + exact CAD exterior fretwork relief."""
    m = UnifiedMesh("SJ-21", "抱厦栏杆", "planar_balustrade", "balustrade", "1:20")
    W = 3150.0
    m.add_box(-W/2, W/2, -55, 55, 0, 130, C_BRICK, "base_stone")
    m.add_box(-W/2, W/2, -50, 50, 130, 240, C_WOOD_RED, "difu_rail")
    for sx in (-1, 1):
        cx = sx * (W/2 - 75)
        m.add_box(cx-75, cx+75, -75, 75, 0, 1360, C_WOOD_RED, "end_post")
        m.add_frustum(cx, 0, 1360, 1440, 150, 150, 110, 110, C_WOOD_GOLD, "post_cap")
        m.add_box(cx-50, cx+50, -50, 50, 1440, 1515, C_WOOD_GOLD, "post_cap")
    m.add_box(-W/2+150, W/2-150, -50, 50, 1160, 1260, C_WOOD_RED, "xunzhang_rail")
    # Exact CAD exterior lattice/fretwork carved directly from SJ-21.png (z=240..1160)
    m.add_cad_relief_layer_xz(os.path.join(tmpl_dir, "SJ-21.png"), (0.055, 0.25, 0.945, 0.84),
                              -W/2+150, W/2-150, 240, 1160, -24, 24, C_WOOD_RED, "exterior_fretwork", grid_res=120)
    return m


def build_sj23():
    """SJ-23 礼拜殿前殿窗大样图 (1:30, 2018官图): 内框2160, 外砖券2932 x 720 x 2860 mm (1.420~4.280m)."""
    m = UnifiedMesh("SJ-23", "前殿窗", "planar_fenestration", "window", "1:30")
    # Wall thickness Y in [-360, +360], wooden frame recessed 300mm from exterior (y in [-60, +30])
    m.add_box(-1080, 1080, -360, 360, 0, 140, C_BRICK, "window_sill")
    # Side jambs (125mm wide each side -> 1910 clear, z=140..1920)
    m.add_box(-1080, -955, -360, 360, 140, 1920, C_BRICK, "jamb")
    m.add_box(955, 1080, -360, 360, 140, 1920, C_BRICK, "jamb")
    # Exact flat-sprung segmental brick arch: passes (±1080, 1600) & inner crown (0, 2480), ring 320+60=380 -> top 2860!
    z_spr, z_c, r_in, r_out = 1600.0, 1377.27, 1102.73, 1482.73
    _add_flat_spring_arch_y(m, z_spr, z_c, -360, 360, r_in, r_out, 28, C_BRICK, "brick_arch")
    # Horizontal wooden louver slats inside upper arch lunette (z=1920..2480, h=560mm per SJ-23)
    for z_slat in (2000, 2110, 2220, 2330, 2425):
        dz = z_slat - z_c
        if 0 < dz < r_in - 20:
            hw = min(1050.0, math.sqrt(r_in**2 - dz**2))
            m.add_box(-hw, hw, -55, 25, z_slat - 18, z_slat + 18, C_WOOD_RED, "arch_louver")
    # 4-casement wooden window frame (x in [-955, 955], z in [140, 1920])
    m.add_box(-955, 955, -60, 30, 140, 210, C_WOOD_RED, "window_frame")
    m.add_box(-955, 955, -60, 30, 1850, 1920, C_WOOD_RED, "window_frame")
    for x in (-955, -478, 0, 478, 955):
        m.add_box(x-28, x+28, -60, 30, 140, 1920, C_WOOD_RED, "mullion")
    for x in (-716, -239, 239, 716):
        m.add_box(x-15, x+15, -45, 15, 210, 1850, C_WOOD_RED, "sub_mullion")
    for z in (540, 900, 1260, 1620):
        m.add_box(-955, 955, -45, 15, z-15, z+15, C_WOOD_RED, "transom")
    return m


def build_sj24():
    """SJ-24 礼拜殿前殿门大样图 (1:50, 2018官图): 内框4370, 外砖券5372 x 720 x 6010 mm (±0.000~6.010m)."""
    m = UnifiedMesh("SJ-24", "前殿门", "planar_fenestration", "door", "1:50")
    m.add_box(-2185, 2185, -360, 360, 0, 380, C_BRICK, "threshold")
    m.add_box(-2185, -1935, -360, 360, 380, 4230, C_BRICK, "door_jamb")
    m.add_box(1935, 2185, -360, 360, 380, 4230, C_BRICK, "door_jamb")
    # Exact flat-sprung brick arch: passes (±2185, 3400) & inner crown (0, 5510), ring 440+60=500 -> top 6010!
    z_spr, z_c, r_in, r_out = 3400.0, 3323.67, 2186.33, 2686.33
    _add_flat_spring_arch_y(m, z_spr, z_c, -360, 360, r_in, r_out, 32, C_BRICK, "brick_arch")
    # Transom head beam at z=4230 (1280mm below inner crown 5510)
    m.add_box(-1935, 1935, -80, 40, 4150, 4250, C_WOOD_RED, "door_head")
    # 6 tall wooden door leaves (z=380..4150, x in [-1935, 1935], clear 3870mm)
    leaf_w = 3870.0 / 6.0
    for k in range(7):
        x = -1935 + k * leaf_w
        m.add_box(x-32, x+32, -60, 20, 380, 4150, C_WOOD_RED, "door_stile")
    # Lower solid kick panels (裙板 z=380+90..1510, h=1040mm)
    m.add_box(-1935, 1935, -45, 5, 470, 1510, C_WOOD_DARK, "kick_panel")
    # Upper lattice rails (4 rows of 440mm + 290mm top band)
    for z in (1510, 1620, 2090, 2560, 3030, 3500, 3860):
        m.add_box(-1935, 1935, -55, 15, z-22, z+22, C_WOOD_RED, "door_rail")
    return m


def build_sj25():
    """SJ-25 礼拜殿后殿单扇平开门大样图 (1:30, 2018官图): 内框1420, 外砖券2222 x 720 x 3910 mm (±0.000~3.910m)."""
    m = UnifiedMesh("SJ-25", "后殿单扇门", "planar_fenestration", "door", "1:30")
    m.add_box(-710, 710, -360, 360, 0, 110, C_BRICK, "threshold")
    m.add_box(-710, -560, -360, 360, 110, 3090, C_BRICK, "door_jamb")
    m.add_box(560, 710, -360, 360, 110, 3090, C_BRICK, "door_jamb")
    # Exact flat-sprung brick arch: inner crown 3560, ring 290+60=350 -> outer crown 3910mm (elevation 3.910m)!
    z_spr, z_c, r_in, r_out = 2760.0, 2799.0, 761.0, 1111.0
    _add_flat_spring_arch_y(m, z_spr, z_c, -360, 360, r_in, r_out, 26, C_BRICK, "brick_arch")
    # Outer wooden door frame (1120mm clear, z=110..3090, recessed 300mm from exterior)
    m.add_box(-560, 560, -60, 30, 110, 175, C_WOOD_RED, "door_frame")
    m.add_box(-560, 560, -60, 30, 3030, 3090, C_WOOD_RED, "door_frame")
    # Transom crossbeam separating double-panel door (110..2240) and upper 2x3 fanlight (2240..3090)
    m.add_box(-560, 560, -60, 30, 2170, 2260, C_WOOD_RED, "transom_beam")
    for x in (-560, -280, 0, 280, 560):
        m.add_box(x-22, x+22, -55, 25, 110, 2170, C_WOOD_RED, "door_stile")
    for x in (-560, -187, 187, 560):
        m.add_box(x-18, x+18, -50, 20, 2260, 3030, C_WOOD_RED, "fanlight_mullion")
    m.add_box(-560, 560, -50, 20, 2630, 2660, C_WOOD_RED, "fanlight_transom")
    # Lower kick panels (h=710mm -> z=175..885) + middle band + 3x285mm lattice panes
    m.add_box(-540, 540, -40, 15, 175, 885, C_WOOD_DARK, "kick_panel")
    for z in (885, 1150, 1465, 1780, 2095):
        m.add_box(-560, 560, -48, 22, z-16, z+16, C_WOOD_RED, "door_rail")
    return m


def _build_circular_window(cid, name, tmpl_dir):
    """SJ-26 / SJ-27 礼拜殿后殿圆窗大样图 (1:30, 2018官图): 外砖券D=3480, 内砖口D=2560, 木框净口D=2120, 厚720mm."""
    m = UnifiedMesh(cid, name, "planar_fenestration", "circular_window", "1:30")
    cz = 1740.0
    # Outer brick voussoir ring (R_in=1280, R_out=1740 = +390+70, full wall thickness 720)
    m.add_ring_y(0, cz, -360, 360, 1280, 1740, 40, C_BRICK, "brick_arch_ring")
    # Recessed red timber circular frame (R_in=1060 -> clear D=2120mm per 170+50=220mm label, R_out=1280)
    m.add_ring_y(0, cz, -60, 30, 1060, 1280, 36, C_WOOD_RED, "wood_ring_frame")
    # Exact CAD exterior decorative pattern carved directly from SJ-26.png / SJ-27.png
    m.add_cad_relief_layer_xz(os.path.join(tmpl_dir, f"{cid}.png"), (0.145, 0.165, 0.855, 0.835),
                              -1080, 1080, cz - 1080, cz + 1080, -45, 18,
                              C_WOOD_RED, "exterior_floral_lattice", grid_res=160,
                              circle_clip_r=1070.0, circle_cz=cz, thicken=False, ink_thresh=218)
    return m


def build_sj28(tmpl_dir):
    """SJ-28 礼拜殿后殿门大样图 (1:50): 5450 x 6220 x 720 mm + exact carved floral kick-panels."""
    m = UnifiedMesh("SJ-28", "后殿门", "planar_fenestration", "door", "1:50")
    m.add_box(-2725, 2725, -360, 360, 0, 380, C_BRICK, "threshold")
    m.add_box(-2725, -2370, -360, 360, 380, 6220, C_BRICK, "door_jamb")
    m.add_box(2370, 2725, -360, 360, 380, 6220, C_BRICK, "door_jamb")
    m.add_box(-2725, 2725, -360, 360, 5895, 6220, C_BRICK, "lintel")
    # Upper 3 transom windows (z=4885..5895)
    m.add_box(-2370, 2370, -80, 80, 4820, 4920, C_WOOD_RED, "transom_beam")
    for x in (-2370, -790, 790, 2370):
        m.add_box(x-45, x+45, -80, 80, 4885, 5895, C_WOOD_RED, "transom_post")
    # 6 wooden door leaves (z=380..4450)
    leaf_w = 4740.0 / 6.0
    for k in range(7):
        x = -2370 + k * leaf_w
        m.add_box(x-38, x+38, -80, 80, 380, 4450, C_WOOD_RED, "door_stile")
    m.add_box(-2370, 2370, -35, 40, 380, 1660, C_WOOD_DARK, "kick_panel_back")
    # Exact CAD exterior floral carving on lower panels (symmetric left-3 leaves mirrored to right-3 leaves)
    m.add_cad_relief_layer_xz(os.path.join(tmpl_dir, "SJ-28.png"), (0.095, 0.65, 0.495, 0.87),
                              -2340, 0, 620, 1620, -68, -32, C_WOOD_GOLD, "exterior_floral_carving_L", grid_res=96)
    m.add_cad_relief_layer_xz(os.path.join(tmpl_dir, "SJ-28.png"), (0.095, 0.65, 0.495, 0.87),
                              0, 2340, 620, 1620, -68, -32, C_WOOD_GOLD, "exterior_floral_carving_R", grid_res=96)
    for z in (1660, 2220, 2780, 3340, 3900, 4420):
        m.add_box(-2370, 2370, -70, 60, z-28, z+28, C_WOOD_RED, "door_rail")
    return m


def build_sj39(tmpl_dir):
    """SJ-39 南大寺披水大样图 (1:20, 2018官图): 1545 x 1160 x 1515 mm (两垂柱净距845, 柱宽120, 出挑890+120+150=1160)."""
    m = UnifiedMesh("SJ-39", "南大寺披水", "volumetric_canopy", "canopy", "1:20")
    # Exact CAD coordinates (facing -Y outward): back wall y=+580, front eave y=-580 (total depth 1160mm)
    # Front hanging posts: 890mm from wall -> y in [-430, -310] (center y=-370), 150mm front overhang -> y=-580
    # Width: 30+20+180+120+845+120+180+20+30 = 1545mm (x in [-772.5, +772.5], post centers x=±482.5, inner ±422.5)
    # Heights: 145+190+30+90+210+130+205+160+355 = 1515mm
    lotus_prof = [(12, 0), (14, 145), (62, 205), (82, 260), (68, 310), (44, 335), (48, 365)]
    for sx in (-1, 1):
        cx = sx * 482.5
        m.add_revolve_z(cx, -370, lotus_prof, 16, C_WOOD_RED, "lotus_pendant")
        m.add_box(cx - 60, cx + 60, -430, -310, 365, 1085, C_WOOD_RED, "pendant_post")
        # S-curved wall brace (撑木) from back wall (y=+580, z=415) up to front post (y=-310, z=775)
        brace = [
            (580, 415), (420, 465), (220, 560), (20, 645), (-160, 690), (-310, 705),
            (-310, 790), (-140, 770), (60, 705), (275, 610), (465, 520), (580, 495),
        ]
        m.add_extrude_poly(brace, 'x', cx - 32, cx + 32, C_WOOD_RED, "curved_wall_brace")
    # Horizontal Gualuo beams (挂落枋) strictly BETWEEN the two hanging posts (x in [-422.5, +422.5], clear 845mm!)
    m.add_box(-422.5, 422.5, -405, -335, 595, 665, C_WOOD_RED, "gualuo_lower")
    m.add_box(-422.5, 422.5, -405, -335, 795, 875, C_WOOD_RED, "gualuo_upper")
    # Upper carved floral panel (z=665..795, h=130mm)
    m.add_cad_relief_layer_xz(os.path.join(tmpl_dir, "SJ-39.png"), (0.25, 0.52, 0.75, 0.60),
                              -418, 418, 665, 795, -402, -338, C_WOOD_GOLD, "gualuo_upper_floral",
                              grid_res=96, thicken=False, ink_thresh=185)
    # Lower symmetrical openwork QueTi carving (z=455..595)
    m.add_cad_relief_layer_xz(os.path.join(tmpl_dir, "SJ-39.png"), (0.24, 0.65, 0.76, 0.74),
                              -420, 420, 455, 595, -400, -340, C_WOOD_GOLD, "gualuo_lower_queti",
                              grid_res=108, thicken=False, ink_thresh=195)
    # Front eave purlin (Φ140mm per SJ-39 section drawing, centered over post at y=-370, z=1040)
    m.add_cylinder_x(-742.5, 742.5, -370, 1040, 70.0, 18, C_WOOD_DARK, "eave_purlin")
    # Front eave valance board (挂檐板, z=795..1000) + side drop fins
    m.add_box(-742.5, 742.5, -525, -480, 905, 1000, C_WOOD_RED, "eave_valance_board")
    for sx in (-1, 1):
        m.add_box(sx * 725 - 15, sx * 725 + 15, -525, -480, 795, 910, C_WOOD_RED, "eave_side_fin")
    # Sloped canopy roof deck (y=+580 -> y=-580, width 1545mm -> x in [-772.5, +772.5])
    roof_prof = [(580, 1365), (-580, 995), (-580, 1075), (580, 1455)]
    m.add_extrude_poly(roof_prof, 'x', -772.5, 772.5, C_TILE, "canopy_roof_deck")
    # 11 cylindrical ridge tiles (筒瓦陇, top at z=1515mm exact!) + left/right round Wadang end-caps
    for x in np.linspace(-700, 700, 11):
        tile_prof = [(580, 1445), (-580, 1065), (-580, 1140), (580, 1515)]
        m.add_extrude_poly(tile_prof, 'x', x - 32, x + 32, C_BRICK, "cylindrical_tile_rib")
    for sx in (-1, 1):
        m.add_ring_y(sx * 645, 1110, -580, -515, 0, 58, 16, C_TILE, "wadang_cap")
    return m


def _build_baoxia_dougong(cid, name, role, one_sided=False, corner=False):
    """
    Rebuilt Baoxia Dougong nodes (local origin (0,0,0) = zuodou bottom center) with drawn along-eave
    beam & column context stubs (`ctx_*`), omitting inward (-Y) rear tie-beam tails (抱头梁).

    IMPORTANT 2018 CAD TITLE-BLOCK SWAP (verified against real photo DJI_20260417090450_0172_V.JPG):
      - SJ-30 (抱厦柱头科, role=column_top, on columns)  -> drawn on page-11.png (200mm wide head, 875mm W, Φ310 col stub)
      - SJ-31 (抱厦平身科, role=inter_column, mid-bay)   -> drawn on page-10.png (60mm thin head, 815mm W, NO col stub)
      - SJ-32 (抱厦角科,   role=corner, 0.00mm symmetric)-> drawn on page-12.png (1045x1045mm, Φ310 col stub, L-beams)
    Shared Baoxia context cross-sections (pixel-calibrated to <=1mm across page-10/11/12.png):
      - ctx_yanlin      : Φ240mm round eave purlin (z = 515..755 mm, cz = 635 mm)
      - ctx_fang_beam   : 60 x 100 mm along-eave beams (z = 415..515 mm, at y = -160, 0, +160 mm)
      - ctx_pingbanfang : 310 x 90 mm flat architrave plate (y in [-155,+155], z in [-90, 0] mm)
      - ctx_efang       : 110 x 170 mm lower architrave beam (y in [-55,+55], z in [-260,-90] mm)
      - ctx_column_stub : Φ310mm round column stub (SJ-30: z=-305..-90; SJ-32: z=-360..-90; SJ-31: none)
    """
    m = UnifiedMesh(cid, name, "volumetric_dougong", role, "1:15" if corner else "1:10")

    if not corner and role == "column_top":
        # --- SJ-30 抱厦柱头科 (matches page-11.png + real column-top bracket in 0172_V.JPG) ---
        # Zuodou (top 220x215, bot 162x135, z=0..75..180 mm)
        m.add_frustum(0, 0, 0, 75, 162, 135, 220, 215, C_WOOD_GOLD, "zuodou")
        m.add_box(-110.0, 110.0, -107.5, 107.5, 75, 180, C_WOOD_GOLD, "zuodou")
        # Layer 1 Huagong (Y, thick 110mm per label & 0172_V) & Guagong (X, ±270mm, z=145..225)
        hua = _scalloped_gong_2d(-212.5, 212.5, 145, 225, r=24, dip=8.0, end_flat=70.0, center_hw=35.0)
        m.add_extrude_poly(hua, 'x', -55.0, 55.0, C_WOOD_RED, "layer1_huagong")
        gua = _scalloped_gong_2d(-270.0, 270.0, 145, 225, r=24, dip=10.0, end_flat=88.0, center_hw=58.0)
        m.add_extrude_poly(gua, 'y', -30.0, 30.0, C_WOOD_RED, "layer1_guagong")
        # Wide 110mm downward Ang beak (+Y, exact page-11 profile)
        ang_prof = [(107.5, 145.0), (376.0, 76.0), (418.0, 102.0), (212.5, 225.0), (107.5, 225.0)]
        m.add_extrude_poly(ang_prof, 'x', -55.0, 55.0, C_CYAN, "ang_beak")
        # Layer 1 Shibadou (z=225..250..280 mm; wide 230mm center/front/inner dous, outer pair at ±235mm)
        for cy in (-160.0, 0.0, 160.0):
            _add_dou(m, 0.0, cy, 225.0, 230.0, 25.0, 30.0, C_WOOD_GOLD, "layer1_shibadou",
                     wy=105.0, bot_ratio_x=0.72, bot_ratio_y=0.66)
        for cx in (-235.0, 235.0):
            _add_dou(m, cx, 0.0, 225.0, 105.0, 25.0, 30.0, C_WOOD_GOLD, "layer1_shibadou")
        # Layer 2 Wangong (X, ±420mm, z=280..360) + Outer/Inner Gongs (y=±160, ±270mm, z=280..360)
        wan = _scalloped_gong_2d(-420.0, 420.0, 280, 360, r=24, dip=10.0, end_flat=88.0, center_hw=100.0)
        m.add_extrude_poly(wan, 'y', -30.0, 30.0, C_WOOD_RED, "layer2_wangong")
        og = _scalloped_gong_2d(-270.0, 270.0, 280, 360, r=24, dip=10.0, end_flat=88.0, center_hw=100.0)
        m.add_extrude_poly(og, 'y', 130.0, 190.0, C_WOOD_RED, "layer2_outer_gong")
        m.add_extrude_poly(og, 'y', -190.0, -130.0, C_WOOD_RED, "layer2_inner_gong")
        # Layer 2 Shibadou (outer ±385 -> exact 875mm span, z=360..416; mid ±235 -> z=360..430!)
        for cx in (-385.0, 385.0):
            _add_dou(m, cx, 0.0, 360.0, 105.0, 25.0, 31.0, C_WOOD_GOLD, "layer2_shibadou")
        for cx in (-235.0, 235.0):
            _add_dou(m, cx, 0.0, 360.0, 105.0, 25.0, 45.0, C_WOOD_GOLD, "layer2_shibadou")
        for cy in (-160.0, 160.0):
            for cx in (-235.0, 235.0):
                _add_dou(m, cx, cy, 360.0, 105.0, 25.0, 45.0, C_WOOD_GOLD, "layer2_shibadou")
        # Wide 200mm outward cloud-scroll beam head (z=280..580, rear cut cleanly at y=-212.5 — NO inward rear beam!)
        shua = _traced_baoxia_scroll_yz(-212.5, 452.5, 280.0, 580.0, double_sided=False)
        m.add_extrude_poly(shua, 'x', -100.0, 100.0, C_CYAN, "cloud_shuatou")

        # --- Context Stubs (ctx_*, exact page-11.png break-line span ±604 mm) ---
        hx = 604.0
        m.add_cylinder_x(-hx, hx, 0.0, 635.0, 120.0, 24, C_CTX_PURLIN, "ctx_yanlin")
        for cy in (-160.0, 0.0, 160.0):
            m.add_box(-hx, hx, cy - 30.0, cy + 30.0, 415.0, 515.0, C_CTX_PURLIN, "ctx_fang_beam")
        m.add_box(-hx, hx, -155.0, 155.0, -90.0, 0.0, C_CTX_BEAM, "ctx_pingbanfang")
        m.add_box(-hx, hx, -55.0, 55.0, -260.0, -90.0, C_CTX_BEAM, "ctx_efang")
        m.add_cylinder_z(0.0, 0.0, -305.0, -90.0, 155.0, 24, C_CTX_COL, "ctx_column_stub")

        eave_grps = ["ctx_yanlin", "ctx_fang_beam", "ctx_pingbanfang", "ctx_efang"]
        m.add_cut_plane("x", -hx, (-1, 0, 0), eave_grps)
        m.add_cut_plane("x", +hx, (+1, 0, 0), eave_grps)
        m.add_cut_plane("z", -305.0, (0, 0, -1), ["ctx_column_stub"])
        m.extra_meta = {
            "source_cad_sheet": "page-11.png (2018 title block swapped vs page-10; verified real column_top in 0172_V.JPG)",
            "has_column_stub": True,
            "rear_tail_omitted": True,
            "cad_official_body_mm": [875.0, 665.0, 580.0],
            "cad_official_with_purlin_h_mm": 755.0,
            "cad_context_mm": {
                "beam_span_x": 1208.0, "yanlin_d": 240.0, "yanlin_z": [515.0, 755.0],
                "fang_beam_dy_hz": [60.0, 100.0], "pingbanfang_dy_hz": [310.0, 90.0],
                "efang_dy_hz": [110.0, 170.0], "column_d": 310.0, "column_z": [-305.0, -90.0],
                "body_w_over_col_d": round(875.0 / 310.0, 3),
            },
            "cad_notes": "Inward (-Y) rear tie-beam tail (抱头梁, y < -212.5mm) omitted per user request.",
        }
        return m

    if not corner:
        # --- SJ-31 抱厦平身科 (matches page-10.png + real inter-column bracket in 0172_V.JPG, NO column stub) ---
        # Zuodou (top 180x215, bot 108x135, z=0..60..180 mm)
        m.add_frustum(0, 0, 0, 60, 108, 135, 180, 215, C_WOOD_GOLD, "zuodou")
        m.add_box(-90.0, 90.0, -107.5, 107.5, 60, 180, C_WOOD_GOLD, "zuodou")
        # Layer 1 Huagong (Y, thick 60mm) & Guagong (X, ±245mm + 105 dou @ ±210 -> ±262.5mm, z=145..225)
        hua = _scalloped_gong_2d(-212.5, 212.5, 145, 225, r=24, dip=8.0, end_flat=70.0, center_hw=30.0)
        m.add_extrude_poly(hua, 'x', -30.0, 30.0, C_WOOD_RED, "layer1_huagong")
        gua = _scalloped_gong_2d(-248.0, 248.0, 145, 225, r=24, dip=10.0, end_flat=78.0, center_hw=35.0)
        m.add_extrude_poly(gua, 'y', -30.0, 30.0, C_WOOD_RED, "layer1_guagong")
        # Thin 60mm downward Ang beak (+Y, exact page-10 profile)
        ang_prof = [(107.5, 145.0), (373.0, 77.0), (419.0, 101.0), (212.5, 225.0), (107.5, 225.0)]
        m.add_extrude_poly(ang_prof, 'x', -30.0, 30.0, C_CYAN, "ang_beak")
        # Layer 1 Shibadou (105x105mm, z=225..250..280 mm)
        for cx, cy in ((0.0, 0.0), (-210.0, 0.0), (210.0, 0.0), (0.0, 160.0), (0.0, -160.0)):
            _add_dou(m, cx, cy, 225.0, 105.0, 25.0, 30.0, C_WOOD_GOLD, "layer1_shibadou")
        # Layer 2 Wangong (X, ±390mm + 105 dou @ ±355 -> exact 815mm span!) & Outer/Inner Gongs (y=±160, ±248mm)
        wan = _scalloped_gong_2d(-390.0, 390.0, 280, 360, r=24, dip=10.0, end_flat=80.0, center_hw=35.0)
        m.add_extrude_poly(wan, 'y', -30.0, 30.0, C_WOOD_RED, "layer2_wangong")
        og = _scalloped_gong_2d(-248.0, 248.0, 280, 360, r=24, dip=10.0, end_flat=78.0, center_hw=35.0)
        m.add_extrude_poly(og, 'y', 130.0, 190.0, C_WOOD_RED, "layer2_outer_gong")
        m.add_extrude_poly(og, 'y', -190.0, -130.0, C_WOOD_RED, "layer2_inner_gong")
        # Layer 2 Shibadou (outer ±355 -> exact ±407.5 = 815mm, z=360..416; mid ±210 -> z=360..430!)
        for cx in (-355.0, 355.0):
            _add_dou(m, cx, 0.0, 360.0, 105.0, 25.0, 31.0, C_WOOD_GOLD, "layer2_shibadou")
        for cx in (-210.0, 0.0, 210.0):
            _add_dou(m, cx, 0.0, 360.0, 105.0, 25.0, 45.0, C_WOOD_GOLD, "layer2_shibadou")
        for cy in (-160.0, 160.0):
            for cx in (-210.0, 0.0, 210.0):
                _add_dou(m, cx, cy, 360.0, 105.0, 25.0, 45.0, C_WOOD_GOLD, "layer2_shibadou")
        # Thin 60mm symmetric double-sided cloud-scroll Shuatou (y in [-452.5, +452.5] = 905mm, z=280..500)
        shua = _traced_baoxia_scroll_yz(-452.5, 452.5, 280.0, 500.0, double_sided=True)
        m.add_extrude_poly(shua, 'x', -30.0, 30.0, C_CYAN, "cloud_shuatou")

        # --- Context Stubs (ctx_*, exact page-10.png break-line span ±604 mm; NO column stub) ---
        hx = 604.0
        m.add_cylinder_x(-hx, hx, 0.0, 635.0, 120.0, 24, C_CTX_PURLIN, "ctx_yanlin")
        for cy in (-160.0, 0.0, 160.0):
            m.add_box(-hx, hx, cy - 30.0, cy + 30.0, 415.0, 515.0, C_CTX_PURLIN, "ctx_fang_beam")
        m.add_box(-hx, hx, -155.0, 155.0, -90.0, 0.0, C_CTX_BEAM, "ctx_pingbanfang")
        m.add_box(-hx, hx, -55.0, 55.0, -260.0, -90.0, C_CTX_BEAM, "ctx_efang")

        eave_grps = ["ctx_yanlin", "ctx_fang_beam", "ctx_pingbanfang", "ctx_efang"]
        m.add_cut_plane("x", -hx, (-1, 0, 0), eave_grps)
        m.add_cut_plane("x", +hx, (+1, 0, 0), eave_grps)
        m.extra_meta = {
            "source_cad_sheet": "page-10.png (2018 title block swapped vs page-11; verified real inter_column in 0172_V.JPG)",
            "has_column_stub": False,
            "rear_tail_omitted": True,
            "cad_official_body_mm": [815.0, 905.0, 500.0],
            "cad_official_with_purlin_h_mm": 755.0,
            "cad_context_mm": {
                "beam_span_x": 1208.0, "yanlin_d": 240.0, "yanlin_z": [515.0, 755.0],
                "fang_beam_dy_hz": [60.0, 100.0], "pingbanfang_dy_hz": [310.0, 90.0],
                "efang_dy_hz": [110.0, 170.0], "column_d": None,
            },
            "cad_notes": "Inter-column bracket: no column stub, no rear tie beam; keeps open-porch symmetric cloud scroll.",
        }
        return m

    # --- SJ-32 抱厦角科 (page-12.png, 1:15, EXACT 0.000mm mirror symmetry about (-0.707,+0.707)) ---
    # Outward corner faces (-X, +Y); inward continuous wall beams run along +X and -Y to break lines (±522.5 mm).
    m.add_frustum(0, 0, 0, 60, 135, 135, 215, 215, C_WOOD_GOLD, "zuodou")
    m.add_box(-107.5, 107.5, -107.5, 107.5, 60, 180, C_WOOD_GOLD, "zuodou")
    _add_dou(m, 0.0, 0.0, 225.0, 105.0, 25.0, 30.0, C_WOOD_GOLD, "layer1_shibadou")
    _add_dou(m, 0.0, 0.0, 360.0, 105.0, 25.0, 45.0, C_WOOD_GOLD, "layer2_shibadou")

    # Build primary half (+Y outward scroll/ang, +X inward wall gongs & L-beams), then exact-mirror to (-X, -Y)!
    hua = _scalloped_gong_2d(-212.5, 212.5, 145, 225, r=24, dip=8.0, end_flat=70.0, center_hw=30.0)
    m.add_extrude_poly(hua, 'x', -30.0, 30.0, C_WOOD_RED, "layer1_huagong")
    gua_x = _scalloped_gong_2d(-107.5, 248.0, 145, 225, r=24, dip=10.0, end_flat=78.0, center_hw=35.0, round_left=False)
    m.add_extrude_poly(gua_x, 'y', -30.0, 30.0, C_WOOD_RED, "layer1_guagong")
    ang_prof = [(107.5, 145.0), (373.0, 77.0), (419.0, 101.0), (212.5, 225.0), (107.5, 225.0)]
    m.add_extrude_poly(ang_prof, 'x', -30.0, 30.0, C_CYAN, "ang_beak")
    _add_dou(m, 0.0, 160.0, 225.0, 105.0, 25.0, 30.0, C_WOOD_GOLD, "layer1_shibadou")
    _add_dou(m, 210.0, 0.0, 225.0, 105.0, 25.0, 30.0, C_WOOD_GOLD, "layer1_shibadou")

    wan_x = _scalloped_gong_2d(-107.5, 390.0, 280, 360, r=24, dip=10.0, end_flat=80.0, center_hw=35.0, round_left=False)
    m.add_extrude_poly(wan_x, 'y', -30.0, 30.0, C_WOOD_RED, "layer2_wangong")
    og_x = _scalloped_gong_2d(-160.0, 248.0, 280, 360, r=24, dip=10.0, end_flat=78.0, center_hw=35.0, round_left=False)
    m.add_extrude_poly(og_x, 'y', 130.0, 190.0, C_WOOD_RED, "layer2_outer_gong")
    ig_x = _scalloped_gong_2d(100.0, 248.0, 280, 360, r=24, dip=0.0, round_left=False)
    m.add_extrude_poly(ig_x, 'y', -190.0, -130.0, C_WOOD_RED, "layer2_inner_gong")

    _add_dou(m, 355.0, 0.0, 360.0, 105.0, 25.0, 31.0, C_WOOD_GOLD, "layer2_shibadou")
    for cx, cy in ((210.0, 0.0), (210.0, 160.0), (0.0, 160.0), (210.0, -160.0)):
        _add_dou(m, cx, cy, 360.0, 105.0, 25.0, 45.0, C_WOOD_GOLD, "layer2_shibadou")

    # Outward orthogonal cloud scroll (+Y only, rear trimmed cleanly at -212.5mm — NO inward rear tail!)
    shua_c = _traced_baoxia_scroll_yz(-212.5, 452.5, 280.0, 500.0, double_sided=False)
    m.add_extrude_poly(shua_c, 'x', -30.0, 30.0, C_CYAN, "cloud_shuatou")

    # Context X-axis beams (mirrored to Y-axis below)
    x_in = 522.5
    m.add_cylinder_x(-260.0, x_in, 0.0, 635.0, 120.0, 24, C_CTX_PURLIN, "ctx_yanlin")
    m.add_box(-522.5, x_in, -30.0, 30.0, 415.0, 515.0, C_CTX_PURLIN, "ctx_fang_beam")
    m.add_box(-440.0, x_in, 130.0, 190.0, 415.0, 515.0, C_CTX_PURLIN, "ctx_fang_beam")
    m.add_box(130.0, x_in, -190.0, -130.0, 415.0, 515.0, C_CTX_PURLIN, "ctx_fang_beam")
    m.add_box(-298.0, x_in, -155.0, 155.0, -90.0, 0.0, C_CTX_BEAM, "ctx_pingbanfang")
    m.add_box(-252.0, x_in, -55.0, 55.0, -260.0, -90.0, C_CTX_BEAM, "ctx_efang")

    # Exact diagonal mirror (x, y, z) -> (-y, -x, z) for ALL orthogonal body & context parts!
    m.mirror_parts_diag_xy({
        "layer1_huagong": "layer1_huagong_perp",
        "layer1_guagong": "layer1_guagong_perp",
        "ang_beak": "ang_beak_perp",
        "layer1_shibadou": "layer1_shibadou_perp",
        "layer2_wangong": "layer2_wangong_perp",
        "layer2_outer_gong": "layer2_outer_gong_perp",
        "layer2_inner_gong": "layer2_inner_gong_perp",
        "layer2_shibadou": "layer2_shibadou_perp",
        "cloud_shuatou": "cloud_shuatou_perp",
        "ctx_yanlin": "ctx_yanlin_perp",
        "ctx_fang_beam": "ctx_fang_beam_perp",
        "ctx_pingbanfang": "ctx_pingbanfang_perp",
        "ctx_efang": "ctx_efang_perp",
    })

    # Self-symmetric 45-deg diagonal elements pointing to (-0.707, +0.707) (rot_z_deg=45)
    # Tip r=706 -> (-499,+499) + 30/sqrt(2) = ±520.4 -> strictly within 1045x1045mm!
    diag_ang1 = [(90.0, 145.0), (565.0, 72.0), (618.0, 105.0), (260.0, 225.0), (90.0, 225.0)]
    diag_ang2 = [(115.0, 280.0), (652.0, 208.0), (708.0, 245.0), (310.0, 360.0), (115.0, 360.0)]
    m.add_extrude_poly(diag_ang1, 'x', -30.0, 30.0, C_CYAN, "corner_45_ang_lower", rot_z_deg=45.0)
    m.add_extrude_poly(diag_ang2, 'x', -30.0, 30.0, C_CYAN, "corner_45_ang_upper", rot_z_deg=45.0)
    # Two outer + one inner-intersection 45-deg rotated diamond shibadou (per page-12 plan!)
    for r_d, z_d, hb in ((226.0, 225.0, 30.0), (226.0, 360.0, 45.0), (410.0, 360.0, 45.0), (-226.0, 360.0, 45.0)):
        m.add_extrude_poly([(-52.5, -52.5), (52.5, -52.5), (52.5, 52.5), (-52.5, 52.5)],
                           'z', z_d + 25.0, z_d + 25.0 + hb, C_WOOD_GOLD, "corner_45_shibadou",
                           rot_z_deg=45.0, offset=(-r_d * math.sqrt(0.5), r_d * math.sqrt(0.5), 0.0))
    # Rear of 45-deg hip beam trimmed cleanly at inner fang intersection (r=-226, NO long rear beam tail!)
    m.add_extrude_poly([(-226.0, 415.0), (560.0, 415.0), (560.0, 515.0), (-226.0, 515.0)],
                       'x', -35.0, 35.0, C_CTX_PURLIN, "ctx_corner_beam_45", rot_z_deg=45.0)
    # Carved Islamic ablution ewer / corner vase (汤瓶/宝瓶, verified present in real photo 0499_V.JPG!)
    vase_prof = [(36, 430), (48, 460), (76, 520), (70, 585), (34, 625), (46, 665), (16, 695)]
    m.add_revolve_z(-355.0, 355.0, vase_prof, 24, C_WOOD_GOLD, "corner_vase")
    # Corner round column stub (Φ310mm, z=-360..-90mm per page-12 front_l)
    m.add_cylinder_z(0.0, 0.0, -360.0, -90.0, 155.0, 24, C_CTX_COL, "ctx_column_stub")

    # Only INWARD wall-continuing faces (+X, -Y) & bottom of column stub (-Z) are artificial break lines!
    m.add_cut_plane("x", +x_in, (+1, 0, 0), ["ctx_yanlin", "ctx_fang_beam", "ctx_pingbanfang", "ctx_efang"])
    m.add_cut_plane("y", -x_in, (0, -1, 0), ["ctx_yanlin_perp", "ctx_fang_beam_perp", "ctx_pingbanfang_perp", "ctx_efang_perp"])
    m.add_cut_plane("z", -360.0, (0, 0, -1), ["ctx_column_stub"])
    m.extra_meta = {
        "source_cad_sheet": "page-12.png (1:15, verified with real photo 0499_V.JPG incl. corner ewer 汤瓶)",
        "has_column_stub": True,
        "rear_tail_omitted": True,
        "optional_exclude_groups": ["corner_vase"],
        "cad_official_body_mm": [1045.0, 1045.0, 695.0],
        "cad_official_with_purlin_h_mm": 755.0,
        "cad_context_mm": {
            "inward_break_mm": 522.5, "yanlin_d": 240.0, "yanlin_z": [515.0, 755.0],
            "pingbanfang_dy_hz": [310.0, 90.0], "pingbanfang_overhang": 298.0,
            "efang_dy_hz": [110.0, 170.0], "efang_overhang": 252.0,
            "column_d": 310.0, "column_z": [-360.0, -90.0],
        },
        "cad_notes": "Exact 0.000mm non-chiral mirror symmetry about (-0.707,+0.707); inward rear tails omitted.",
    }
    return m


def _build_front_dougong(cid, name, role, double_cloud=False, corner=False):
    """
    Rebuilt Front Hall Dougong nodes (SJ-33/34/35, 1:10, local origin (0,0,0) = zuodou bottom center)
    with full-scale Φ250mm round eave purlin & drawn lower architrave/column context stubs (`ctx_*`).
    Omits inward (-Y) rear tie-beam tail (抱头梁) on SJ-33 and rear diagonal tail on SJ-35.

    Shared Front Hall context cross-sections (pixel-calibrated to <=1mm across page-13/14/15.png):
      - ctx_yanlin      : Φ250mm round eave purlin (z = 320..570 mm, cz = 445 mm — fixes old squashed Φ150!)
      - ctx_dianban     : 65 x 75 mm pad board (z = 245..320 mm)
      - ctx_pingbanfang : 270 x 90 mm flat architrave plate (y in [-135,+135], z in [-90, 0] mm)
      - ctx_efang       : 115 x 180 mm lower architrave beam (y in [-57.5,+57.5], z in [-270,-90] mm; S-scrolled ends on SJ-35)
      - ctx_column_stub : Φ230mm round column stub (SJ-33 & SJ-35: z=-455..-90 mm; SJ-34: none)
    """
    m = UnifiedMesh(cid, name, "volumetric_dougong", role, "1:10")

    if not corner and not double_cloud:
        # --- SJ-33 前殿柱头科 (page-13.png, 1:10; verified with real photo 0481_V.JPG) ---
        # Zuodou: top 330x215mm (±165 x ±107.5), bot 240x135mm, z=0..60..150mm (per page-13 45+240+45=330!)
        m.add_frustum(0, 0, 0, 60, 240, 135, 330, 215, C_WOOD_GOLD, "zuodou")
        m.add_box(-165.0, 165.0, -107.5, 107.5, 60, 150, C_WOOD_GOLD, "zuodou")
        # Zhengxin Gong (X, ±322.5mm, thick 70mm per 75+70+75=215, z=90..150 bar + upright arms to z=195)
        gong = _scalloped_gong_2d(-322.5, 322.5, 90.0, 195.0, r=28.0, dip=45.0, end_flat=92.5, center_hw=95.0)
        m.add_extrude_poly(gong, 'y', -35.0, 35.0, C_WOOD_RED, "zhengxin_gong")
        # Iconic inner leaf-ear cloud lobes (如意拱眼, left & right inside zhengxin_gong)
        _add_front_leaf_ear(m, +1, 23.0, C_WOOD_RED, "zhengxin_gong_ear")
        _add_front_leaf_ear(m, -1, 23.0, C_WOOD_RED, "zhengxin_gong_ear")
        # Shibadou: outer pair @ ±277.5 (115x115 -> exact 670mm width!), z=195..215..245 + center dou (0,0)
        for cx in (-277.5, 277.5):
            _add_dou(m, cx, 0.0, 195.0, 115.0, 20.0, 30.0, C_WOOD_GOLD, "shibadou",
                     bot_ratio_x=0.80, bot_ratio_y=0.74)
        _add_dou(m, 0.0, 0.0, 195.0, 115.0, 20.0, 30.0, C_WOOD_GOLD, "shibadou",
                 wy=115.0, bot_ratio_x=0.80, bot_ratio_y=0.74)
        # Wide 190mm outward cloud-scroll beam head (z=90..365, y=-107.5..+308.0; NO rear -Y 抱头梁 tail!)
        shua = _traced_sj33_scroll_yz(y_neg=-107.5, y_pos=308.0, z_bot=90.0, z_top=365.0)
        m.add_extrude_poly(shua, 'x', -95.0, 95.0, C_CYAN, "cloud_shuatou")

        # --- Context Stubs (ctx_*, exact page-13.png break-line span ±515 mm) ---
        hx = 515.0
        m.add_cylinder_x(-hx, hx, 0.0, 445.0, 125.0, 24, C_CTX_PURLIN, "ctx_yanlin")
        m.add_box(-hx, hx, -32.5, 32.5, 245.0, 320.0, C_CTX_PURLIN, "ctx_dianban")
        m.add_box(-hx, hx, -135.0, 135.0, -90.0, 0.0, C_CTX_BEAM, "ctx_pingbanfang")
        m.add_box(-hx, hx, -57.5, 57.5, -270.0, -90.0, C_CTX_BEAM, "ctx_efang")
        m.add_cylinder_z(0.0, 0.0, -455.0, -90.0, 115.0, 24, C_CTX_COL, "ctx_column_stub")

        eave_grps = ["ctx_yanlin", "ctx_dianban", "ctx_pingbanfang", "ctx_efang"]
        m.add_cut_plane("x", -hx, (-1, 0, 0), eave_grps)
        m.add_cut_plane("x", +hx, (+1, 0, 0), eave_grps)
        m.add_cut_plane("z", -455.0, (0, 0, -1), ["ctx_column_stub"])
        m.extra_meta = {
            "source_cad_sheet": "page-13.png (1:10, verified with real photo 0481_V.JPG)",
            "has_column_stub": True,
            "rear_tail_omitted": True,
            "cad_official_body_mm": [670.0, 415.5, 365.0],
            "cad_official_with_rear_beam_d_mm": 610.0,
            "cad_context_mm": {
                "beam_span_x": 1030.0, "yanlin_d": 250.0, "yanlin_z": [320.0, 570.0],
                "dianban_dy_hz": [65.0, 75.0], "pingbanfang_dy_hz": [270.0, 90.0],
                "efang_dy_hz": [115.0, 180.0], "column_d": 230.0, "column_z": [-455.0, -90.0],
                "body_w_over_col_d": round(670.0 / 230.0, 3),
                "note_real_col_d_mm": 320.0,
            },
            "cad_notes": "Inward (-Y) rear tie-beam tail (抱头梁, y < -107.5mm) omitted per user request. Real built Front Hall column ~310-320mm vs 230mm drawn on page-13.",
        }
        return m

    if not corner:
        # --- SJ-34 前殿平身科 (page-14.png, 1:10; NO column stub) ---
        # Zuodou: top 215x215mm (±107.5), bot 130x135mm, z=0..60..150mm (per page-14 40+130+40=210, px=215)
        m.add_frustum(0, 0, 0, 60, 130, 135, 215, 215, C_WOOD_GOLD, "zuodou")
        m.add_box(-107.5, 107.5, -107.5, 107.5, 60, 150, C_WOOD_GOLD, "zuodou")
        # Zhengxin Gong (X, ±322.5mm, thick 70mm, z=90..150 bar + upright arms to z=195) + inner leaf-ears
        gong = _scalloped_gong_2d(-322.5, 322.5, 90.0, 195.0, r=28.0, dip=45.0, end_flat=92.5, center_hw=35.0)
        m.add_extrude_poly(gong, 'y', -35.0, 35.0, C_WOOD_RED, "zhengxin_gong")
        _add_front_leaf_ear(m, +1, 23.0, C_WOOD_RED, "zhengxin_gong_ear")
        _add_front_leaf_ear(m, -1, 23.0, C_WOOD_RED, "zhengxin_gong_ear")
        # Shibadou: outer pair @ ±277.5 (115x115 -> exact 670mm!), center (0,0), z=195..215..245
        for cx in (-277.5, 0.0, 277.5):
            _add_dou(m, cx, 0.0, 195.0, 115.0, 20.0, 30.0, C_WOOD_GOLD, "shibadou",
                     bot_ratio_x=0.80, bot_ratio_y=0.74)
        # Thin 70mm symmetric twin-lobe cloud scroll (y in [-300, +300] = 600mm, z=90..345)
        shua = _traced_sj34_scroll_yz(half_d=300.0, z_bot=90.0, z_top=345.0)
        m.add_extrude_poly(shua, 'x', -35.0, 35.0, C_CYAN, "cloud_shuatou")

        # --- Context Stubs (ctx_*, exact page-14.png break-line span ±400 mm; NO column stub) ---
        hx = 400.0
        m.add_cylinder_x(-hx, hx, 0.0, 445.0, 125.0, 24, C_CTX_PURLIN, "ctx_yanlin")
        m.add_box(-hx, hx, -32.5, 32.5, 245.0, 320.0, C_CTX_PURLIN, "ctx_dianban")
        m.add_box(-hx, hx, -135.0, 135.0, -90.0, 0.0, C_CTX_BEAM, "ctx_pingbanfang")
        m.add_box(-hx, hx, -57.5, 57.5, -270.0, -90.0, C_CTX_BEAM, "ctx_efang")

        eave_grps = ["ctx_yanlin", "ctx_dianban", "ctx_pingbanfang", "ctx_efang"]
        m.add_cut_plane("x", -hx, (-1, 0, 0), eave_grps)
        m.add_cut_plane("x", +hx, (+1, 0, 0), eave_grps)
        m.extra_meta = {
            "source_cad_sheet": "page-14.png (1:10, verified with real photo 0481_V.JPG)",
            "has_column_stub": False,
            "rear_tail_omitted": True,
            "cad_official_body_mm": [670.0, 600.0, 345.0],
            "cad_context_mm": {
                "beam_span_x": 800.0, "yanlin_d": 250.0, "yanlin_z": [320.0, 570.0],
                "dianban_dy_hz": [65.0, 75.0], "pingbanfang_dy_hz": [270.0, 90.0],
                "efang_dy_hz": [115.0, 180.0], "column_d": None,
            },
            "cad_notes": "Inter-column bracket: no column stub, no rear tie beam; keeps open-porch symmetric cloud scroll.",
        }
        return m

    # --- SJ-35 前殿角科 (page-15.png, 1:10, EXACT 0.000mm mirror symmetry about (-0.707,+0.707)) ---
    # Outward corner faces (-X, +Y); exposed overhanging beam ends at -X and +Y (NOT break lines!);
    # inward continuous wall beams run along +X and -Y to break lines (+435 / -435 mm).
    m.add_frustum(0, 0, 0, 60, 115, 115, 215, 215, C_WOOD_GOLD, "zuodou")
    m.add_box(-107.5, 107.5, -107.5, 107.5, 60, 150, C_WOOD_GOLD, "zuodou")
    _add_dou(m, 0.0, 0.0, 195.0, 115.0, 20.0, 30.0, C_WOOD_GOLD, "shibadou",
             bot_ratio_x=0.80, bot_ratio_y=0.74)

    # Full X-axis Zhengxin Gong (±322.5 -> with 115 dou @ ±277.5 gives exact 670mm!) + inner leaf-ear on wallward +X
    gong_x = _scalloped_gong_2d(-322.5, 322.5, 90.0, 195.0, r=28.0, dip=45.0, end_flat=92.5, center_hw=35.0)
    m.add_extrude_poly(gong_x, 'y', -35.0, 35.0, C_WOOD_RED, "zhengxin_gong_x")
    _add_front_leaf_ear(m, +1, 23.0, C_WOOD_RED, "zhengxin_gong_ear_x")
    _add_front_leaf_ear(m, -1, 23.0, C_WOOD_RED, "zhengxin_gong_ear_x")
    for cx in (-277.5, 277.5):
        _add_dou(m, cx, 0.0, 195.0, 115.0, 20.0, 30.0, C_WOOD_GOLD, "shibadou",
                 bot_ratio_x=0.80, bot_ratio_y=0.74)

    # X-axis context beams: exposed outer overhang at -X (-340 yanlin/dianban, -280 pbf, S-scrolled -250..-175 efang),
    # continuous wall running inward along +X to break line +435mm!
    x_in = 435.0
    m.add_cylinder_x(-340.0, x_in, 0.0, 445.0, 125.0, 24, C_CTX_PURLIN, "ctx_yanlin")
    m.add_box(-340.0, x_in, -32.5, 32.5, 245.0, 320.0, C_CTX_PURLIN, "ctx_dianban")
    m.add_box(-280.0, x_in, -135.0, 135.0, -90.0, 0.0, C_CTX_BEAM, "ctx_pingbanfang")
    m.add_extrude_poly(_traced_sj35_efang_xz(x_in=x_in), 'y', -57.5, 57.5, C_CTX_BEAM, "ctx_efang")

    # Exact diagonal mirror (x, y, z) -> (-y, -x, z) produces symmetric Y-axis gong, dous, & overhanging L-beams!
    m.mirror_parts_diag_xy({
        "zhengxin_gong_x": "zhengxin_gong_y",
        "zhengxin_gong_ear_x": "zhengxin_gong_ear_y",
        "shibadou": "shibadou_perp",
        "ctx_yanlin": "ctx_yanlin_perp",
        "ctx_dianban": "ctx_dianban_perp",
        "ctx_pingbanfang": "ctx_pingbanfang_perp",
        "ctx_efang": "ctx_efang_perp",
    })

    # Self-symmetric central 45-deg outward scrolled corner arm (pointing to (-0.707,+0.707), verified in 0309_V.JPG!)
    # Rear ends inside zuodou (y=-80mm) — NO rear diagonal tail sticking into the porch!
    diag_scroll = _traced_sj33_scroll_yz(y_neg=-80.0, y_pos=380.0, z_bot=90.0, z_top=320.0)
    m.add_extrude_poly(diag_scroll, 'x', -35.0, 35.0, C_CYAN, "corner_45_arm", rot_z_deg=45.0)
    # Round corner column stub (Φ230mm, z=-455..-90mm per page-15.png)
    m.add_cylinder_z(0.0, 0.0, -455.0, -90.0, 115.0, 24, C_CTX_COL, "ctx_column_stub")

    # Only INWARD wall-continuing break faces (+X, -Y) & column bottom (-Z) are artificial cut planes;
    # the exposed overhanging ends at -X & +Y (incl. lotus purlin ends & S-scrolled efang) are REAL features!
    m.add_cut_plane("x", +x_in, (+1, 0, 0), ["ctx_yanlin", "ctx_dianban", "ctx_pingbanfang", "ctx_efang"])
    m.add_cut_plane("y", -x_in, (0, -1, 0), ["ctx_yanlin_perp", "ctx_dianban_perp", "ctx_pingbanfang_perp", "ctx_efang_perp"])
    m.add_cut_plane("z", -455.0, (0, 0, -1), ["ctx_column_stub"])
    m.extra_meta = {
        "source_cad_sheet": "page-15.png (1:10, verified with real photo 0309_V.JPG)",
        "has_column_stub": True,
        "rear_tail_omitted": True,
        "cad_official_body_mm": [670.0, 670.0, 320.0],
        "cad_context_mm": {
            "inward_break_mm": 435.0, "yanlin_d": 250.0, "yanlin_z": [320.0, 570.0],
            "yanlin_overhang": 340.0, "dianban_dy_hz": [65.0, 75.0],
            "pingbanfang_dy_hz": [270.0, 90.0], "pingbanfang_overhang": 280.0,
            "efang_dy_hz": [115.0, 180.0], "efang_overhang_top_bot": [250.0, 175.0],
            "column_d": 230.0, "column_z": [-455.0, -90.0],
            "body_w_over_col_d": round(670.0 / 230.0, 3),
            "note_real_col_d_mm": 320.0,
        },
        "cad_notes": "Exact 0.000mm non-chiral mirror symmetry about (-0.707,+0.707); exposed -X/+Y overhanging purlins & S-scrolled 霸王拳 efang kept as real matching edges; rear diagonal tail omitted.",
    }
    return m


def build_sj36(tmpl_dir):
    """SJ-36 前殿脊大样图 (1:20) — Chiwen sculpture (1.22 x 1.53 x 0.36 m) from CAD silhouette."""
    m = UnifiedMesh("SJ-36", "前殿正脊鸱吻", "volumetric_sculpture", "ridge_chiwen", "1:20")
    sil = _extract_clean_silhouette(os.path.join(tmpl_dir, "SJ-36.png"))
    m.add_silhouette_sculpture_xz(sil, -610, 610, 0, 1530, 360.0, C_FINIAL, "chiwen_sculpture", grid_res=72)
    return m


def build_sj37(tmpl_dir):
    """SJ-37 后殿正脊大样图 (1:30): 7565 x 2840 mm (360° Revolved Baoding + Twin Sculpted Chiwen + Dragon Ridge)."""
    m = UnifiedMesh("SJ-37", "后殿正脊全套", "volumetric_sculpture", "main_ridge", "1:30")
    # 1. Central dragon-carved main ridge body (x in [-2250, 2250], z in [0, 945], thickness 360)
    m.add_box(-2250, 2250, -180, 180, 0, 820, C_TILE, "ridge_body")
    m.add_box(-2350, 2350, -210, 210, 820, 945, C_FINIAL, "ridge_cap")
    # 2. Central Baoding finial (脊刹宝顶, 360° axis-symmetric revolution, z=945..2740, exact CAD heights!)
    baoding_prof = [
        (230, 945), (210, 1080), (165, 1180), (225, 1280), (195, 1400),
        (140, 1520), (200, 1650), (185, 1780), (130, 1880),
        (240, 2000), (310, 2200), (325, 2400), (285, 2560), (180, 2670), (65, 2720), (10, 2740)
    ]
    m.add_revolve_z(0, 0, baoding_prof, 28, C_FINIAL, "baoding_finial")
    # 3. Twin symmetrical Chiwen sculptures at x = ±3015 (extracted directly from left/right ends of SJ-37!)
    g = cv2.imread(os.path.join(tmpl_dir, "SJ-37.png"), cv2.IMREAD_GRAYSCALE)
    if g is not None:
        h, w = g.shape
        left_crop = g[:, :int(w * 0.24)]
        # Save temporary crop & sculpt both symmetric sides
        tmp_p = "/tmp/sj37_chiwen_l.png"
        cv2.imwrite(tmp_p, left_crop)
        sil_l = _extract_clean_silhouette(tmp_p)
        m.add_silhouette_sculpture_xz(sil_l, -3780, -2150, 0, 2840, 420.0, C_FINIAL, "chiwen_left", grid_res=68)
        m.add_silhouette_sculpture_xz(cv2.flip(sil_l, 1), 2150, 3780, 0, 2840, 420.0, C_FINIAL, "chiwen_right", grid_res=68)
    return m


def build_sj38(tmpl_dir):
    """SJ-38 后殿垂脊垂兽 (1:40): 1.60 x 1.78 x 0.28 m sculpted from CAD silhouette + ridge base."""
    m = UnifiedMesh("SJ-38", "后殿垂脊垂兽", "volumetric_sculpture", "sloped_ridge", "1:40")
    sil = _extract_clean_silhouette(os.path.join(tmpl_dir, "SJ-38.png"))
    m.add_silhouette_sculpture_xz(sil, -800, 800, 0, 1780, 280.0, C_FINIAL, "chuishou_sculpture", grid_res=68)
    return m


# ---------------------------------------------------------------------------
# 4. Fast NumPy Z-Buffer 3D Renderer (for 17-Model Gallery)
# ---------------------------------------------------------------------------
def render_mesh_iso(mesh_obj, width=360, height=280):
    verts = np.array(mesh_obj.verts, dtype=np.float64)
    center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    span = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))) + 1e-6
    v_rel = verts - center

    # Isometric camera: outward front is +Y (and corner (-X,+Y)) for volumetric_dougong, -Y for walls/windows
    if mesh_obj.family == "volumetric_dougong":
        cam_dir = np.array([-0.55, 0.78, 0.34])
    else:
        cam_dir = np.array([0.55, -0.78, 0.42])
    cam_dir /= np.linalg.norm(cam_dir)
    fwd = -cam_dir
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up); right /= np.linalg.norm(right)
    true_up = np.cross(right, fwd)
    light = np.array([0.4, -0.7, 0.65]); light /= np.linalg.norm(light)

    cx = v_rel @ right
    cy = v_rel @ true_up
    cz = v_rel @ fwd

    scale = min(width, height) * 0.78 / (max(cx.max() - cx.min(), cy.max() - cy.min()) + 1e-6)
    sx = width * 0.5 + (cx - 0.5*(cx.max()+cx.min())) * scale
    sy = height * 0.5 - (cy - 0.5*(cy.max()+cy.min())) * scale

    # Painter's algorithm sorted by face centroid depth (extremely fast & clean in OpenCV!)
    f_idx = np.array([[i0, i1, i2] for i0, i1, i2, _, _ in mesh_obj.faces], dtype=np.int32)
    f_col = np.array([col for _, _, _, col, _ in mesh_obj.faces], dtype=np.float32)
    z_mean = (cz[f_idx[:, 0]] + cz[f_idx[:, 1]] + cz[f_idx[:, 2]]) / 3.0
    order = np.argsort(z_mean)[::-1]  # farthest first

    v0, v1, v2 = verts[f_idx[:, 0]], verts[f_idx[:, 1]], verts[f_idx[:, 2]]
    norms = np.cross(v1 - v0, v2 - v0)
    norms /= (np.linalg.norm(norms, axis=1, keepdims=True) + 1e-12)
    shade = 0.38 + 0.62 * np.abs(norms @ light)

    canvas = np.full((height, width, 3), 247, dtype=np.uint8)
    for fi in order:
        i0, i1, i2 = f_idx[fi]
        pts = np.array([[int(round(sx[i0])), int(round(sy[i0]))],
                        [int(round(sx[i1])), int(round(sy[i1]))],
                        [int(round(sx[i2])), int(round(sy[i2]))]], dtype=np.int32)
        c = np.clip(f_col[fi] * shade[fi], 0, 255).astype(int)
        # cv2 uses BGR
        cv2.fillConvexPoly(canvas, pts, (int(c[2]), int(c[1]), int(c[0])), lineType=cv2.LINE_AA)
    return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))


def render_front_overlay(mesh_obj, tmpl_path, width=320, height=240):
    """Project 3D model onto XZ front plane and overlay (Red) on original CAD template (Black)."""
    g = cv2.imread(tmpl_path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return Image.new("RGB", (width, height), (255, 255, 255))
    h, w = g.shape
    scale_fit = min((width - 16) / w, (height - 16) / h)
    nw, nh = max(1, int(w * scale_fit)), max(1, int(h * scale_fit))
    g_rs = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(g_rs, cv2.COLOR_GRAY2BGR)

    verts = np.array(mesh_obj.verts, dtype=np.float64)
    xmin, xmax = verts[:, 0].min(), verts[:, 0].max()
    zmin, zmax = verts[:, 2].min(), verts[:, 2].max()
    sx_m = (nw - 4) / max(1e-6, xmax - xmin)
    sz_m = (nh - 4) / max(1e-6, zmax - zmin)
    s_use = min(sx_m, sz_m)
    ox = (nw - (xmax - xmin) * s_use) * 0.5
    oz = (nh - (zmax - zmin) * s_use) * 0.5

    # Draw crisp front wireframe edges
    f_idx = np.array([[i0, i1, i2] for i0, i1, i2, _, _ in mesh_obj.faces], dtype=np.int32)
    stride = max(1, len(f_idx) // 3500)
    for fi in range(0, len(f_idx), stride):
        i0, i1, i2 = f_idx[fi]
        pts = []
        for idx in (i0, i1, i2):
            u = int(round(ox + (verts[idx, 0] - xmin) * s_use))
            v = int(round(nh - oz - (verts[idx, 2] - zmin) * s_use))
            pts.append((u, v))
        cv2.line(rgb, pts[0], pts[1], (45, 45, 235), 1, cv2.LINE_AA)
        cv2.line(rgb, pts[1], pts[2], (45, 45, 235), 1, cv2.LINE_AA)

    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    canvas.paste(Image.fromarray(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)), ((width - nw)//2, (height - nh)//2))
    return canvas


def main():
    base_dir = sys.argv[1] if len(sys.argv) > 1 else "stage1_components"
    tmpl_dir = sys.argv[2] if len(sys.argv) > 2 else "cad_3view_demo/templates"
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    builders = [
        build_sj21(tmpl_dir),
        build_sj23(),
        build_sj24(),
        build_sj25(),
        _build_circular_window("SJ-26", "后殿圆窗1(直棂)", tmpl_dir),
        _build_circular_window("SJ-27", "后殿圆窗2(卷草)", tmpl_dir),
        build_sj28(tmpl_dir),
        _build_baoxia_dougong("SJ-30", "抱厦柱头科", "column_top", one_sided=False, corner=False),
        _build_baoxia_dougong("SJ-31", "抱厦平身科", "inter_column", one_sided=True, corner=False),
        _build_baoxia_dougong("SJ-32", "抱厦角科", "corner", one_sided=False, corner=True),
        _build_front_dougong("SJ-33", "前殿柱头科", "column_top", double_cloud=False, corner=False),
        _build_front_dougong("SJ-34", "前殿平身科", "inter_column", double_cloud=True, corner=False),
        _build_front_dougong("SJ-35", "前殿角科", "corner", double_cloud=False, corner=True),
        build_sj36(tmpl_dir),
        build_sj37(tmpl_dir),
        build_sj38(tmpl_dir),
        build_sj39(tmpl_dir),
    ]

    catalog = []
    cols = 5
    rows = 4
    gw, gh = 360, 305
    gallery = Image.new("RGB", (cols * gw, rows * gh), (255, 255, 255))
    gdraw = ImageDraw.Draw(gallery)

    ov_w, ov_h = 320, 265
    ov_sheet = Image.new("RGB", (cols * ov_w, rows * ov_h), (255, 255, 255))
    odraw = ImageDraw.Draw(ov_sheet)

    for idx, m in enumerate(builders):
        sub_dir = os.path.join(models_dir, m.cid)
        meta = m.export_unified(sub_dir, num_points=12000)
        catalog.append(meta)
        sx, sy, sz = meta["size_m"]
        print(f"[{idx+1:02d}/17] {m.cid} {m.name:10s} | {sx:.2f}x{sy:.2f}x{sz:.2f}m | "
              f"faces={meta['num_faces']:5d} | pts={meta['num_points']} | role={m.role}")

        r_i, c_i = idx // cols, idx % cols
        # 3D render tile
        iso = render_mesh_iso(m, gw - 8, gh - 34)
        gallery.paste(iso, (c_i * gw + 4, r_i * gh + 30))
        gdraw.rectangle([c_i*gw+1, r_i*gh+1, (c_i+1)*gw-2, (r_i+1)*gh-2], outline=(210, 215, 225), width=1)
        gdraw.text((c_i*gw + 10, r_i*gh + 8), f"{m.cid} [{m.role}] {sx:.2f}x{sy:.2f}x{sz:.2f}m", fill=(20, 30, 45))

        # Front CAD overlay tile
        ov = render_front_overlay(m, os.path.join(tmpl_dir, f"{m.cid}.png"), ov_w - 8, ov_h - 32)
        ov_sheet.paste(ov, (c_i * ov_w + 4, r_i * ov_h + 28))
        odraw.rectangle([c_i*ov_w+1, r_i*ov_h+1, (c_i+1)*ov_w-2, (r_i+1)*ov_h-2], outline=(210, 215, 225), width=1)
        odraw.text((c_i*ov_w + 8, r_i*ov_h + 7), f"{m.cid} Front Overlay (Red=3D, Black=CAD)", fill=(20, 30, 45))

    with open(os.path.join(base_dir, "stage1_catalog.json"), "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)
    gallery.save(os.path.join(base_dir, "stage1_17_models_3d_gallery.png"))
    ov_sheet.save(os.path.join(base_dir, "stage1_17_cad_overlay_verify.png"))
    print(f"\nDone! Built all {len(catalog)} unified 3D models -> {base_dir}")


if __name__ == "__main__":
    main()
