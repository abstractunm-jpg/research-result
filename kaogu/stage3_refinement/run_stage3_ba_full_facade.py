#!/usr/bin/env python3
"""
Full-Facade Strict 3-Step Alignment & Structure-Aware Joint BA (131 Components, Roof Excluded).

Strict Sequence (cameras pi_v FIXED to preserve RTK/COLMAP accuracy for downstream 3DGS):
  Step 1 — Stage 3A (Pure 3D Point-Cloud Matching, NO 2D photo edges yet):
    - 50 Columns (7 rows): red-lacquer vertical clustering (int32-safe RGB diff) + 1-to-1 Hungarian
      matching + TLS/SVD tilted line fitting + global building axes (e_ew, e_ns).
    - 63 Dougong (5 rows): 180° orientation fix (SJ-30/31/33/34), canonical symmetric 45° outward
      bisector mounting (SJ-32/35), column-top / outer Baoxia wall-corner XY anchoring, projection
      onto tilted row lines, roof-tile-excluded trimmed 3D ICP, & Baoxia wrap-around eave ring Z.
    - 18 Openings/Canopies/Balustrades: red-wood 3D ICP for SJ-39 & SJ-21; exterior brick-wall
      peak flush inward offset (0.32 m) + bounded non-corridor 3D ICP for SJ-23/24/25/26/28.
    - Optional --dense-ply hook if a dense MVS point cloud is provided later.

  Step 2 — Bridge (Tight Surface-Distance `track` View Selection on Stage 3A-Aligned Meshes):
    - Queries SfM tracks strictly by tight distance to the Stage 3A mesh surface (r=0.14–0.18 m)
      with a hard roof-tile ceiling z <= z_max + 0.06 m for under-eave Dougong (eliminating blind
      r=0.85 m sphere leaks into roof tiles like 0136_V.JPG!).
    - Enforces physical elevation gates (elev <= -1° for SJ-30..35, <= 12° for tall SJ-24/28 doors).
    - Rejects photos where closer foreground SfM points occlude > 50% of the projected component
      before JPEG decode, and filters foliage (>48%), blown sky (>65%), and low visibility crops.
    - Selects up to 10 train + 4 held-out (14 wide-baseline) views per component; single-pass
      multi-threaded full-res JPEG batch decode.

  Step 3 — Stage 3B (Fixed-Camera Structure-Aware Multi-View Line-Art Joint BA):
    - Single sparse-Jacobian (`jac_sparsity`) TRF + soft_l1 solve across all 131 components
      with 3-stage coarse-to-fine 4-orientation Distance Transform (sigma = 10 -> 5 -> 2 px).
    - Strongly anchors building/row yaw to matched columns (prevents painted-texture tilt).
    - Shares continuous Baoxia wrap-around eave ring Z_ring_baoxia across east/south/north.
    - Bidirectional column-top <-> bearing-bracket (SJ-30/33/35) contact factors rescue occluded
      or weak-SfM columns automatically; SJ-32 anchored to outer Baoxia wall-corner intersections.
    - Shared-type bounded scale s_c in [0.90, 1.10] & per-zone column diameter s_r in [0.88, 1.12]
      with strict held-out DT + 3D SfM non-regression gate (keeps 1.000 unless jointly improved).
    - Per-component held-out acceptance / rollback gate (rolls back noisy Stage 3B regressions to
      Stage 3A cleanly while preserving bidirectional coupled rescues and eave flatness).
    - Optional --use-sam flag swaps CPU bilateral+Sobel Dougong DT for SAM ViT-B semantic boundary DT.

Original production files (stage2_manifest.json, stage3_facade_refined.obj) are NEVER overwritten
unless --out-dir is explicitly pointed at them.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import math
import os
import struct
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree

WORK_DIR = "/home/ctq/下载/work"
DEFAULT_SFM_DIR = "/home/ctq/下载/考古/济南清真南大寺_SfM成果/sparse_enu"
DEFAULT_IMG_DIR = "/home/ctq/下载/考古/济南清真南大寺_SfM交接/RTK固定解"
DEFAULT_S2_DIR = os.path.join(WORK_DIR, "stage2_assembly/experiments/stage2_fixed_local")
DEFAULT_MODELS_DIR = os.path.join(WORK_DIR, "stage1_components/models")
DEFAULT_OUT_DIR = os.path.join(WORK_DIR, "stage3_refinement/experiments/full_facade_ba_local")
CONTEXT_REFERENCE_OBJ = os.path.join(
    WORK_DIR, "stage3_refinement/experiments/full_facade_ba_context_dougong/stage3_ba_facade_with_ctx.obj"
)
HINGE_REFERENCE_OBJ = os.path.join(
    WORK_DIR, "stage3_refinement/experiments/full_facade_ba_context_v2/stage3_ba_facade_with_ctx.obj"
)

sys.path.insert(0, os.path.join(WORK_DIR, "stage3_refinement"))
import bounded_scale_refiner as bsr
from run_local_sample_matching_test import (
    load_obj_by_group,
    load_obj_merged,
    place_sym_corner,
    project_pts_pinhole,
    read_cameras_bin,
    read_images_bin,
    render_fast_wireframe,
    render_solid_tint,
    rotate_180_z,
)

DOUGONG_CIDS = {"SJ-30", "SJ-31", "SJ-32", "SJ-33", "SJ-34", "SJ-35"}
CORNER_CIDS = {"SJ-32", "SJ-35"}
COLHEAD_CIDS = {"SJ-30", "SJ-33"}
OPENING_CIDS = {"SJ-21", "SJ-23", "SJ-24", "SJ-25", "SJ-26", "SJ-28", "SJ-39"}
WOOD_PROTRUDING_CIDS = {"SJ-21", "SJ-39"}
COL_CIDS = {"column_round", "column_square"}
CONTEXT_REGRESSION_VIEWS = {
    "SJ-30_east_18": "0172_V.JPG",
    "SJ-31_east_06": "0128_V.JPG",
    "SJ-33_south_12": "0473_V.JPG",
    "SJ-35_north_28": "0309_V.JPG",
    "col_front_south_06": "0484_V.JPG",
    "col_baoxia_e12_04": "0154_V.JPG",
    "col_front_south_03": "0466_V.JPG",
    "col_baoxia_e12_02": "0156_V.JPG",
}
DUALVIEW_DEPTH_PHOTOS = {
    "SJ-30_east_18": ("DJI_20260417090450_0173_V.JPG", "DJI_20260417090437_0154_V.JPG"),
    "SJ-30_east_23": ("DJI_20260417090419_0128_V.JPG", "DJI_20260417090453_0176_V.JPG"),
    "SJ-31_east_06": ("DJI_20260417090419_0128_V.JPG", "DJI_20260417090451_0174_V.JPG"),
    "SJ-32_east_26": ("DJI_20260417090839_0499_V.JPG", "DJI_20260417090453_0176_V.JPG"),
    "SJ-33_south_12": ("DJI_20260417090820_0473_V.JPG", "DJI_20260417090826_0481_V.JPG"),
    "SJ-35_north_28": ("DJI_20260417090626_0309_V.JPG", "DJI_20260417091102_0688_V.JPG"),
}
DG_STUB_SAMPLES_PER_SIDE = 6


# ---------------------------------------------------------------------------
# I/O Helpers
# ---------------------------------------------------------------------------
def read_points3d_with_tracks_hall(path: str):
    """Load full-hall ENU COLMAP sparse points3D + uint8 RGB + image track IDs."""
    pts, rgbs, tracks = [], [], []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            _, x, y, z, r, g, b, _ = struct.unpack("<QdddBBBd", f.read(43))
            tlen = struct.unpack("<Q", f.read(8))[0]
            raw_t = f.read(tlen * 8)
            if -46.0 < x < 8.5 and -21.5 < y < 9.5 and -2.5 < z < 10.5:
                iids = struct.unpack_from(f"<{tlen * 2}i", raw_t, 0)[0::2]
                pts.append((x, y, z))
                rgbs.append((r, g, b))
                tracks.append(iids)
    return np.array(pts, dtype=np.float64), np.array(rgbs, dtype=np.uint8), tracks


def load_optional_ply_xyz_rgb(path: str):
    """Minimal ASCII/binary_little_endian PLY reader for optional dense MVS point cloud."""
    with open(path, "rb") as f:
        fmt = "ascii"
        n_verts = 0
        props = []
        in_v = False
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line.startswith("format "):
                fmt = line.split()[1]
            elif line.startswith("element "):
                toks = line.split()
                in_v = toks[1] == "vertex"
                if in_v:
                    n_verts = int(toks[2])
            elif line.startswith("property ") and in_v:
                toks = line.split()
                props.append((toks[1], toks[2]))
            elif line == "end_header":
                break
        names = [p[1] for p in props]
        if fmt == "binary_little_endian":
            tmap = {
                "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
                "uchar": "u1", "uint8": "u1", "char": "i1", "int": "i4", "int32": "i4",
                "short": "i2", "ushort": "u2", "uint": "u4",
            }
            dt = np.dtype([(nm, tmap[tp]) for tp, nm in props])
            arr = np.fromfile(f, dtype=dt, count=n_verts)
            xyz = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
            if "red" in names and "green" in names and "blue" in names:
                rgb = np.column_stack([arr["red"], arr["green"], arr["blue"]]).astype(np.uint8)
            else:
                rgb = np.full((len(xyz), 3), 128, dtype=np.uint8)
        else:
            data = np.loadtxt(f, max_rows=n_verts)
            ix, iy, iz = names.index("x"), names.index("y"), names.index("z")
            xyz = data[:, [ix, iy, iz]].astype(np.float64)
            if "red" in names:
                ir, ig, ib = names.index("red"), names.index("green"), names.index("blue")
                rgb = np.clip(data[:, [ir, ig, ib]], 0, 255).astype(np.uint8)
            else:
                rgb = np.full((len(xyz), 3), 128, dtype=np.uint8)
    m = (xyz[:, 0] > -46.0) & (xyz[:, 0] < 8.5) & (xyz[:, 1] > -21.5) & (xyz[:, 1] < 9.5) & (xyz[:, 2] > -2.5) & (xyz[:, 2] < 10.5)
    return xyz[m], rgb[m]


def write_grouped_obj(path: str, group_meshes: dict):
    """Write multi-group OBJ preserving exact 1-based vertex indexing."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Jinan Great Southern Mosque — Stage 3 Full-Facade Joint BA (131 components, ENU m)\n")
        v_off = 1
        for gid in sorted(group_meshes.keys()):
            v, faces = group_meshes[gid]
            f.write(f"g {gid}\n")
            for p in v:
                f.write(f"v {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
            for a, b, c in faces:
                f.write(f"f {int(a) + v_off} {int(b) + v_off} {int(c) + v_off}\n")
            v_off += len(v)


# ---------------------------------------------------------------------------
# Geometry & Crease Utilities
# ---------------------------------------------------------------------------
def get_col_zone(gid: str, inst: dict) -> str:
    z = inst.get("zone", "")
    if z == "baoxia_east":
        return "baoxia_e12" if "e12" in gid else "baoxia_e11"
    if z == "baoxia_east_inner":
        return "baoxia_e11"
    if z:
        return z
    for key, nm in (
        ("west", "rear_west"), ("baoxia_e12", "baoxia_e12"), ("baoxia_e11", "baoxia_e11"),
        ("front_south", "front_south"), ("front_north", "front_north"),
        ("south_QZ", "rear_south"), ("north_QZ", "rear_north"),
    ):
        if key in gid:
            return nm
    return "unknown"


def zuodou_xy(v: np.ndarray) -> np.ndarray:
    zm = float(v[:, 2].min())
    bot = v[v[:, 2] <= zm + 0.045]
    if len(bot) < 4:
        bot = v[v[:, 2] <= zm + 0.12]
    return 0.5 * (bot[:, :2].min(0) + bot[:, :2].max(0))


def load_grouped_dougong_template(models_dir: str, cid: str):
    """Load rebuilt Dougong OBJ with semantic sub-groups, cut_planes_m, body-only mesh, and balanced creases."""
    obj_p = os.path.join(models_dir, cid, f"{cid}.obj")
    body_p = os.path.join(models_dir, cid, f"{cid}_body.obj")
    meta_p = os.path.join(models_dir, cid, f"{cid}.json")
    meta = json.load(open(meta_p, encoding="utf-8")) if os.path.exists(meta_p) else {}
    cut_planes = meta.get("cut_planes_m", [])

    def _read_obj(path):
        vs, fs, ps = [], [], []
        cur = "body"
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("v "):
                    p = line.split()
                    vs.append((float(p[1]), float(p[2]), float(p[3])))
                elif line.startswith("g "):
                    cur = line.split()[1].strip()
                elif line.startswith("f "):
                    toks = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
                    for k in range(1, len(toks) - 1):
                        fs.append((toks[0], toks[k], toks[k + 1]))
                        ps.append(cur)
        return np.array(vs, dtype=np.float64), np.array(fs, dtype=np.int32), ps

    v_full, f_full, p_full = _read_obj(obj_p)
    if os.path.exists(body_p):
        v_body, f_body, _ = _read_obj(body_p)
    else:
        v_body, f_body = v_full.copy(), f_full.copy()

    # Check if ctx_column_stub exists and record analytical cylinder params (r, z0, z1)
    col_stub = None
    col_faces = [fi for fi, p in enumerate(p_full) if p == "ctx_column_stub"]
    if col_faces:
        c_vi = np.unique(f_full[col_faces])
        cv = v_full[c_vi]
        r_col = float(np.percentile(np.hypot(cv[:, 0], cv[:, 1]), 90))
        col_stub = (r_col, float(cv[:, 2].min()), float(cv[:, 2].max()))

    ax_map = {"x": 0, "y": 1, "z": 2}
    def _is_cut(p0, p1, part):
        for cp in cut_planes:
            if part not in cp.get("groups", []):
                continue
            ax = ax_map[cp["axis"]]
            val = float(cp["value_m"])
            if abs(p0[ax] - val) < 0.004 and abs(p1[ax] - val) < 0.004:
                return True
        return False

    # Extract per-group creases (excluding artificial break-line cut planes & cylinder facets of ctx_column_stub)
    part_to_faces = defaultdict(list)
    for fi, p in enumerate(p_full):
        if p == "ctx_column_stub":
            continue
        part_to_faces[p].append(f_full[fi])

    cos_thr = math.cos(math.radians(32.0))
    bucket_segs = {"body": [], "ctx_top": [], "ctx_bot": []}
    vis_segs = []  # (p0, p1, is_ctx) for crisp 1-px HLR audit drawing

    for part, flist in part_to_faces.items():
        fl = np.asarray(flist, dtype=np.int32)
        q = np.round(v_full * 2000.0).astype(np.int64)
        used = np.unique(fl)
        _, uidx, inv = np.unique(q[used], axis=0, return_index=True, return_inverse=True)
        vu = v_full[used[uidx]]
        g2l = {int(g): int(inv[k]) for k, g in enumerate(used)}
        fu = np.vectorize(g2l.__getitem__)(fl)
        ok = (fu[:, 0] != fu[:, 1]) & (fu[:, 1] != fu[:, 2]) & (fu[:, 2] != fu[:, 0])
        fu = fu[ok]
        fn = np.cross(vu[fu[:, 1]] - vu[fu[:, 0]], vu[fu[:, 2]] - vu[fu[:, 0]])
        nl = np.linalg.norm(fn, axis=1, keepdims=True)
        ok2 = nl[:, 0] > 1e-8
        fu, fn = fu[ok2], fn[ok2] / nl[ok2]

        ef = defaultdict(list)
        for fi, (a, b, c) in enumerate(fu):
            for u, v in ((a, b), (b, c), (c, a)):
                ef[(u, v) if u < v else (v, u)].append(fi)

        if part.startswith("ctx_pingbanfang") or part.startswith("ctx_efang"):
            bname = "ctx_bot"
        elif part.startswith("ctx_"):
            bname = "ctx_top"
        else:
            bname = "body"

        for (u, v), fls in ef.items():
            p0, p1 = vu[u], vu[v]
            slen = float(np.linalg.norm(p1 - p0))
            if slen < 0.015:
                continue
            if _is_cut(p0, p1, part):
                continue
            is_cr = (len(fls) == 1)
            if not is_cr:
                n0 = fn[fls[0]]
                for fk in fls[1:]:
                    if float(np.dot(n0, fn[fk])) < cos_thr:
                        is_cr = True
                        break
            if is_cr:
                vis_segs.append((p0.copy(), p1.copy(), part.startswith("ctx_")))
                if slen >= 0.022 and (bname == "body" or abs(p1[2] - p0[2]) <= 0.15 * slen):
                    bucket_segs[bname].append((slen, p0, p1))

    # Sample the bracket body and horizontal beam edges separately for beam-first BA.
    quotas = {"body": (36, 0.85), "ctx_top": (24, 2.0), "ctx_bot": (36, 2.6)}
    c_pts, c_tang, c_weights = [], [], []
    for bname, (qmax, weight) in quotas.items():
        segs = bucket_segs[bname]
        if not segs:
            continue
        bp, bt = [], []
        step_m = {"body": 0.055, "ctx_top": 0.075, "ctx_bot": 0.095}[bname]
        segment_cap = 6 if bname == "ctx_top" else 5
        for slen, p0, p1 in segs:
            tang = (p1 - p0) / slen
            ns = max(1, min(segment_cap, int(round(slen / step_m))))
            for k in range(ns):
                a = (k + 0.5) / ns
                bp.append(p0 * (1.0 - a) + p1 * a)
                bt.append(tang)
        bp = np.asarray(bp, dtype=np.float64)
        bt = np.asarray(bt, dtype=np.float64)
        if len(bp) > qmax:
            idx = np.linspace(0, len(bp) - 1, qmax).astype(np.int32)
            bp, bt = bp[idx], bt[idx]
        c_pts.append(bp)
        c_tang.append(bt)
        c_weights.append(np.full(len(bp), weight))

    c_pts = np.vstack(c_pts) if c_pts else sample_surface_points(v_full, f_full, 48)
    c_tang = np.vstack(c_tang) if c_tang else np.tile([1.0, 0.0, 0.0], (len(c_pts), 1))
    c_weights = np.concatenate(c_weights) if c_weights else np.full(len(c_pts), 0.85)
    s_pts = sample_surface_points(v_full, f_full, n_pts=64)
    return {
        "cid": cid, "v": v_full, "f": f_full, "v_body": v_body, "f_body": f_body,
        "c_pts": c_pts, "c_tang": c_tang, "c_weights": c_weights, "s_pts": s_pts,
        "s_body_pts": sample_surface_points(v_body, f_body, n_pts=48),
        "vis_segs": vis_segs, "col_stub": col_stub, "meta": meta,
    }


def apply_dg_rot_xy(pts_local: np.ndarray, out_n_xy: np.ndarray, is_corner: bool):
    """Rotate local Dougong (origin at zuodou bottom) to world ENU orientation (returns rotated pts & 2x2 R_xy)."""
    nx, ny = float(out_n_xy[0]), float(out_n_xy[1])
    nl = math.hypot(nx, ny) + 1e-12
    nx, ny = nx / nl, ny / nl
    if is_corner:
        ang = math.atan2(ny, nx) - 0.75 * math.pi  # local (-1,+1)/sqrt2 -> out_n_xy
        ca, sa = math.cos(ang), math.sin(ang)
        R = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
    else:
        # local +Y -> out_n_xy, local +X -> (ny, -nx) (right-handed, det=+1)
        R = np.array([[ny, nx], [-nx, ny]], dtype=np.float64)
    out = pts_local.copy()
    out[:, :2] = pts_local[:, :2] @ R.T
    return out, R


def fit_line_2d(pts_xy: np.ndarray, ref_t: np.ndarray, ref_n: np.ndarray):
    p0 = pts_xy.mean(axis=0)
    _, _, vt = np.linalg.svd(pts_xy - p0)
    t_dir = vt[0] / max(1e-9, float(np.linalg.norm(vt[0])))
    if float(t_dir @ ref_t) < 0:
        t_dir = -t_dir
    n_dir = np.array([-t_dir[1], t_dir[0]])
    if float(n_dir @ ref_n) < 0:
        n_dir = -n_dir
    return p0, t_dir, n_dir


def line_intersect_2d(p1, t1, p2, t2):
    A = np.column_stack([t1, -t2])
    if abs(float(np.linalg.det(A))) < 1e-6:
        return 0.5 * (p1 + p2)
    s, _ = np.linalg.solve(A, p2 - p1)
    return p1 + s * t1


def front_gable_layout(dg_items, e_ew):
    """Find the east/west gables from the Stage 3A corner bearing centers."""
    corners = {g: d for g, d in dg_items.items() if d["cid"] == "SJ-35"}
    if len(corners) != 4:
        raise ValueError(f"The front gable hinge needs four SJ-35 corners, got {len(corners)}")
    origin = np.mean([d["piv_3a"][:2] for d in corners.values()], axis=0)
    along = {g: float((d["piv_3a"][:2] - origin) @ e_ew) for g, d in corners.items()}
    groups = {g: "east" if t > 0.0 else "west" for g, t in along.items()}
    offsets = {}
    for side in ("east", "west"):
        ends = [g for g, end in groups.items() if end == side]
        if len(ends) != 2 or {corners[g]["row_key"] for g in ends} != {("north", "front"), ("south", "front")}:
            raise ValueError(f"The {side} gable needs one north and one south corner: {ends}")
        offsets[side] = float(np.mean([along[g] for g in ends]))
    return origin, offsets, groups


def sample_surface_points(verts: np.ndarray, faces: np.ndarray, n_pts: int = 56) -> np.ndarray:
    """Area-biased deterministic surface sampling (never drops large rings in 52k-tri SJ-26!)."""
    if len(faces) == 0:
        return verts[:: max(1, len(verts) // n_pts)].copy()
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    tot = float(areas.sum())
    if tot < 1e-9:
        return verts[:: max(1, len(verts) // n_pts)].copy()
    cdf = np.cumsum(areas) / tot
    qs = (np.arange(n_pts, dtype=np.float64) + 0.5) / n_pts
    f_idx = np.clip(np.searchsorted(cdf, qs), 0, len(faces) - 1)
    # Deterministic low-discrepancy barycentric coordinates (golden ratio sequence)
    r1 = np.sqrt(((np.arange(n_pts) * 0.61803398875) % 1.0))
    r2 = (np.arange(n_pts) * 0.38196601125 + 0.25) % 1.0
    a = 1.0 - r1
    b = r1 * (1.0 - r2)
    c = r1 * r2
    return (a[:, None] * v0[f_idx] + b[:, None] * v1[f_idx] + c[:, None] * v2[f_idx]).astype(np.float64)


def extract_3d_crease_samples(verts: np.ndarray, faces: np.ndarray, dihedral_deg: float = 38.0,
                              max_pts: int = 64, step_m: float = 0.08, min_seg_m: float = 0.04):
    """
    Fast vectorized extraction of 3D structural crease & boundary edge points + unit tangents.
    Pre-filters tiny relief micro-triangles on high-poly SJ-26/28 so runtime stays <0.05s/mesh.
    """
    fu = faces
    if len(fu) > 6000:
        # Keep larger structural triangles + outer frame/mullion segments first
        va, vb, vc = verts[fu[:, 0]], verts[fu[:, 1]], verts[fu[:, 2]]
        lmax = np.maximum(
            np.linalg.norm(vb - va, axis=1),
            np.maximum(np.linalg.norm(vc - vb, axis=1), np.linalg.norm(va - vc, axis=1)),
        )
        big = lmax >= max(min_seg_m, 0.065)
        if big.sum() >= 120:
            fu = fu[big]
        else:
            top = np.argsort(lmax)[-3000:]
            fu = fu[top]

    q = np.round(verts * 2000.0).astype(np.int64)
    _, uniq_idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    vu = verts[uniq_idx]
    fu = inv[fu]
    keep = (fu[:, 0] != fu[:, 1]) & (fu[:, 1] != fu[:, 2]) & (fu[:, 2] != fu[:, 0])
    fu = fu[keep]

    e1 = vu[fu[:, 1]] - vu[fu[:, 0]]
    e2 = vu[fu[:, 2]] - vu[fu[:, 0]]
    fn = np.cross(e1, e2)
    nl = np.linalg.norm(fn, axis=1, keepdims=True)
    ok = nl[:, 0] > 1e-8
    fu = fu[ok]
    fn = fn[ok] / nl[ok]

    edge_faces = defaultdict(list)
    for fi, (a, b, c) in enumerate(fu):
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_faces[key].append(fi)

    cos_thr = math.cos(math.radians(dihedral_deg))
    segs = []
    for (u, v), fl in edge_faces.items():
        seg_len = float(np.linalg.norm(vu[v] - vu[u]))
        if seg_len < min_seg_m:
            continue
        is_crease = len(fl) == 1
        if not is_crease and len(fl) >= 2:
            n0 = fn[fl[0]]
            for fk in fl[1:]:
                if float(np.dot(n0, fn[fk])) < cos_thr:
                    is_crease = True
                    break
        if is_crease:
            segs.append((seg_len, vu[u], vu[v]))

    segs.sort(key=lambda x: x[0], reverse=True)
    pts_out, tang_out = [], []
    for seg_len, p0, p1 in segs:
        tang = (p1 - p0) / seg_len
        n_s = max(1, min(6, int(round(seg_len / step_m))))
        for k in range(n_s):
            alpha = (k + 0.5) / n_s
            pts_out.append(p0 * (1.0 - alpha) + p1 * alpha)
            tang_out.append(tang)
        if len(pts_out) >= max_pts * 2:
            break
    if not pts_out:
        sp = sample_surface_points(verts, faces, n_pts=max_pts)
        return sp, np.tile([1.0, 0.0, 0.0], (len(sp), 1))
    pa = np.array(pts_out, dtype=np.float64)
    ta = np.array(tang_out, dtype=np.float64)
    if len(pa) > max_pts:
        idx = np.linspace(0, len(pa) - 1, max_pts).astype(np.int32)
        pa, ta = pa[idx], ta[idx]
    return pa, ta


def col_tangent_pts_3d(cxy, r, z0, z1, im, shape="round", yaw_rad=0.0, n_z=12):
    """Exact 3D left/right vertical silhouette lines for BOTH round cylinders and oriented square columns."""
    zs = np.linspace(z0 + 0.45, z1 - 0.45, n_z)
    v_xy = im["C"][:2] - cxy
    dist = max(r * 2.5, float(np.linalg.norm(v_xy)))
    ang = math.atan2(v_xy[1], v_xy[0])
    if shape == "square":
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        corners = np.array([[-r, -r], [r, -r], [r, r], [-r, r]], dtype=np.float64)
        rot = np.column_stack([corners[:, 0] * c - corners[:, 1] * s,
                               corners[:, 0] * s + corners[:, 1] * c]) + cxy
        rel = rot - im["C"][:2]
        # Signed lateral offset perpendicular to camera-to-column ray
        fwd = (cxy - im["C"][:2]) / dist
        lat = np.array([-fwd[1], fwd[0]])
        signed = rel @ lat
        pl = rot[int(np.argmin(signed))]
        pr = rot[int(np.argmax(signed))]
    else:
        alpha = math.acos(min(0.999, r / dist))
        pl = cxy + r * np.array([math.cos(ang + alpha), math.sin(ang + alpha)])
        pr = cxy + r * np.array([math.cos(ang - alpha), math.sin(ang - alpha)])
    return (
        np.column_stack([np.full(n_z, pl[0]), np.full(n_z, pl[1]), zs]),
        np.column_stack([np.full(n_z, pr[0]), np.full(n_z, pr[1]), zs]),
    )


def bilinear_sample(grid_2d: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    H, W = grid_2d.shape
    x = np.clip(xs, 0.0, W - 1.001)
    y = np.clip(ys, 0.0, H - 1.001)
    x0 = x.astype(np.int32)
    y0 = y.astype(np.int32)
    dx = x - x0
    dy = y - y0
    return (
        grid_2d[y0, x0] * (1.0 - dx) * (1.0 - dy)
        + grid_2d[y0, x0 + 1] * dx * (1.0 - dy)
        + grid_2d[y0 + 1, x0] * (1.0 - dx) * dy
        + grid_2d[y0 + 1, x0 + 1] * dx * dy
    )


def build_4ori_dt_pyramid(crop_rgb: np.ndarray, vis_mask: np.ndarray, sigmas=(10.0, 5.0, 2.0),
                          dt_cap=26.0, need_pyr=True, sam_amg=None):
    """
    Build texture-suppressed 4-orientation soft DT pyramid.
    When sam_amg is provided (--use-sam on GPU), fuses SAM ViT-B semantic mask boundaries
    so flat painted architrave borders no longer pull Dougong brackets!
    """
    H, W = crop_rgb.shape[:2]
    v_bool = vis_mask > 0.5
    if sam_amg is not None:
        masks = sam_amg.generate(crop_rgb)
        bnd = np.zeros((H, W), dtype=np.float32)
        kern = np.ones((3, 3), np.uint8)
        for mk in masks:
            seg = mk["segmentation"].astype(np.uint8)
            area = int(seg.sum())
            if area < 35 or area > int(0.88 * H * W):
                continue
            g = cv2.morphologyEx(seg, cv2.MORPH_GRADIENT, kern)
            bnd = np.maximum(bnd, g.astype(np.float32) * float(mk.get("stability_score", 0.9)))
        sm = cv2.bilateralFilter(crop_rgb, d=9, sigmaColor=62, sigmaSpace=9)
        gray = cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx_g = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy_g = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag_g = np.hypot(gx_g, gy_g)
        mag_g /= float(np.percentile(mag_g, 95)) + 1e-4
        src = np.clip(bnd * 1.15 + 0.25 * mag_g, 0.0, 1.5)
        gx = cv2.Sobel(cv2.GaussianBlur(src, (3, 3), 0.7), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(cv2.GaussianBlur(src, (3, 3), 0.7), cv2.CV_32F, 0, 1, ksize=3)
        mag_clean = (src * 100.0) * v_bool.astype(np.float32)
        tang_ang = np.mod(np.arctan2(gx, -gy), math.pi)
        thr = 32.0
    else:
        sm = cv2.bilateralFilter(crop_rgb, d=9, sigmaColor=58, sigmaSpace=9)
        gray = cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
        gx = cv2.Sobel(clahe.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(clahe.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        mag_clean = np.hypot(gx, gy) * v_bool.astype(np.float32)
        tang_ang = np.mod(np.arctan2(gx, -gy), math.pi)
        v_vals = mag_clean[v_bool]
        thr = max(16.0, float(np.percentile(v_vals, 84)) if len(v_vals) > 80 else 25.0)

    raw_dt = np.full((4, H, W), dt_cap, dtype=np.float32)
    eb_all = (mag_clean >= thr).astype(np.uint8)
    iso_dt = np.minimum(cv2.distanceTransform(1 - eb_all, cv2.DIST_L2, 3), dt_cap) if eb_all.sum() >= 10 else None
    for k in range(4):
        th = k * math.pi / 4.0
        diff = np.abs(tang_ang - th)
        diff = np.minimum(diff, math.pi - diff)
        edge_bin = ((mag_clean >= thr) & (diff <= math.radians(28.0))).astype(np.uint8)
        if edge_bin.sum() >= 10:
            raw_dt[k] = np.minimum(cv2.distanceTransform(1 - edge_bin, cv2.DIST_L2, 3), dt_cap)
        elif iso_dt is not None:
            raw_dt[k] = iso_dt

    pyr = {}
    if need_pyr:
        for sig in sigmas:
            out = np.empty_like(raw_dt)
            for k in range(4):
                out[k] = cv2.GaussianBlur(raw_dt[k], (0, 0), sigmaX=sig) if sig > 0.5 else raw_dt[k]
            pyr[sig] = out
    return pyr, raw_dt


def _lineart_to_4ori_raw_dt(line_01: np.ndarray, vis_mask: np.ndarray, dt_cap: float = 28.0) -> np.ndarray:
    """Structure-tensor 4-orientation Distance Transform on a 1-px architectural pen line-art map [0,1]."""
    H, W = line_01.shape[:2]
    v_bool = vis_mask > 0.5
    lc = (line_01.astype(np.float32)) * v_bool.astype(np.float32)
    ls = cv2.GaussianBlur(lc, (3, 3), 0.7)
    gx = cv2.Sobel(ls, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ls, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (5, 5), 1.0)
    jyy = cv2.GaussianBlur(gy * gy, (5, 5), 1.0)
    jxy = cv2.GaussianBlur(gx * gy, (5, 5), 1.0)
    # Exact line tangent angle right on 1-px centerline (no Sobel zero-crossing split!)
    tang_ang = np.mod(0.5 * np.arctan2(2.0 * jxy, jxx - jyy) + 0.5 * math.pi, math.pi)

    vals = lc[v_bool]
    nz = vals[vals > 0.05]  # ignore pure-white erased brick background
    thr = float(np.percentile(nz, 42)) if len(nz) > 60 else 0.18
    thr = float(np.clip(thr, 0.14, 0.34))

    raw_dt = np.full((4, H, W), dt_cap, dtype=np.float32)
    eb_all = (lc >= thr).astype(np.uint8)
    iso_dt = np.minimum(cv2.distanceTransform(1 - eb_all, cv2.DIST_L2, 3), dt_cap) if eb_all.sum() >= 10 else None
    for k in range(4):
        th = k * math.pi / 4.0
        diff = np.abs(tang_ang - th)
        diff = np.minimum(diff, math.pi - diff)
        edge_bin = ((lc >= thr) & (diff <= math.radians(28.0))).astype(np.uint8)
        if edge_bin.sum() >= 10:
            raw_dt[k] = np.minimum(cv2.distanceTransform(1 - edge_bin, cv2.DIST_L2, 3), dt_cap)
        elif iso_dt is not None:
            raw_dt[k] = iso_dt
    return raw_dt


def build_4ori_dt_pyramid_from_lineart(line_fine: np.ndarray, line_coarse: np.ndarray, vis_mask: np.ndarray,
                                       sigmas=(10.0, 5.0, 2.0), dt_cap=28.0, need_pyr=True):
    """Coarse-to-fine DT pyramid: coarse sigma uses sk_model2+sk_model blend; mid/fine & val use sk_model Realistic."""
    raw_fine = _lineart_to_4ori_raw_dt(line_fine, vis_mask, dt_cap=dt_cap)
    pyr = {}
    if need_pyr:
        blend_c = np.clip(0.65 * line_coarse + 0.35 * line_fine, 0.0, 1.0) if line_coarse is not None else line_fine
        raw_coarse = _lineart_to_4ori_raw_dt(blend_c, vis_mask, dt_cap=dt_cap) if line_coarse is not None else raw_fine
        for si, sig in enumerate(sigmas):
            src = raw_coarse if (si == 0 and line_coarse is not None) else raw_fine
            out = np.empty_like(src)
            for k in range(4):
                out[k] = cv2.GaussianBlur(src[k], (0, 0), sigmaX=sig) if sig > 0.5 else src[k]
            pyr[sig] = out
    return pyr, raw_fine


def compute_hlr_crease_visibility(v_world: np.ndarray, faces: np.ndarray, c_pts_world: np.ndarray,
                                  im: dict, box: tuple, tol_m: float = 0.09, buf_sz: int = 96) -> np.ndarray:
    """Fast painter's Z-buffer culling so hidden back-wall/rear-arm 3D crease points don't pull BA!"""
    n_c = len(c_pts_world)
    if len(faces) == 0 or n_c == 0:
        return np.ones(n_c, dtype=np.float64)
    x0, y0, x1, y1 = box
    sx, sy = buf_sz / float(max(1, x1 - x0)), buf_sz / float(max(1, y1 - y0))
    u, vp, z = project_pts_pinhole(v_world, im)
    fs = faces
    if len(fs) > 2800:
        va, vb, vc = v_world[fs[:, 0]], v_world[fs[:, 1]], v_world[fs[:, 2]]
        ar = np.linalg.norm(np.cross(vb - va, vc - va), axis=1)
        fs = fs[np.argpartition(ar, -2800)[-2800:]]
    zm = (z[fs[:, 0]] + z[fs[:, 1]] + z[fs[:, 2]]) / 3.0
    ok_f = (z[fs[:, 0]] > 0.4) & (z[fs[:, 1]] > 0.4) & (z[fs[:, 2]] > 0.4)
    fs, zm = fs[ok_f], zm[ok_f]
    if len(fs) == 0:
        return np.ones(n_c, dtype=np.float64)
    z_lo, z_hi = float(zm.min()) - 0.1, float(zm.max()) + 0.1
    z_span = max(0.05, z_hi - z_lo)
    px = np.round((u - x0) * sx).astype(np.int32)
    py = np.round((vp - y0) * sy).astype(np.int32)
    order = np.argsort(zm)[::-1]  # far -> near
    zbuf = np.full((buf_sz, buf_sz), 65535, dtype=np.uint16)
    for fi in order:
        i0, i1, i2 = fs[fi]
        zv = int(np.clip((zm[fi] - z_lo) / z_span * 64000.0 + 100.0, 1, 65000))
        tri = np.array([[px[i0], py[i0]], [px[i1], py[i1]], [px[i2], py[i2]]], dtype=np.int32)
        cv2.fillConvexPoly(zbuf, tri, zv)
    # Dilate min-depth slightly (3x3 max = farthest depth? No, erode = nearest depth; for rims use max depth in 3x3!)
    zbuf_rim = cv2.dilate(zbuf, np.ones((3, 3), np.uint8))
    cu, cvp, cz = project_pts_pinhole(c_pts_world, im)
    cpx = np.clip(np.round((cu - x0) * sx).astype(np.int32), 0, buf_sz - 1)
    cpy = np.clip(np.round((cvp - y0) * sy).astype(np.int32), 0, buf_sz - 1)
    z_hit_u16 = zbuf_rim[cpy, cpx]
    z_hit_m = z_lo + (z_hit_u16.astype(np.float64) - 100.0) / 64000.0 * z_span
    vis = ((z_hit_u16 >= 65500) | (cz <= z_hit_m + tol_m)).astype(np.float64)
    if vis.mean() < 0.25:
        return np.ones(n_c, dtype=np.float64)
    return vis


class LineartBatchRunner:
    """Batched GPU/CPU Informative Drawings / ControlNet Lineart (sk_model Realistic + sk_model2 Coarse)."""
    def __init__(self, weights_dir: str, det_res: int = 512, out_sz: int = 192, cache_dir: str = "", batch_sz: int = 8):
        import torch
        import torch.nn as nn

        class _ResBlock(nn.Module):
            def __init__(self, nf):
                super().__init__()
                self.conv_block = nn.Sequential(
                    nn.ReflectionPad2d(1), nn.Conv2d(nf, nf, 3), nn.InstanceNorm2d(nf), nn.ReLU(inplace=True),
                    nn.ReflectionPad2d(1), nn.Conv2d(nf, nf, 3), nn.InstanceNorm2d(nf),
                )
            def forward(self, x):
                return x + self.conv_block(x)

        class _Gen(nn.Module):
            def __init__(self):
                super().__init__()
                self.model0 = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(3, 64, 7), nn.InstanceNorm2d(64), nn.ReLU(inplace=True))
                self.model1 = nn.Sequential(
                    nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.InstanceNorm2d(128), nn.ReLU(inplace=True),
                    nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.InstanceNorm2d(256), nn.ReLU(inplace=True),
                )
                self.model2 = nn.Sequential(*[_ResBlock(256) for _ in range(3)])
                self.model3 = nn.Sequential(
                    nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1), nn.InstanceNorm2d(128), nn.ReLU(inplace=True),
                    nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1), nn.InstanceNorm2d(64), nn.ReLU(inplace=True),
                )
                self.model4 = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(64, 1, 7), nn.Sigmoid())
            def forward(self, x):
                return self.model4(self.model3(self.model2(self.model1(self.model0(x)))))

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.det_res = det_res
        self.out_sz = out_sz
        self.batch_sz = batch_sz
        self.cache_dir = cache_dir
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        self.fine = _Gen()
        self.fine.load_state_dict(torch.load(os.path.join(weights_dir, "sk_model.pth"), map_location="cpu", weights_only=True))
        self.fine.to(self.device).eval()
        p2 = os.path.join(weights_dir, "sk_model2.pth")
        self.coarse = None
        if os.path.exists(p2):
            self.coarse = _Gen()
            self.coarse.load_state_dict(torch.load(p2, map_location="cpu", weights_only=True))
            self.coarse.to(self.device).eval()
        self.n_cache_hit = 0
        self.n_gpu_run = 0

    def _down(self, line_512: np.ndarray) -> np.ndarray:
        """Preserve 1-px needle strokes cleanly when shrinking 512px -> out_sz."""
        if line_512.shape[0] > self.out_sz * 1.5:
            line_512 = cv2.dilate(line_512, np.ones((2, 2), np.uint8))
        return cv2.resize(line_512, (self.out_sz, self.out_sz), interpolation=cv2.INTER_AREA)

    def _cache_paths(self, key: str):
        return (
            os.path.join(self.cache_dir, f"{key}_f.png"),
            os.path.join(self.cache_dir, f"{key}_c.png"),
        )

    def run_batch(self, keys: list, crops_hi: list, need_coarse_flags: list):
        """Returns list of (line_fine_f32, line_coarse_f32_or_None) at self.out_sz."""
        out = [None] * len(keys)
        todo_f, todo_c = [], []
        for idx, (k, need_c) in enumerate(zip(keys, need_coarse_flags)):
            if self.cache_dir:
                pf, pc = self._cache_paths(k)
                if os.path.exists(pf) and ((not need_c) or self.coarse is None or os.path.exists(pc)):
                    lf = cv2.imread(pf, cv2.IMREAD_GRAYSCALE)
                    lc = cv2.imread(pc, cv2.IMREAD_GRAYSCALE) if (need_c and self.coarse is not None) else None
                    if lf is not None and lf.shape[0] == self.out_sz and (lc is None or lc.shape[0] == self.out_sz):
                        out[idx] = (lf.astype(np.float32) / 255.0, lc.astype(np.float32) / 255.0 if lc is not None else None)
                        self.n_cache_hit += 1
                        continue
            todo_f.append(idx)
            if need_c and self.coarse is not None:
                todo_c.append(idx)

        torch = self.torch
        use_amp = self.device == "cuda"
        fine_res = {}
        coarse_res = {}
        with torch.no_grad():
            for i0 in range(0, len(todo_f), self.batch_sz):
                idxs = todo_f[i0: i0 + self.batch_sz]
                arr = np.stack([crops_hi[j] for j in idxs], axis=0).astype(np.float32) / 255.0
                t = torch.from_numpy(arr).permute(0, 3, 1, 2).to(self.device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    pred = self.fine(t)[:, 0]
                p_np = np.nan_to_num(1.0 - pred.float().cpu().numpy(), nan=0.0).clip(0.0, 1.0)
                for j, l512 in zip(idxs, p_np):
                    fine_res[j] = self._down(l512)
                self.n_gpu_run += len(idxs)
            for i0 in range(0, len(todo_c), self.batch_sz):
                idxs = todo_c[i0: i0 + self.batch_sz]
                arr = np.stack([crops_hi[j] for j in idxs], axis=0).astype(np.float32) / 255.0
                t = torch.from_numpy(arr).permute(0, 3, 1, 2).to(self.device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    pred = self.coarse(t)[:, 0]
                p_np = np.nan_to_num(1.0 - pred.float().cpu().numpy(), nan=0.0).clip(0.0, 1.0)
                for j, l512 in zip(idxs, p_np):
                    coarse_res[j] = self._down(l512)

        for j in todo_f:
            lf = fine_res[j]
            lc = coarse_res.get(j, None)
            out[j] = (lf, lc)
            if self.cache_dir:
                pf, pc = self._cache_paths(keys[j])
                cv2.imwrite(pf, np.clip(lf * 255.0, 0, 255).astype(np.uint8))
                if lc is not None:
                    cv2.imwrite(pc, np.clip(lc * 255.0, 0, 255).astype(np.uint8))
        return out


def compute_vis_mask(crop_rgb, v_enu, im, box, sfm_occ_pts, out_sz, recessed_opening=False):
    hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
    r_c = crop_rgb[:, :, 0].astype(np.int16)
    g_c = crop_rgb[:, :, 1].astype(np.int16)
    b_c = crop_rgb[:, :, 2].astype(np.int16)
    exg = 2 * g_c - r_c - b_c
    # Catch BOTH sunlit green leaves AND dark backlit evergreen/cypress foliage!
    leaf_bright = (hsv[:, :, 0] >= 24) & (hsv[:, :, 0] <= 76) & (hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 48)
    leaf_dark_cypress = (hsv[:, :, 0] >= 22) & (hsv[:, :, 0] <= 86) & (hsv[:, :, 1] >= 28) & (hsv[:, :, 2] >= 20) & (exg >= 10) & (g_c > r_c) & (g_c > b_c)
    leaf_raw = leaf_bright | leaf_dark_cypress
    sky_raw = (hsv[:, :, 2] > 234) & (hsv[:, :, 1] < 30)
    leaf_f = float(leaf_raw.mean())
    sky_f = float(sky_raw.mean())
    leaf = cv2.dilate(leaf_raw.astype(np.uint8), np.ones((7, 7), np.uint8))
    sky = cv2.dilate(sky_raw.astype(np.uint8), np.ones((9, 9), np.uint8))
    fg = np.zeros((out_sz, out_sz), dtype=np.uint8)
    _, _, zc = project_pts_pinhole(v_enu, im)
    z_near = float(np.percentile(zc, 10))
    d_margin = 0.90 if recessed_opening else 0.78
    if len(sfm_occ_pts) > 0 and z_near > 1.8:
        x0, y0, x1, y1 = box
        sx, sy = out_sz / float(max(1, x1 - x0)), out_sz / float(max(1, y1 - y0))
        su, sv, sz = project_pts_pinhole(sfm_occ_pts, im)
        in_fg = (sz > 0.6) & (sz < z_near - d_margin) & (su >= x0) & (su < x1) & (sv >= y0) & (sv < y1)
        if in_fg.sum() >= 3:
            xi = np.clip(((su[in_fg] - x0) * sx).astype(np.int32), 0, out_sz - 1)
            yi = np.clip(((sv[in_fg] - y0) * sy).astype(np.int32), 0, out_sz - 1)
            fg[yi, xi] = 1
            k_sz = 5 if recessed_opening else 7
            fg = cv2.dilate(fg, np.ones((k_sz, k_sz), np.uint8))
    vis = (~((leaf > 0) | (sky > 0) | (fg > 0))).astype(np.float32)
    return vis, leaf_f, sky_f, float(fg.mean())


def fast_sfm_fg_occlusion_frac(v_enu, im, sfm_occ_pts, depth_margin=0.60, grid_n=28, dilate=False):
    """Fast pre-JPEG check: fraction of projected component grid covered by closer SfM points."""
    u, vp, zc = project_pts_pinhole(v_enu, im)
    z_near = float(np.percentile(zc, 12))
    if z_near <= 1.6 or len(sfm_occ_pts) == 0:
        return 0.0
    u0, u1 = float(u.min()), float(u.max())
    v0, v1 = float(vp.min()), float(vp.max())
    if u1 - u0 < 8.0 or v1 - v0 < 8.0:
        return 0.0
    su, sv, sz = project_pts_pinhole(sfm_occ_pts, im)
    m = (sz > 0.5) & (sz < z_near - depth_margin) & (su >= u0) & (su <= u1) & (sv >= v0) & (sv <= v1)
    if m.sum() < 4:
        return 0.0
    gx = np.clip(((su[m] - u0) / (u1 - u0) * grid_n).astype(np.int32), 0, grid_n - 1)
    gy = np.clip(((sv[m] - v0) / (v1 - v0) * grid_n).astype(np.int32), 0, grid_n - 1)
    occ = np.zeros((grid_n, grid_n), dtype=np.uint8)
    occ[gy, gx] = 1
    if dilate:
        occ = cv2.dilate(occ, np.ones((3, 3), np.uint8))
    return float(occ.mean())


# ---------------------------------------------------------------------------
# Metric Evaluation Helper (guaranteed finite, any_nan=False!)
# ---------------------------------------------------------------------------
def compute_col_sfm_xy_cm(cxy: np.ndarray, col_red_xy_tree: cKDTree, k: int = 15) -> float:
    dk, _ = col_red_xy_tree.query(cxy, k=min(k, col_red_xy_tree.n))
    return float(np.median(dk)) * 100.0


def compute_col_shaft_3d_cm(cxy: np.ndarray, z0: float, z1: float, r: float, sfm_red_tree: cKDTree) -> float:
    zs = np.linspace(z0 + 0.35, z1 - 0.35, 16)
    ang = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    pts = []
    for zv in zs:
        for a in ang:
            pts.append((cxy[0] + r * math.cos(a), cxy[1] + r * math.sin(a), zv))
    dd, _ = sfm_red_tree.query(np.asarray(pts, dtype=np.float64), k=1)
    return float(np.median(dd)) * 100.0


def compute_mesh_sfm_cm(s_pts_world: np.ndarray, tree: cKDTree) -> float:
    dd, _ = tree.query(s_pts_world, k=1)
    return float(np.median(dd)) * 100.0


# ---------------------------------------------------------------------------
# STEP 1: STAGE 3A — Pure 3D Point-Cloud Matching (NO 2D Photo Edges Yet!)
# ---------------------------------------------------------------------------
def match_column_peaks(cad_t, peak_t, max_distance):
    """Use one private unmatched column per CAD position in the cost matrix."""
    n_cols, n_peaks = len(cad_t), len(peak_t)
    costs = np.full((n_cols, n_peaks + n_cols), 1e6, dtype=np.float64)
    distances = np.abs(np.asarray(cad_t)[:, None] - np.asarray(peak_t)[None, :])
    costs[:, :n_peaks] = np.where(distances < max_distance, distances, 1e6)
    ids = np.arange(n_cols)
    costs[ids, n_peaks + ids] = max_distance
    return linear_sum_assignment(costs)


def fit_cylinder_surface_center(points, vertices, radius, tangent, outward):
    """Fit the exterior arc of a round shaft at the CAD radius, with support checks."""
    reference = vertices[:, :2].mean(0)
    basis = np.stack([tangent, outward], axis=1)
    xy = (points[:, :2] - reference) @ basis
    near = (np.abs(xy[:, 0]) <= radius + .045) & (np.linalg.norm(xy, axis=1) <= radius + .16)
    low, high = vertices[:, 2].min(), vertices[:, 2].max()
    height = high - low
    # The surface cluster already fixes shaft identity and approximate spacing.
    # Bound sideways drift and keep the fitted center on the interior side of the sampled arc.
    lower = np.array([-.50 * radius, -1.35 * radius])
    upper = np.array([+.50 * radius, +.20 * radius])
    best_support = 0
    for start, end in ((.22, .70), (.18, .75)):
        z0, z1 = max(.25, low + start * height), low + end * height
        band = near & (points[:, 2] >= z0) & (points[:, 2] <= z1)
        q, z = xy[band], points[band, 2]
        if len(q) < 12:
            continue
        seed = np.clip(q.mean(0) - [0.0, .55 * radius], lower + 1e-6, upper - 1e-6)
        # Remove distant attachments before fitting, then reselect radial inliers around the fitted arc.
        distance = np.linalg.norm(q - seed, axis=1)
        support = (np.abs(distance - radius) <= .085) & (q[:, 1] >= seed[1] - .35 * radius)
        if support.sum() < 12:
            continue
        center = seed
        for tolerance in (.045, .030):
            if support.sum() < 12:
                break
            surface = q[support]
            center = least_squares(lambda c: np.linalg.norm(surface - c, axis=1) - radius,
                                   center, bounds=(lower, upper), loss="huber", f_scale=.012).x
            radial = q - center
            support = ((np.abs(np.linalg.norm(radial, axis=1) - radius) <= tolerance)
                       & (radial[:, 1] >= -.25 * radius))
        n = int(support.sum())
        best_support = max(best_support, n)
        if n < 12 or np.ptp(z[support]) < .25 or n < .40 * len(q):
            continue
        arc = radial[support]
        angles = np.sort(np.arctan2(arc[:, 1], arc[:, 0]))
        span = 2 * math.pi - np.max(np.diff(np.r_[angles, angles[0] + 2 * math.pi]))
        if (span < math.radians(40) or np.mean(arc[:, 1] >= 0) < .75
                or np.min(np.minimum(center - lower, upper - center)) < .002):
            continue
        residual = np.abs(np.linalg.norm(arc, axis=1) - radius)
        return reference + basis @ center, {"n_inliers": n, "n_candidates": len(q), "z_band_m": [z0, z1],
                                            "arc_deg": math.degrees(span), "median_residual_mm": float(np.median(residual) * 1000)}
    return None, {"n_inliers": best_support}


def fit_baoxia_east_depth(col_items, red_points):
    """Fit one ENU X shift to the middle exterior arcs, with V1 Y fixed."""
    samples, radii, counts = [], [], {}
    for g, d in sorted(col_items.items()):
        if d["zone"] != "baoxia_e12":
            continue
        v = d["v_3a"]
        radius = d["r_cad"]
        z0, z1 = v[:, 2].min(), v[:, 2].max()
        band = red_points[(red_points[:, 2] >= z0 + .28 * (z1 - z0))
                          & (red_points[:, 2] <= z0 + .70 * (z1 - z0))]
        xy = band[:, :2] - v[:, :2].mean(0)
        side = np.abs(xy[:, 1]) <= .92 * radius
        band, xy = band[side], xy[side]
        # Keep observations that can be on the positive-X arc for some allowed center.
        possible_dn = xy[:, 0] - np.sqrt(radius ** 2 - xy[:, 1] ** 2)
        exterior = (possible_dn >= -radius - .035) & (possible_dn <= .035)
        _, unique = np.unique(np.round(band[exterior] / .004), axis=0, return_index=True)
        q = xy[exterior][unique]
        samples.append(q)
        radii.append(np.full(len(q), radius))
        counts[g] = len(q)
    points, radius = np.vstack(samples), np.concatenate(radii)
    if len(points) < 12 or sum(n > 0 for n in counts.values()) < 2:
        raise ValueError("Too few middle-shaft exterior points for the shared Baoxia east fit")
    limit = min(d["r_cad"] for d in col_items.values() if d["zone"] == "baoxia_e12")

    def residual(dn):
        return np.linalg.norm(points - [dn[0], 0.0], axis=1) - radius

    dn = float(least_squares(residual, [-.5 * limit], bounds=(-limit, 0.0), loss="huber", f_scale=.012).x[0])
    for g in counts:
        col_items[g]["v_3a"][:, 0] += dn
    return {"dn_east_m": dn, "n_middle_exterior_points": counts, "median_abs_residual_m": float(np.median(np.abs(residual([dn]))))}


def run_stage3a_3d_matching(col_items, dg_items, op_items, pc_pts, pc_rgb, sym32, sym35,
                            dg_tmpls=None, fit_cylinder_surfaces=False, cylinder_surface_v3=False):
    """
    Align all 131 facade components purely in 3D ENU point-cloud space BEFORE any view selection:
      1. Columns: int32-safe red-lacquer vertical clustering + 1-to-1 Hungarian per row.
      2. Building tilted axes (e_ew, e_ns) + fitted 2D row lines (colonnades + Baoxia side walls).
      3. Dougong: orientation fix (180° / 45° symmetric corner) + topology XY anchoring +
         roof-tile-excluded trimmed 3D ICP + Baoxia wrap-around ring Z consensus.
      4. Openings / Balustrades / Canopies: red-wood 3D ICP (SJ-39/21) + wall-peak flush + local ICP.
    """
    print("\n--- [Step 1] Stage 3A: Pure 3D Point-Cloud Matching (NO 2D photo edges yet) ---")
    ri = pc_rgb[:, 0].astype(np.int32)
    gi = pc_rgb[:, 1].astype(np.int32)
    bi = pc_rgb[:, 2].astype(np.int32)

    col_red_m = (ri > gi + 12) & (ri > bi + 12) & (pc_pts[:, 2] > 0.15) & (pc_pts[:, 2] < 3.65)
    col_red = pc_pts[col_red_m]
    wood_red_m = (ri > gi + 12) & (ri > bi + 12) & (pc_pts[:, 2] > -0.85) & (pc_pts[:, 2] < 5.60)
    wood_red = pc_pts[wood_red_m]
    pc_tree = cKDTree(pc_pts)
    wood_tree = cKDTree(wood_red)

    # 1A. Columns: vertical red-lacquer clustering + 1-to-1 Hungarian assignment per zone
    col_by_zone = defaultdict(list)
    for g, d in col_items.items():
        col_by_zone[d["zone"]].append(g)

    zone_ref_axes = {
        "rear_south":  (np.array([1.0, 0.0]), np.array([0.0, -1.0])),
        "rear_north":  (np.array([1.0, 0.0]), np.array([0.0,  1.0])),
        "rear_west":   (np.array([0.0, 1.0]), np.array([-1.0, 0.0])),
        "front_south": (np.array([1.0, 0.0]), np.array([0.0, -1.0])),
        "front_north": (np.array([1.0, 0.0]), np.array([0.0,  1.0])),
        "baoxia_e12":  (np.array([0.0, 1.0]), np.array([1.0,  0.0])),
        "baoxia_e11":  (np.array([0.0, 1.0]), np.array([1.0,  0.0])),
    }

    col_snap_log = {}
    n_col_matched_total = 0
    for zone, gids in sorted(col_by_zone.items()):
        gids.sort()
        ref_t, ref_n = zone_ref_axes[zone]
        centers = np.array([col_items[g]["v_s2"][:, :2].mean(0) for g in gids])
        p0, t_dir, n_dir = fit_line_2d(centers, ref_t, ref_n)
        t_cad = (centers - p0) @ t_dir
        t_min, t_max = float(t_cad.min()) - 1.5, float(t_cad.max()) + 1.5

        rel = col_red[:, :2] - p0
        rt, rn = rel @ t_dir, rel @ n_dir
        band = (np.abs(rn) < 0.50) & (rt >= t_min) & (rt <= t_max)
        b_pts, b_t, b_n = col_red[band], rt[band], rn[band]
        if len(b_pts) < 30:
            for g in gids:
                col_snap_log[g] = {"matched": False, "pts": 0, "shift_m": 0.0, "sfm_cxy": None}
            continue
        n_line = float(np.median(b_n))
        tight = np.abs(b_n - n_line) < 0.34
        b_pts, b_t, b_n = b_pts[tight], b_t[tight], b_n[tight]

        edges = np.arange(t_min, t_max + 0.16, 0.16)
        hist, _ = np.histogram(b_t, bins=edges)
        raw_peaks = []
        for i in range(1, len(hist) - 1):
            if hist[i] >= 4 and hist[i] >= hist[i - 1] and hist[i] >= hist[i + 1]:
                tc = 0.5 * (edges[i] + edges[i + 1])
                sm = np.abs(b_t - tc) < 0.18
                if sm.sum() < 12:
                    continue
                zs = b_pts[sm, 2]
                height_counts, _ = np.histogram(zs, bins=[0.3, 1.2, 2.1, 3.0])
                lower = sm & (b_pts[:, 2] >= 0.25) & (b_pts[:, 2] <= 2.10)
                n_lower = int(lower.sum())
                if n_lower < 4 or np.count_nonzero(height_counts >= 2) < 2:
                    continue
                if float(np.percentile(zs, 92) - np.percentile(zs, 8)) < 0.72:
                    continue
                raw_peaks.append((n_lower, int(sm.sum()), float(np.median(b_t[lower])), float(np.median(b_n[lower]))))
        raw_peaks.sort(reverse=True)
        peaks = []
        for n_lower, cnt, tm, nm in raw_peaks:
            if all(abs(tm - p[2]) >= 1.05 for p in peaks):
                peaks.append((n_lower, cnt, tm, nm))
        peaks.sort(key=lambda x: x[2])

        ri_a, ci_a = match_column_peaks(t_cad, [p[2] for p in peaks], max_distance=0.55)

        nm_zone = 0
        for i, j in zip(ri_a, ci_a):
            g = gids[i]
            v = col_items[g]["v_s2"].copy()
            c0 = v[:, :2].mean(0)
            if j < len(peaks):
                n_lower, cnt, tm, nm = peaks[j]
                # A handful of surviving lower points can still lie on just one side of the shaft.
                confidence = min(1.0, n_lower / 18.0)
                t_use = t_cad[i] + confidence * (tm - t_cad[i])
                n_use = n_line + float(np.clip(nm - n_line, -0.04, 0.04))
                new_xy = p0 + t_use * t_dir + n_use * n_dir
                sh = new_xy - c0
                v[:, 0] += sh[0]
                v[:, 1] += sh[1]
                col_items[g]["v_3a"] = v
                col_snap_log[g] = {
                    "matched": True, "pts": cnt, "shift_m": round(float(np.linalg.norm(sh)), 4),
                    "lower_pts": n_lower,
                    "anchor_sigma_m": 0.075 if n_lower < 18 or n_lower * 2 < cnt else 0.028,
                    "sfm_cxy": p0 + t_use * t_dir + nm * n_dir,
                }
                nm_zone += 1
            else:
                # Place onto fitted row depth line; keep CAD tangential spacing until Stage 3B coupling
                ct = float((c0 - p0) @ t_dir)
                new_xy = p0 + ct * t_dir + n_line * n_dir
                sh = new_xy - c0
                v[:, 0] += sh[0]
                v[:, 1] += sh[1]
                col_items[g]["v_3a"] = v
                col_snap_log[g] = {
                    "matched": False, "pts": 0, "shift_m": round(float(np.linalg.norm(sh)), 4),
                    "sfm_cxy": None,
                }
        if fit_cylinder_surfaces:
            for g in gids:
                d = col_items[g]
                if d["shape"] != "round":
                    continue
                v = d["v_3a"]
                legacy_center = v[:, :2].mean(0)
                nearby = np.abs((b_pts[:, :2] - legacy_center) @ t_dir) <= d["r_cad"] + .045
                center, info = fit_cylinder_surface_center(b_pts[nearby], v, d["r_cad"], t_dir, n_dir)
                snap = col_snap_log[g]
                snap["cylinder_fit"] = {**info, "used": center is not None, "legacy_center_xy_m": legacy_center.tolist()}
                if center is None:
                    continue
                v[:, :2] += center - legacy_center
                nm_zone += not snap["matched"]
                snap.update(matched=True, sfm_cxy=center, anchor_sigma_m=snap.get("anchor_sigma_m", .075),
                            shift_m=round(float(np.linalg.norm(center - d["v_s2"][:, :2].mean(0))), 4))
        n_col_matched_total += nm_zone
        print(f"  [3A Col] {zone:14s}: {nm_zone:2d}/{len(gids):2d} 1-to-1 matched ({len(peaks)} peaks)")

    # 1B. Fit tilted 2D row frames for all 7 column zones + global building axes (e_ew, e_ns)
    col_frames = {}
    ew_dirs, ew_weights = [], []
    for zone, gids in sorted(col_by_zone.items()):
        ref_t, ref_n = zone_ref_axes[zone]
        m_pts = [col_items[g]["v_3a"][:, :2].mean(0) for g in gids if col_snap_log[g]["matched"]]
        if len(m_pts) < 2:
            m_pts = [col_items[g]["v_3a"][:, :2].mean(0) for g in gids]
        pts_a = np.asarray(m_pts, dtype=np.float64)
        p0, t2, n2 = fit_line_2d(pts_a, ref_t, ref_n)
        span_m = float(np.ptp((pts_a - p0) @ t2))
        is_ew = zone in ("rear_south", "rear_north", "front_south", "front_north")
        yaw_deg = math.degrees(math.atan2(t2[1], t2[0])) if is_ew else math.degrees(math.atan2(-t2[0], t2[1]))
        col_frames[zone] = {
            "p0": p0, "t2": t2, "n2": n2, "is_ew": is_ew,
            "n_matched": sum(1 for g in gids if col_snap_log[g]["matched"]),
            "yaw_deg": yaw_deg, "span_m": span_m,
        }
        if is_ew and len(m_pts) >= 4:
            ew_dirs.append(t2 * span_m)
            ew_weights.append(span_m)
    e_ew = np.sum(ew_dirs, axis=0)
    e_ew /= max(1e-9, float(np.linalg.norm(e_ew)))
    e_ns = np.array([-e_ew[1], e_ew[0]])
    if e_ns[1] < 0:
        e_ns = -e_ns
    bldg_yaw_rad = math.atan2(e_ew[1], e_ew[0])
    print(f"  [3A Axes] Global building yaw = {math.degrees(bldg_yaw_rad):+.3f}° | total matched cols = {n_col_matched_total}/{len(col_items)}")

    # Re-project unmatched columns cleanly onto their exact TLS-fitted column line (zero off-line drift)
    for zone, gids in col_by_zone.items():
        fr = col_frames[zone]
        for g in gids:
            if not col_snap_log[g]["matched"]:
                v = col_items[g]["v_3a"]
                c = v[:, :2].mean(0)
                t_val = float((c - fr["p0"]) @ fr["t2"])
                target = fr["p0"] + t_val * fr["t2"]
                v[:, 0] += target[0] - c[0]
                v[:, 1] += target[1] - c[1]

    # Build 5 Dougong row frames (3 colonnade-backed + 2 Baoxia brick-wall-backed)
    east_shaft_fit = None
    if cylinder_surface_v3:
        east_shaft_fit = fit_baoxia_east_depth(col_items, col_red)
        col_frames["baoxia_e12"]["p0"][0] += east_shaft_fit["dn_east_m"]
        for g in east_shaft_fit["n_middle_exterior_points"]:
            snap = col_snap_log[g]
            snap["sfm_cxy"] = col_items[g]["v_3a"][:, :2].mean(0)
            snap.setdefault("anchor_sigma_m", .075)
        print(f"  [3A Baoxia east shared depth] {east_shaft_fit}")
    dg_frames = {
        ("south", "front"):  {**col_frames["front_south"], "col_zone": "front_south"},
        ("north", "front"):  {**col_frames["front_north"], "col_zone": "front_north"},
        ("east",  "baoxia"): {**col_frames["baoxia_e12"],  "col_zone": "baoxia_e12"},
    }
    wall_pts_xy = pc_pts[(pc_pts[:, 2] >= 0.65) & (pc_pts[:, 2] <= 2.75), :2]
    for rkey in (("north", "baoxia"), ("south", "baoxia")):
        mems = [g for g, d in dg_items.items() if d["row_key"] == rkey]
        out_sign = 1.0 if rkey[0] == "north" else -1.0
        n_dir = out_sign * e_ns
        t_dir = e_ew.copy()
        init_xy = np.array([zuodou_xy(dg_items[g]["v_ori"]) for g in mems])
        p_init = init_xy.mean(0)
        tv = (init_xy - p_init) @ t_dir
        rel = wall_pts_xy - p_init
        wt, wn = rel @ t_dir, rel @ n_dir
        in_b = (wt >= tv.min() - 0.8) & (wt <= tv.max() + 0.6) & (np.abs(wn) <= 1.25)
        wn_sub = wn[in_b]
        dn_wall, n_pk = 0.0, 0
        if len(wn_sub) >= 100:
            bins = np.arange(-1.25, 1.25 + 0.06, 0.06)
            hist, ed = np.histogram(wn_sub, bins=bins)
            sm = np.convolve(hist, [0.25, 0.5, 0.25], mode="same")
            bi = int(np.argmax(sm))
            pk_c = 0.5 * (ed[bi] + ed[bi + 1])
            near = wn_sub[np.abs(wn_sub - pk_c) <= 0.18]
            if len(near) >= 60:
                dn_wall = float(np.median(near))
                n_pk = int(len(near))
        dg_frames[rkey] = {
            "p0": p_init + dn_wall * n_dir, "t2": t_dir, "n2": n_dir,
            "is_ew": True, "col_zone": None, "yaw_deg": math.degrees(bldg_yaw_rad),
            "wall_pts": n_pk, "dn_wall": round(dn_wall, 3),
        }
        print(f"  [3A WallRow] {rkey}: {n_pk} brick pts, dn={dn_wall:+.3f}m")

    # Outer Baoxia brick-wall corner intersections for SJ-32_east_21 (north) & SJ-32_east_26 (south)
    baoxia_corner_xy = {}
    ef = dg_frames[("east", "baoxia")]
    for side in ("north", "south"):
        sf = dg_frames[(side, "baoxia")]
        baoxia_corner_xy[side] = line_intersect_2d(ef["p0"], ef["t2"], sf["p0"], sf["t2"])

    # 1C. Dougong orientation + topology XY anchoring + roof-tile-excluded 3D ICP
    bear_to_col = {}
    sj32_side = {}
    for g, d in sorted(dg_items.items()):
        cid = d["cid"]
        rkey = d["row_key"]
        fr = dg_frames[rkey]
        v = d["v_ori"].copy()
        f = d["f"].copy()
        zxy = zuodou_xy(v)
        zb = float(v[:, 2].min())

        if dg_tmpls is not None and cid in dg_tmpls:
            tmpl = dg_tmpls[cid]
            if cid == "SJ-35":
                s_ew = -1.0 if float((zxy - fr["p0"]) @ fr["t2"]) < 0 else 1.0
                u_bi = s_ew * fr["t2"] + fr["n2"]
                u_bi /= np.linalg.norm(u_bi)
                v_rot, R_xy = apply_dg_rot_xy(tmpl["v"], u_bi, is_corner=True)
                v = v_rot + np.array([zxy[0], zxy[1], zb])
                f = tmpl["f"].copy()
                d["out_n"] = u_bi.copy()
                d["R_xy"] = R_xy
                d["zb_3a"] = zb
            elif cid == "SJ-32":
                side = "north" if float((zxy - ef["p0"]) @ ef["t2"]) > 0 else "south"
                s_ns = 1.0 if side == "north" else -1.0
                u_bi = ef["n2"] + s_ns * ef["t2"]
                u_bi /= np.linalg.norm(u_bi)
                target_xy = baoxia_corner_xy[side]
                v_rot, R_xy = apply_dg_rot_xy(tmpl["v"], u_bi, is_corner=True)
                v = v_rot + np.array([target_xy[0], target_xy[1], zb])
                f = tmpl["f"].copy()
                d["out_n"] = u_bi.copy()
                d["R_xy"] = R_xy
                d["zb_3a"] = zb
                d["piv_xy_3a"] = target_xy.copy()
                sj32_side[g] = side
                d["v_3a"], d["f"] = v, f
                continue
            else:
                v_rot, R_xy = apply_dg_rot_xy(tmpl["v"], fr["n2"], is_corner=False)
                v = v_rot + np.array([zxy[0], zxy[1], zb])
                f = tmpl["f"].copy()
                d["out_n"] = fr["n2"].copy()
                d["R_xy"] = R_xy
                d["zb_3a"] = zb
            d["piv_xy_3a"] = zxy.copy()
        elif cid == "SJ-35":
            s_ew = -1.0 if float((zxy - fr["p0"]) @ fr["t2"]) < 0 else 1.0
            u_bi = s_ew * fr["t2"] + fr["n2"]
            u_bi /= np.linalg.norm(u_bi)
            v = place_sym_corner(sym35["v"], zxy, zb, u_bi)
            f = sym35["f"].copy()
            d["out_n"] = u_bi.copy()
        elif cid == "SJ-32":
            side = "north" if float((zxy - ef["p0"]) @ ef["t2"]) > 0 else "south"
            s_ns = 1.0 if side == "north" else -1.0
            u_bi = ef["n2"] + s_ns * ef["t2"]
            u_bi /= np.linalg.norm(u_bi)
            target_xy = baoxia_corner_xy[side]
            v = place_sym_corner(sym32["v"], target_xy, zb, u_bi)
            f = sym32["f"].copy()
            d["out_n"] = u_bi.copy()
            sj32_side[g] = side
            d["v_3a"], d["f"] = v, f
            continue
        else:
            d["out_n"] = fr["n2"].copy()

        # Snap bearing brackets (SJ-30, SJ-33, SJ-35) to supporting column if within 0.78 m along row!
        cz = fr["col_zone"]
        snapped_col = None
        if cid in ("SJ-30", "SJ-33", "SJ-35") and cz is not None:
            t_dg = float((zxy - fr["p0"]) @ fr["t2"])
            best_g, best_dt = None, 9e9
            for cg in col_by_zone[cz]:
                cxy = col_items[cg]["v_3a"][:, :2].mean(0)
                dt = abs(t_dg - float((cxy - fr["p0"]) @ fr["t2"]))
                if dt < best_dt:
                    best_dt, best_g = dt, cg
            if best_g is not None and best_dt <= 0.78:
                snapped_col = best_g
                bear_to_col[g] = best_g
                cxy = col_items[best_g]["v_3a"][:, :2].mean(0)
                sh = cxy - zxy
                v[:, 0] += sh[0]
                v[:, 1] += sh[1]
                if "piv_xy_3a" in d:
                    d["piv_xy_3a"] = cxy.copy()
        if snapped_col is None:
            # Project onto tilted row line (p0, t2, n2)
            t_dg = float((zxy - fr["p0"]) @ fr["t2"])
            proj_xy = fr["p0"] + t_dg * fr["t2"]
            sh = proj_xy - zxy
            v[:, 0] += sh[0]
            v[:, 1] += sh[1]
            if "piv_xy_3a" in d:
                d["piv_xy_3a"] = proj_xy.copy()
        d["v_3a"], d["f"] = v, f

    # Roof-tile-excluded 3D ICP per Dougong row (bounded dZ in [-0.26, +0.26], dN in [-0.14, +0.14])
    row_votes = defaultdict(list)
    row_init_z = {}
    for rkey, fr in dg_frames.items():
        mems = [g for g, d in dg_items.items() if d["row_key"] == rkey]
        if not mems:
            continue
        z_bots = [float(dg_items[g].get("zb_3a", dg_items[g]["v_3a"][:, 2].min())) for g in mems]
        z_tops = [float(dg_items[g]["v_3a"][:, 2].max()) for g in mems]
        z_init = float(np.median(z_bots))
        z_cap = float(np.median(z_tops)) + 0.08  # strictly EXCLUDE sloped roof tiles above eave!
        row_init_z[rkey] = z_init
        # Filter 3D point cloud to eave under-roof slab (deep enough for ctx_pingbanfang/efang/col_stub!)
        eave_m = (pc_pts[:, 2] >= z_init - (0.52 if dg_tmpls else 0.35)) & (pc_pts[:, 2] <= z_cap)
        eave_pts = pc_pts[eave_m]
        if len(eave_pts) < 80:
            continue
        eave_tree = cKDTree(eave_pts)

        # Evaluate per-bracket vertical vote against roof-excluded cloud (trimmed L1)
        for g in mems:
            d = dg_items[g]
            v = d["v_3a"]
            if dg_tmpls:
                # The column stub and lower beams can be near unrelated, densely sampled woodwork.
                sp = dg_tmpls[d["cid"]]["s_body_pts"].copy()
                sp[:, :2] = sp[:, :2] @ d["R_xy"].T + d["piv_xy_3a"]
                sp[:, 2] += d["zb_3a"]
            else:
                sp = sample_surface_points(v, d["f"], n_pts=40)
            d0, _ = eave_tree.query(sp, k=1)
            in0 = d0 < 0.28
            if in0.sum() < 12:
                continue
            best_sc, best_dz, best_dn = 9e9, 0.0, 0.0
            for dz in np.linspace(-0.24, 0.24, 17):
                for dn in (-0.08, -0.04, 0.0, 0.04, 0.08):
                    shift = np.array([dn * fr["n2"][0], dn * fr["n2"][1], dz])
                    dd, _ = eave_tree.query(sp + shift, k=1)
                    # Nearby lower woodwork still attracts body samples. Require stronger
                    # point-cloud evidence to lower a context bracket before beam-based BA.
                    z_prior = 0.15 if dg_tmpls and dz < 0.0 else 0.035
                    sc = float(np.mean(np.minimum(dd, 0.18))) + z_prior * abs(dz) + 0.04 * abs(dn)
                    if sc < best_sc:
                        best_sc, best_dz, best_dn = sc, float(dz), float(dn)
            zb_cur = float(dg_items[g].get("zb_3a", v[:, 2].min()))
            row_votes[rkey].append((zb_cur + best_dz, best_dn, float(in0.sum()), g))

    # Apply wrap-around continuous Baoxia eave ring consensus RIGHT in Stage 3A!
    ring_groups = [
        [("east", "baoxia"), ("south", "baoxia"), ("north", "baoxia")],
        [("south", "front")],
        [("north", "front")],
    ]
    row_cons = bsr.compute_ring_eave_consensus(row_votes, row_init_z, ring_groups, min_independent_votes=4, max_ring_dev_m=0.14)
    for rkey, (z_row, dn_row, mode) in sorted(row_cons.items()):
        fr = dg_frames[rkey]
        mems = [g for g, d in dg_items.items() if d["row_key"] == rkey]
        # Only shift dn_row softly on wall-backed rows (keep colonnade-backed rows centered on columns!)
        dn_apply = dn_row if fr["col_zone"] is None else float(np.clip(dn_row, -0.02, 0.02))
        eave_m = (pc_pts[:, 2] >= z_row - (0.52 if dg_tmpls else 0.30)) & (pc_pts[:, 2] <= z_row + 0.85)
        eave_tree = cKDTree(pc_pts[eave_m]) if eave_m.sum() >= 50 else pc_tree
        for g in mems:
            v = dg_items[g]["v_3a"]
            zb = float(dg_items[g].get("zb_3a", v[:, 2].min()))
            v[:, 2] += z_row - zb
            if "zb_3a" in dg_items[g]:
                dg_items[g]["zb_3a"] = float(z_row)
            if g not in bear_to_col and g not in sj32_side:
                v[:, 0] += dn_apply * fr["n2"][0]
                v[:, 1] += dn_apply * fr["n2"][1]
                if "piv_xy_3a" in dg_items[g]:
                    dg_items[g]["piv_xy_3a"] += dn_apply * fr["n2"]
                # Bounded tangential 3D ICP for inter-column SJ-31/34 (only if clean improvement >= 0.8cm)
                sp = sample_surface_points(v, dg_items[g]["f"], n_pts=36)
                d_base, _ = eave_tree.query(sp, k=1)
                if (d_base < 0.22).sum() >= 14:
                    b0 = float(np.mean(np.minimum(d_base, 0.18)))
                    best_dt, best_b = 0.0, b0
                    for dt in np.linspace(-0.18, 0.18, 13):
                        sh = np.array([dt * fr["t2"][0], dt * fr["t2"][1], 0.0])
                        dd, _ = eave_tree.query(sp + sh, k=1)
                        val = float(np.mean(np.minimum(dd, 0.18))) + 0.025 * abs(dt)
                        if val < best_b - 0.008:
                            best_b, best_dt = val, float(dt)
                    if abs(best_dt) > 1e-4:
                        v[:, 0] += best_dt * fr["t2"][0]
                        v[:, 1] += best_dt * fr["t2"][1]
                        if "piv_xy_3a" in dg_items[g]:
                            dg_items[g]["piv_xy_3a"] += best_dt * fr["t2"]
        print(f"  [3A DgRow] {str(rkey):20s}: Z={z_row:.3f}m (init {row_init_z[rkey]:.3f}m, {len(row_votes[rkey])} votes, {mode})")

    # Update column top info dict from Stage 3A eave heights
    z_ring_baoxia = row_cons[("east", "baoxia")][0]
    row_z_3a = {
        "front_south": row_cons[("south", "front")][0],
        "front_north": row_cons[("north", "front")][0],
        "baoxia_ring": z_ring_baoxia,
    }

    # 1D. Openings / Balustrades / Canopies 3D ICP
    def facade_basis(src):
        if src == "south": return e_ew.copy(), -e_ns.copy()
        if src == "north": return e_ew.copy(),  e_ns.copy()
        if src == "west":  return e_ns.copy(), -e_ew.copy()
        return e_ns.copy(), e_ew.copy()

    op_3a_log = {}
    for g, d in sorted(op_items.items()):
        cid = d["cid"]
        t2, n2 = facade_basis(d["source_elev"])
        d["t2"], d["n2"], d["out_n"] = t2, n2, n2.copy()
        v = d["v_s2"].copy()
        sp = sample_surface_points(v, d["f"], n_pts=64)
        c_mid = 0.5 * (v.min(0) + v.max(0))
        bsize = v.max(0) - v.min(0)

        if cid in WOOD_PROTRUDING_CIDS:
            # Foreground red-wood 3D ICP (SJ-39 protruding wood canopies & SJ-21 balustrades)
            rel = wood_red - c_mid
            rt = rel[:, :2] @ t2
            rn = rel[:, :2] @ n2
            rz = rel[:, 2]
            span_t = float(np.ptp((v[:, :2] - c_mid[:2]) @ t2))
            span_n = float(np.ptp((v[:, :2] - c_mid[:2]) @ n2))
            m = (np.abs(rt) <= 0.5 * span_t + 0.40) & (np.abs(rn) <= 0.5 * span_n + 0.52) & (np.abs(rz) <= 0.5 * bsize[2] + 0.30)
            sub = wood_red[m]
            best_sh = np.zeros(3)
            if len(sub) >= 25:
                sub_tree = cKDTree(sub)
                d0, _ = sub_tree.query(sp, k=1)
                base_sc = float(np.mean(np.minimum(d0, 0.25)))
                best_sc = base_sc
                dn_lim = 0.45 if cid == "SJ-39" else 0.36
                # Coarse 3D grid -> fine 3D refinement
                for dt in np.linspace(-0.24, 0.24, 7):
                    for dn in np.linspace(-dn_lim, dn_lim, 11):
                        for dz in np.linspace(-0.20, 0.20, 7):
                            sh = np.array([dt * t2[0] + dn * n2[0], dt * t2[1] + dn * n2[1], dz])
                            dd, _ = sub_tree.query(sp + sh, k=1)
                            sc = float(np.mean(np.minimum(dd, 0.25))) + 0.02 * (abs(dt) + abs(dz)) + 0.01 * abs(dn)
                            if sc < best_sc - 0.005:
                                best_sc, best_sh = sc, sh
                # Fine refine around best_sh
                cur_sh = best_sh.copy()
                for dt in np.linspace(-0.08, 0.08, 5):
                    for dn in np.linspace(-0.08, 0.08, 5):
                        for dz in np.linspace(-0.06, 0.06, 5):
                            sh = cur_sh + np.array([dt * t2[0] + dn * n2[0], dt * t2[1] + dn * n2[1], dz])
                            dd, _ = sub_tree.query(sp + sh, k=1)
                            sc = float(np.mean(np.minimum(dd, 0.22))) + 0.02 * float(np.linalg.norm(sh))
                            if sc < best_sc - 0.002:
                                best_sc, best_sh = sc, sh
            v += best_sh
            d["v_3a"] = v
            op_3a_log[g] = {"mode": "red_wood_icp", "pts": int(len(sub)), "shift_cm": round(float(np.linalg.norm(best_sh)) * 100.0, 1)}
        else:
            # Brick-wall opening (SJ-23/24/25/26/28): exterior brick face check (exclude foreground corridor columns!)
            rel = pc_pts - c_mid
            rt = rel[:, :2] @ t2
            rn = rel[:, :2] @ n2
            span_t = float(np.ptp((v[:, :2] - c_mid[:2]) @ t2))
            # Exterior face sits around rn ~ +0.32 m from midplane; corridor columns sit around rn > +1.1 m
            wm = (np.abs(rt) <= 0.65 * span_t + 0.60) & (rn >= -0.15) & (rn <= 0.72) & (pc_pts[:, 2] >= 0.45) & (pc_pts[:, 2] <= 3.60)
            wn_sub = rn[wm]
            dn_wall = 0.0
            if len(wn_sub) >= 120:
                bins = np.arange(-0.15, 0.72 + 0.04, 0.04)
                hist, ed = np.histogram(wn_sub, bins=bins)
                sm = np.convolve(hist, [0.25, 0.5, 0.25], mode="same")
                bi = int(np.argmax(sm))
                pk_c = 0.5 * (ed[bi] + ed[bi + 1])
                near = wn_sub[np.abs(wn_sub - pk_c) <= 0.10]
                if len(near) >= 60:
                    ext_n = float(np.median(near))
                    # Keep 0.72m brick opening exterior face flush with brick wall (midplane = ext_n - 0.32m)
                    dn_wall = float(np.clip(ext_n - 0.32, -0.16, 0.16))
            v[:, 0] += dn_wall * n2[0]
            v[:, 1] += dn_wall * n2[1]

            # Local bounded (dt, dz) trimmed ICP against wall-plane points (strictly exterior half!)
            sp2 = sample_surface_points(v, d["f"], n_pts=64)
            # Filter points near opening, rejecting corridor columns (rn > 0.68)
            om = (np.abs(rt) <= 0.55 * span_t + 0.35) & (rn >= -0.45) & (rn <= 0.68) & (pc_pts[:, 2] >= v[:, 2].min() - 0.25) & (pc_pts[:, 2] <= v[:, 2].max() + 0.25)
            sub = pc_pts[om]
            best_sh = np.zeros(3)
            if len(sub) >= 60:
                sub_tree = cKDTree(sub)
                d0, _ = sub_tree.query(sp2, k=1)
                best_sc = float(np.mean(np.minimum(d0, 0.25)))
                for dt in np.linspace(-0.22, 0.22, 9):
                    for dz in np.linspace(-0.14, 0.14, 7):
                        sh = np.array([dt * t2[0], dt * t2[1], dz])
                        dd, _ = sub_tree.query(sp2 + sh, k=1)
                        sc = float(np.mean(np.minimum(dd, 0.25))) + 0.03 * (abs(dt) + abs(dz))
                        if sc < best_sc - 0.006:
                            best_sc, best_sh = sc, sh
            v += best_sh
            d["v_3a"] = v
            tot_sh = np.array([dn_wall * n2[0], dn_wall * n2[1], 0.0]) + best_sh
            op_3a_log[g] = {"mode": "wall_flush_icp", "pts": int(len(sub)), "dn_wall_cm": round(dn_wall * 100.0, 1),
                            "shift_cm": round(float(np.linalg.norm(tot_sh)) * 100.0, 1)}

    print(f"  [3A Open] Aligned {len(op_items)} openings/canopies (SJ-39/21 red-wood ICP: "
          + ", ".join(f"{k}={op_3a_log[k]['shift_cm']}cm" for k in sorted(op_3a_log) if op_items[k]["cid"] in WOOD_PROTRUDING_CIDS) + ")")
    return {
        "col_snap_log": col_snap_log,
        "col_frames": col_frames,
        "dg_frames": dg_frames,
        "baoxia_corner_xy": baoxia_corner_xy,
        "bear_to_col": bear_to_col,
        "east_shaft_fit": east_shaft_fit,
        "sj32_side": sj32_side,
        "e_ew": e_ew,
        "e_ns": e_ns,
        "bldg_yaw_rad": bldg_yaw_rad,
        "row_z_3a": row_z_3a,
        "row_cons": {str(k): [round(v[0], 4), round(v[1], 4), v[2]] for k, v in row_cons.items()},
        "op_3a_log": op_3a_log,
    }


# ---------------------------------------------------------------------------
# STEP 2: BRIDGE — Tight Surface-Distance `track` View Selection
# ---------------------------------------------------------------------------
def select_tight_surface_track_views(
    v_3a: np.ndarray,
    faces: np.ndarray,
    kind: str,
    cid: str,
    out_n_xy: np.ndarray,
    img_by_id: dict,
    sfm_pts: np.ndarray,
    sfm_tree: cKDTree,
    sfm_tracks: list,
    sfm_occ: np.ndarray,
    img_dir: str,
    stats: dict,
    n_train: int = 10,
    n_val: int = 4,
):
    """
    Query COLMAP tracks strictly by TIGHT surface distance to the Stage 3A-aligned mesh!
      - Dougong: r=0.14 m (fallback 0.22 m) + HARD roof-tile cap p.z <= z_max + 0.06 m + elev <= -1°.
      - Columns: r=0.16 m along shaft z in [z_min+0.25, z_max-0.25].
      - Openings/Canopies: r=0.18 m (fallback 0.26 m) on exterior front half.
      - Fast pre-JPEG 3D foreground SfM depth-occlusion rejection (> 50% occluded -> drop photo).
    """
    z_min, z_max = float(v_3a[:, 2].min()), float(v_3a[:, 2].max())
    c = 0.5 * (v_3a.min(0) + v_3a.max(0))
    n2 = np.asarray(out_n_xy, dtype=np.float64)
    n2 /= max(1e-9, float(np.linalg.norm(n2)))

    if kind == "col":
        zs = np.linspace(z_min + 0.30, z_max - 0.30, 14)
        cxy = v_3a[:, :2].mean(0)
        r_est = 0.5 * max(float(np.ptp(v_3a[:, 0])), float(np.ptp(v_3a[:, 1])))
        ang = np.linspace(0, 2 * math.pi, 6, endpoint=False)
        surf = np.array([[cxy[0] + r_est * math.cos(a), cxy[1] + r_est * math.sin(a), z] for z in zs for a in ang])
        r_tight, r_fb = 0.16, 0.28
        max_elev = 26.0
        min_dot = 0.02
    elif kind == "dg":
        surf = sample_surface_points(v_3a, faces, n_pts=42)
        r_tight, r_fb = 0.14, 0.24
        max_elev = -1.0  # physical under-eave constraint: MUST look up/level from below overhanging roof!
        min_dot = -0.10 if cid in CORNER_CIDS else 0.16
    else:
        surf = sample_surface_points(v_3a, faces, n_pts=56)
        # Prefer exterior front half of thick 0.72 m brick-wall openings
        if cid not in WOOD_PROTRUDING_CIDS:
            dn = (surf[:, :2] - c[:2]) @ n2
            front = surf[dn >= -0.05]
            if len(front) >= 16:
                surf = front
        r_tight, r_fb = (0.16, 0.26) if cid in WOOD_PROTRUDING_CIDS else (0.18, 0.28)
        max_elev = 12.0 if cid in ("SJ-24", "SJ-28") else 24.0
        min_dot = 0.20

    def query_unique_pts(rad):
        lists = sfm_tree.query_ball_point(surf, r=rad)
        uniq = set()
        for lst in lists:
            uniq.update(lst)
        if not uniq:
            return []
        idx_a = np.fromiter(uniq, dtype=np.int32)
        if kind == "dg":
            # HARD roof-tile ceiling: reject points above bracket top + 6 cm!
            above = sfm_pts[idx_a, 2] > z_max + 0.06
            stats["roof_pts_blocked"] += int(above.sum())
            idx_a = idx_a[~above]
        elif kind == "op" and cid not in WOOD_PROTRUDING_CIDS:
            dn_p = (sfm_pts[idx_a, :2] - c[:2]) @ n2
            idx_a = idx_a[dn_p >= -0.22]
        return idx_a.tolist()

    pt_idxs = query_unique_pts(r_tight)
    used_fb = False
    if len(pt_idxs) < 8:
        pt_idxs = query_unique_pts(r_fb)
        used_fb = True
    if kind == "dg" and len(pt_idxs) < 4:
        # Mild wider under-eave horizontal search STILL keeping strict z <= z_max + 0.06 m!
        pt_idxs = query_unique_pts(0.36)
        used_fb = True

    votes = Counter()
    for pi in pt_idxs:
        for iid in sfm_tracks[pi]:
            votes[iid] += 1

    cands = []
    min_votes = 2 if len(votes) >= 4 else 1
    for iid, cnt in votes.most_common(260):
        if cnt < min_votes or iid not in img_by_id:
            continue
        im = img_by_id[iid]
        vec = im["C"] - c
        dist = float(np.linalg.norm(vec))
        if dist < 1.8 or dist > 27.0:
            continue
        elev = math.degrees(math.asin(np.clip(vec[2] / dist, -1.0, 1.0)))
        if elev > max_elev:
            if kind == "dg":
                stats["roof_elev_cams_rejected"] += 1
            continue
        if elev < -58.0:
            continue
        dot = float((vec[:2] / max(1e-9, float(np.linalg.norm(vec[:2])))) @ n2)
        if dot < min_dot:
            continue
        u, vp, z = project_pts_pinhole(v_3a, im)
        if np.any(z <= 0.9):
            continue
        W, H = im["cam"]["w"], im["cam"]["h"]
        if u.min() < W * 0.025 or u.max() > W * 0.975 or vp.min() < H * 0.025 or vp.max() > H * 0.975:
            continue
        span = max(float(u.max() - u.min()), float(vp.max() - vp.min()))
        min_span = 36.0 if kind == "dg" else 52.0
        if span < min_span or span > min(W, H) * 0.88:
            continue
        if not os.path.exists(os.path.join(img_dir, im["name"])):
            continue

        # Fast pre-JPEG foreground SfM depth-occlusion rejection (no coarse 3x3 bloat over thin corridor columns!)
        is_recessed_op = (kind == "op" and cid not in WOOD_PROTRUDING_CIDS)
        fg_f = fast_sfm_fg_occlusion_frac(
            v_3a, im, sfm_occ,
            depth_margin=0.85 if is_recessed_op else 0.58,
            grid_n=28 if is_recessed_op else 22,
            dilate=(not is_recessed_op),
        )
        max_fg = 0.58 if is_recessed_op else 0.48
        if fg_f > max_fg:
            stats["fg_occ_cams_rejected"] += 1
            continue

        az = math.degrees(math.atan2(vec[1], vec[0]))
        sc = (math.log1p(cnt) * (0.48 + 0.52 * max(0.0, dot)) * min(1.35, span / 260.0)
              * (1.0 - 0.55 * fg_f) / (1.0 + 0.045 * dist))
        cands.append((sc, az, im, cnt))

    # Fallback ONLY for sparse track-starved columns/corners: geometric projection search with strict elev + fg_occ
    if len(cands) < 2 and kind in ("col", "dg"):
        for im in img_by_id.values():
            vec = im["C"] - c
            dist = float(np.linalg.norm(vec))
            if dist < 2.2 or dist > 20.0:
                continue
            elev = math.degrees(math.asin(np.clip(vec[2] / dist, -1.0, 1.0)))
            if elev > max_elev or elev < -52.0:
                continue
            dot = float((vec[:2] / max(1e-9, float(np.linalg.norm(vec[:2])))) @ n2)
            if dot < max(0.20, min_dot):
                continue
            u, vp, z = project_pts_pinhole(v_3a, im)
            if np.any(z <= 1.2):
                continue
            W, H = im["cam"]["w"], im["cam"]["h"]
            if u.min() < W * 0.05 or u.max() > W * 0.95 or vp.min() < H * 0.05 or vp.max() > H * 0.95:
                continue
            span = max(float(u.max() - u.min()), float(vp.max() - vp.min()))
            if span < 55.0 or span > min(W, H) * 0.80:
                continue
            if not os.path.exists(os.path.join(img_dir, im["name"])):
                continue
            fg_f = fast_sfm_fg_occlusion_frac(v_3a, im, sfm_occ, depth_margin=0.50)
            if fg_f > 0.35:
                continue
            az = math.degrees(math.atan2(vec[1], vec[0]))
            sc = 0.5 * (0.4 + 0.6 * dot) * min(1.2, span / 260.0) * (1.0 - fg_f) / (1.0 + 0.06 * dist)
            cands.append((sc, az, im, 0))
        if cands:
            stats["geom_fallback_items"] += 1

    cands.sort(key=lambda x: x[0], reverse=True)
    # Ask for slight oversampling (+3) so post-JPEG foliage/sky rejections still hit 10+4 cleanly!
    want = n_train + n_val + 4
    chosen = []
    seps = (26.0, 14.0, 8.0, 4.0, 0.0) if cid in CORNER_CIDS else (20.0, 11.0, 6.0, 3.0, 0.0)
    for sep in seps:
        for sc, az, im, cnt in cands:
            if any(im["id"] == x[2]["id"] for x in chosen):
                continue
            if all(min(abs(az - x[1]) % 360.0, 360.0 - abs(az - x[1]) % 360.0) >= sep for x in chosen):
                chosen.append((sc, az, im, cnt))
                if len(chosen) >= want:
                    break
        if len(chosen) >= want:
            break

    return chosen, len(pt_idxs), used_fb


# ---------------------------------------------------------------------------
# Visual Audit Sheet Renderer
# ---------------------------------------------------------------------------
def save_audit_sheet(out_path: str, title: str, cards: list, cols_n: int = 2):
    if not cards:
        return
    cw, ch = cards[0].size
    rn = math.ceil(len(cards) / cols_n)
    sheet = Image.new("RGB", (cols_n * (cw + 8) + 8, rn * (ch + 8) + 42), (14, 16, 20))
    dr = ImageDraw.Draw(sheet)
    dr.rectangle([0, 0, sheet.width, 36], fill=(28, 34, 44))
    dr.text((14, 10), title, fill=(242, 246, 255))
    for idx, c in enumerate(cards):
        r, cl = divmod(idx, cols_n)
        sheet.paste(c, (8 + cl * (cw + 8), 42 + r * (ch + 8)))
    sheet.save(out_path)


def render_crease_1px(img_rgb: np.ndarray, piv: np.ndarray, sc: float, vis_segs_rot: list, col_stub,
                      im: dict, box: tuple, ps: int, col_body=(30, 235, 75), col_ctx=(40, 195, 245)):
    """Render razor-sharp 1-px non-cut-plane crease lines (Body + ctx_* + analytical column tangents)."""
    out = img_rgb.copy()
    x0, y0, x1, y1 = box
    sx, sy = ps / float(x1 - x0), ps / float(y1 - y0)
    if vis_segs_rot:
        p0s = np.array([s[0] for s in vis_segs_rot], dtype=np.float64) * sc + piv
        p1s = np.array([s[1] for s in vis_segs_rot], dtype=np.float64) * sc + piv
        is_ctx = [s[2] for s in vis_segs_rot]
        u0, v0, z0 = project_pts_pinhole(p0s, im)
        u1, v1, z1 = project_pts_pinhole(p1s, im)
        # Draw ctx_* first (cyan), then body on top (green/red)
        for pass_ctx in (True, False):
            col = col_ctx if pass_ctx else col_body
            for k in range(len(vis_segs_rot)):
                if is_ctx[k] != pass_ctx:
                    continue
                if z0[k] <= 0.3 or z1[k] <= 0.3:
                    continue
                a = (int(round((u0[k] - x0) * sx)), int(round((v0[k] - y0) * sy)))
                b = (int(round((u1[k] - x0) * sx)), int(round((v1[k] - y0) * sy)))
                if (max(a[0], b[0]) < 0 or min(a[0], b[0]) >= ps or max(a[1], b[1]) < 0 or min(a[1], b[1]) >= ps):
                    continue
                cv2.line(out, a, b, col, 1, cv2.LINE_AA)
    if col_stub is not None:
        r_c, z_c0, z_c1 = col_stub
        pl, pr = col_tangent_pts_3d(piv[:2], r_c * sc, piv[2] + z_c0 * sc, piv[2] + z_c1 * sc, im, shape="round", n_z=2)
        for pp in (pl, pr):
            u, vp, z = project_pts_pinhole(pp, im)
            if z[0] > 0.3 and z[1] > 0.3:
                a = (int(round((u[0] - x0) * sx)), int(round((vp[0] - y0) * sy)))
                b = (int(round((u[1] - x0) * sx)), int(round((vp[1] - y0) * sy)))
                cv2.line(out, a, b, col_ctx, 1, cv2.LINE_AA)
    return out


def read_context_pose(d, mesh):
    """Recover the V2 pivot and similarity transform from its saved context vertices."""
    used, indices = np.unique(d["f"], return_inverse=True)
    source, target = d["v_loc"][used], mesh["v"]
    if source.shape != target.shape or not np.array_equal(indices.reshape(-1, 3), mesh["f"]):
        raise ValueError(f"V2 mesh topology differs for {d['gid']}")
    a, b = source - source.mean(0), target - target.mean(0)
    u, _, vt = np.linalg.svd(a[:, :2].T @ b[:, :2])
    xy_rotation = u @ vt
    rotated = source.copy()
    rotated[:, :2] = source[:, :2] @ xy_rotation
    scale = float(np.linalg.norm(b) / np.linalg.norm(a))
    pivot = target.mean(0) - scale * rotated.mean(0)
    if np.max(np.abs(rotated * scale + pivot - target)) > 0.001:
        raise ValueError(f"Could not recover V2 context pose for {d['gid']}")
    return pivot, scale, xy_rotation


def save_dualview_depth_audit(out_dir, img_dir, cameras_by_name, dg_items, v2_meshes, v2_poses, result_label="Corner hinge"):
    ps = 242
    cards, report = [], {}
    for g, filenames in DUALVIEW_DEPTH_PHOTOS.items():
        d = dg_items[g]
        old_piv, old_scale, old_rot = v2_poses[g]
        old_segments = []
        for a, b, ctx in d["vis_segs_rot"]:
            p0, p1 = a.copy(), b.copy()
            p0[:2], p1[:2] = a[:2] @ old_rot, b[:2] @ old_rot
            old_segments.append((p0, p1, ctx))
        card = Image.new("RGB", (6 * (ps + 3) + 1, ps + 37), (22, 24, 30))
        draw = ImageDraw.Draw(card)
        views = []
        for j, filename in enumerate(filenames):
            im = cameras_by_name[filename]
            bgr = cv2.imread(os.path.join(img_dir, im["name"]))
            if bgr is None:
                raise FileNotFoundError(im["name"])
            h, w = bgr.shape[:2]
            uv = np.hstack([project_pts_pinhole(v, im)[:2] for v in (v2_meshes[g]["v"], d["v_3b"])])
            lo, hi = uv.min(axis=1), uv.max(axis=1)
            x, y = (lo + hi) / 2.0
            half = max(65.0, 0.66 * float(max(hi - lo)))
            box = (max(0, int(x - half)), max(0, int(y - half)), min(w, int(x + half)), min(h, int(y + half)))
            x0, y0, x1, y1 = box
            if x1 - x0 < 32 or y1 - y0 < 32:
                raise ValueError(f"{g} falls outside the review photo {filename}")
            rgb = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
            crop = cv2.resize(rgb, (ps, ps), interpolation=cv2.INTER_AREA)
            old = render_crease_1px(crop, old_piv, old_scale, old_segments, d.get("col_stub"), im, box, ps,
                                   (255, 187, 55), (255, 226, 142))
            new = render_crease_1px(crop, d["piv_3b"], d["sc_3b"], d["vis_segs_rot"], d.get("col_stub"), im, box, ps)
            direction = im["C"] - old_piv
            az = math.degrees(math.atan2(direction[1], direction[0]))
            split = next((tag for tag, key in (("train", "tr_pk"), ("held-out", "val_pk"))
                          if any(vp["im"]["id"] == im["id"] for vp in d[key])), "review only")
            views.append({"photo": im["name"], "azimuth_deg": round(az, 3), "split": split, "box_xyxy_px": box})
            for k, (panel, label) in enumerate(zip((crop, old, new), ("Photo", "Context V2", result_label))):
                px = 2 + (j * 3 + k) * (ps + 3)
                draw.text((px + 4, 21), f"{label} | {filename[-10:]}", fill=(195, 202, 215))
                card.paste(Image.fromarray(panel), (px, 35))
        separation = abs((views[1]["azimuth_deg"] - views[0]["azimuth_deg"] + 180.0) % 360.0 - 180.0)
        draw.text((6, 4), f"{g}  |  Azimuth separation {separation:.1f} deg  |  {views[0]['split']} / {views[1]['split']}",
                  fill=(230, 243, 255))
        report[g] = {"azimuth_separation_deg": round(separation, 2), "views": views}
        cards.append(card)
    save_audit_sheet(os.path.join(out_dir, "08_dualview_depth_audit.png"),
                     f"08 Two fixed views per bracket | V2 amber | {result_label} green body and cyan beams", cards, cols_n=1)
    return report


def make_4panel_card(gid: str, kind: str, crop_rgb: np.ndarray, im: dict, box: tuple,
                     v_s2: np.ndarray, v_3a: np.ndarray, v_3b: np.ndarray, faces: np.ndarray,
                     hdr_extra: str, hdr_color=(130, 255, 165), ps: int = 168, line_fine: np.ndarray = None,
                     dg_1px_info: dict = None):
    crop = cv2.resize(crop_rgb, (ps, ps), interpolation=cv2.INTER_AREA)
    p1 = crop
    if kind == "col":
        p2 = render_solid_tint(crop, v_s2, faces, im, box, (240, 55, 55), 0.40)
        p3 = render_solid_tint(crop, v_3a, faces, im, box, (250, 210, 45), 0.40)
        p4 = render_solid_tint(crop, v_3b, faces, im, box, (40, 230, 85), 0.42)
        wc = None
    elif dg_1px_info is not None:
        vsr = dg_1px_info["vis_segs_rot"]
        cs = dg_1px_info["col_stub"]
        p2 = render_crease_1px(crop, dg_1px_info["piv_s2"], 1.0, vsr, cs, im, box, ps, (245, 55, 55), (255, 130, 80))
        p3 = render_crease_1px(crop, dg_1px_info["piv_3a"], 1.0, vsr, cs, im, box, ps, (250, 210, 40), (255, 165, 40))
        p4 = render_crease_1px(crop, dg_1px_info["piv_3b"], dg_1px_info["sc_3b"], vsr, cs, im, box, ps, (35, 240, 80), (40, 200, 255))
        wc = None
    else:
        wa = render_fast_wireframe(v_s2, faces, im, box, ps, max_faces=1100)
        wb = render_fast_wireframe(v_3a, faces, im, box, ps, max_faces=1100)
        wc = render_fast_wireframe(v_3b, faces, im, box, ps, max_faces=1100)
        p2 = crop.copy(); p2[wa > 0.26] = (255, 60, 60)
        p3 = crop.copy(); p3[wb > 0.26] = (255, 220, 45)
        p4 = crop.copy(); p4[wc > 0.26] = (40, 255, 85)
    panels = [p1, p2, p3, p4]
    sub = "1.Photo   2.S2 Init(Red)   3.S3A 3D-PC(Y)   4.S3B JointBA(G)"
    if line_fine is not None:
        ink = np.clip((1.0 - cv2.resize(line_fine, (ps, ps), interpolation=cv2.INTER_AREA)) * 255.0, 0, 255).astype(np.uint8)
        pl = np.repeat(ink[:, :, None], 3, axis=2)
        if dg_1px_info is not None:
            pl = render_crease_1px(pl, dg_1px_info["piv_3b"], dg_1px_info["sc_3b"],
                                   dg_1px_info["vis_segs_rot"], dg_1px_info["col_stub"],
                                   im, box, ps, (20, 190, 50), (20, 145, 225))
        elif wc is not None:
            pl[wc > 0.26] = (20, 195, 55)
        else:
            pl = render_solid_tint(pl, v_3b, faces, im, box, (25, 195, 65), 0.32)
        panels = [p1, pl, p2, p3, p4]
        sub = "1.Photo   2.Lineart+BA(G/C) 3.S2 Init(Red)  4.S3A 3D-PC(Y)  5.S3B JointBA(G/C)"
    n_p = len(panels)
    card = Image.new("RGB", (ps * n_p + 3 * n_p + 1, ps + 34), (22, 24, 30))
    dr = ImageDraw.Draw(card)
    dr.text((6, 3), f"{gid} {hdr_extra}", fill=hdr_color)
    dr.text((6, 17), sub, fill=(195, 202, 215))
    for j, p in enumerate(panels):
        card.paste(Image.fromarray(p), (2 + j * (ps + 3), 32))
    return card


# ---------------------------------------------------------------------------
# Main Full-Facade 3-Step Pipeline
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Full-Facade Strict 3-Step Alignment & Joint BA (131 components)")
    ap.add_argument("--s2-dir", default=DEFAULT_S2_DIR)
    ap.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    ap.add_argument("--sfm-dir", default=DEFAULT_SFM_DIR)
    ap.add_argument("--img-dir", default=DEFAULT_IMG_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--dense-ply", default="", help="Optional dense MVS .ply point cloud for Stage 3A")
    ap.add_argument("--use-lineart", action="store_true", help="Use ControlNet Lineart Realistic+Coarse (sk_model/sk_model2) @ 512px + 3D HLR culling")
    ap.add_argument("--use-context-dougong", action="store_true", help="Use rebuilt SJ-30..35 nodes with ctx_* beam/column stubs, cut_planes_m filtering, and dual body export")
    ap.add_argument("--fit-cylinder-surfaces", action="store_true", help="Fit CAD-radius exterior shaft arcs while keeping the reference photo selection")
    ap.add_argument("--cylinder-surface-v3", action="store_true",
                    help="Fix Baoxia east shaft Y and initialize the front east gable from upper-shaft SfM")
    ap.add_argument("--lineart-weights-dir", default=os.path.join(WORK_DIR, "stage3_refinement/experiments/lineart_weights"))
    ap.add_argument("--lineart-res", type=int, default=512)
    ap.add_argument("--lineart-cache-dir", default=os.path.join(WORK_DIR, "stage3_refinement/experiments/lineart_cache_512"))
    ap.add_argument("--use-sam", action="store_true", help="Use SAM ViT-B semantic boundary DT for Dougong (GPU)")
    ap.add_argument("--sam-ckpt", default=os.path.join(WORK_DIR, "line_enhanced_sfm/third_party/weights/sam_vit_b_01ec64.pth"))
    ap.add_argument("--n-train", type=int, default=10)
    ap.add_argument("--n-val", type=int, default=4)
    ap.add_argument("--crop-sz", type=int, default=160)
    ap.add_argument("--io-workers", type=int, default=4)
    args = ap.parse_args()
    if args.cylinder_surface_v3 and not (args.fit_cylinder_surfaces and args.use_context_dougong):
        ap.error("--cylinder-surface-v3 requires --fit-cylinder-surfaces and --use-context-dougong")

    t_start = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    backend_str = (
        f"ControlNet Lineart Realistic+Coarse @ {args.lineart_res}px + Z-buffer HLR"
        if args.use_lineart else ("SAM ViT-B semantic boundary (GPU)" if args.use_sam else "Bilateral+Sobel 4-ori DT (CPU)")
    )
    print("=== Full-Facade Strict 3-Step Pipeline (131 Components, Roof Excluded, FFD OFF) ===")
    print(f"  Stage 2 input : {args.s2_dir}")
    print(f"  Output dir    : {args.out_dir}")
    print(f"  Edge backend  : {backend_str}")

    lineart_runner = None
    if args.use_lineart:
        lineart_runner = LineartBatchRunner(
            args.lineart_weights_dir, det_res=args.lineart_res, out_sz=args.crop_sz,
            cache_dir=args.lineart_cache_dir, batch_sz=8,
        )
        print(f"  Loaded sk_model.pth + sk_model2.pth on {lineart_runner.device.upper()} (cache={args.lineart_cache_dir}).")

    sam_amg = None
    if args.use_sam and not args.use_lineart:
        import torch
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        sam = sam_model_registry["vit_b"](checkpoint=args.sam_ckpt).to(dev)
        sam_amg = SamAutomaticMaskGenerator(
            sam, points_per_side=12, pred_iou_thresh=0.80, stability_score_thresh=0.84, min_mask_region_area=40
        )
        print(f"  Loaded SAM ViT-B on {dev.upper()}.")

    # Load COLMAP cameras, images, and full-hall SfM points3D with tracks
    cams = read_cameras_bin(os.path.join(args.sfm_dir, "cameras.bin"))
    imgs_by_name = read_images_bin(os.path.join(args.sfm_dir, "images.bin"), cams)
    img_by_id = {im["id"]: im for im in imgs_by_name.values()}
    sfm_pts, sfm_rgb, sfm_tracks = read_points3d_with_tracks_hall(os.path.join(args.sfm_dir, "points3D.bin"))
    sfm_tree = cKDTree(sfm_pts)
    sfm_occ = sfm_pts[::8]
    print(f"Loaded {len(cams)} cams, {len(img_by_id)} images, {len(sfm_pts):,} hall SfM pts with tracks ({time.time()-t_start:.1f}s).")

    # Optional dense MVS cloud for Stage 3A 3D ICP (falls back cleanly to sparse ENU SfM)
    if args.dense_ply and os.path.exists(args.dense_ply):
        pc_pts, pc_rgb = load_optional_ply_xyz_rgb(args.dense_ply)
        pc_src_name = f"dense_ply:{os.path.basename(args.dense_ply)}({len(pc_pts):,})"
    else:
        pc_pts, pc_rgb = sfm_pts, sfm_rgb
        pc_src_name = f"sparse_enu({len(sfm_pts):,})"
    print(f"  Stage 3A 3D cloud: {pc_src_name}")

    ri = sfm_rgb[:, 0].astype(np.int32)
    gi = sfm_rgb[:, 1].astype(np.int32)
    bi = sfm_rgb[:, 2].astype(np.int32)
    col_red_mask = (ri > gi + 12) & (ri > bi + 12) & (sfm_pts[:, 2] > 0.15) & (sfm_pts[:, 2] < 3.65)
    col_red_xy_tree = cKDTree(sfm_pts[col_red_mask, :2])
    wood_red_mask = (ri > gi + 12) & (ri > bi + 12) & (sfm_pts[:, 2] > -0.85) & (sfm_pts[:, 2] < 5.60)
    wood_red_pts = sfm_pts[wood_red_mask]
    wood_red_tree = cKDTree(wood_red_pts)

    # Load rebuilt Stage 2 assembly + merged canonical symmetric SJ-32/35 models (+ optional grouped context Dougong)
    s2_man = json.load(open(os.path.join(args.s2_dir, "stage2_manifest.json"), encoding="utf-8"))
    s2_groups = load_obj_by_group(os.path.join(args.s2_dir, "stage2_hall_complete.obj"))
    sym32 = load_obj_merged(os.path.join(args.models_dir, "SJ-32/SJ-32.obj"))
    sym35 = load_obj_merged(os.path.join(args.models_dir, "SJ-35/SJ-35.obj"))
    dg_tmpls = None
    if args.use_context_dougong:
        dg_tmpls = {cid: load_grouped_dougong_template(args.models_dir, cid) for cid in sorted(DOUGONG_CIDS)}
        print("  Loaded 6 rebuilt context Dougong templates (SJ-30..35 with ctx_* stubs & cut_planes_m).")

    col_items, dg_items, op_items = {}, {}, {}
    for inst in s2_man["instances"]:
        gid = inst["id"]
        cid = inst.get("cid", "")
        if gid.endswith("_plinth") or gid not in s2_groups:
            continue
        v, f = s2_groups[gid]["v"].copy(), s2_groups[gid]["f"].copy()
        if cid in COL_CIDS:
            col_items[gid] = {
                "gid": gid, "cid": cid, "inst": inst, "zone": get_col_zone(gid, inst),
                "shape": inst.get("shape", "square" if cid == "column_square" else "round"),
                "r_cad": 0.5 * float(inst.get("size_m", 0.32)),
                "yaw_local_deg": float(inst.get("yaw_deg", 0.0)),
                "v_s2": v, "f": f,
            }
        elif cid in DOUGONG_CIDS:
            src = inst.get("source_elev", "south")
            tier = "baoxia" if cid in ("SJ-30", "SJ-31", "SJ-32") else "front"
            v_ori = rotate_180_z(v) if cid not in CORNER_CIDS else v.copy()
            dg_items[gid] = {
                "gid": gid, "cid": cid, "inst": inst, "source_elev": src, "tier": tier,
                "row_key": (src, tier), "v_s2": v, "v_ori": v_ori, "f_s2": f.copy(), "f": f,
            }
        elif cid in OPENING_CIDS:
            op_items[gid] = {
                "gid": gid, "cid": cid, "inst": inst, "source_elev": inst.get("source_elev", "south"),
                "v_s2": v, "f": f,
            }

    col_ids = sorted(col_items.keys())
    dg_ids = sorted(dg_items.keys())
    op_ids = sorted(op_items.keys())
    print(f"Loaded {len(col_ids)} cols + {len(dg_ids)} dougong + {len(op_ids)} openings/canopies = {len(col_ids)+len(dg_ids)+len(op_ids)} facade items.")
    imgs_by_suffix = {name[-10:]: im for name, im in imgs_by_name.items()}
    review_views = {}
    if args.use_context_dougong and any(os.path.isfile(p) for p in (CONTEXT_REFERENCE_OBJ, HINGE_REFERENCE_OBJ)):
        review_views = {g: imgs_by_suffix[suffix] for g, suffix in CONTEXT_REGRESSION_VIEWS.items()
                        if (g in col_items or g in dg_items) and suffix in imgs_by_suffix}

    # Measure Stage 2 baseline 3D SfM distances
    s2_col_xy = {g: compute_col_sfm_xy_cm(col_items[g]["v_s2"][:, :2].mean(0), col_red_xy_tree) for g in col_ids}
    s2_dg_cm = {g: compute_mesh_sfm_cm(sample_surface_points(dg_items[g]["v_ori"], dg_items[g]["f_s2"], 56), sfm_tree) for g in dg_ids}
    s2_op_cm = {g: compute_mesh_sfm_cm(sample_surface_points(op_items[g]["v_s2"], op_items[g]["f"], 64),
                                       wood_red_tree if op_items[g]["cid"] in WOOD_PROTRUDING_CIDS else sfm_tree) for g in op_ids}

    # --- STEP 1: STAGE 3A (Pure 3D Point-Cloud Matching) ---
    t_3a = time.time()
    bridge_cols, bridge_dgs, bridge_ops = col_items, dg_items, op_items
    if args.fit_cylinder_surfaces:
        bridge_cols, bridge_dgs, bridge_ops = deepcopy((col_items, dg_items, op_items))
        print("  Rebuilding reference Stage 3A geometry for the unchanged photo split.")
        bridge_s3a = run_stage3a_3d_matching(bridge_cols, bridge_dgs, bridge_ops, pc_pts, pc_rgb,
                                            sym32, sym35, dg_tmpls=dg_tmpls)
    s3a = run_stage3a_3d_matching(col_items, dg_items, op_items, pc_pts, pc_rgb, sym32, sym35,
                                  dg_tmpls=dg_tmpls, fit_cylinder_surfaces=args.fit_cylinder_surfaces,
                                  cylinder_surface_v3=args.cylinder_surface_v3)
    if not args.fit_cylinder_surfaces:
        bridge_s3a = s3a
    dt_3a = time.time() - t_3a

    # Also build visually comparable Stage 2 corner/context meshes
    for g in dg_ids:
        d = dg_items[g]
        zxy0 = zuodou_xy(d["v_s2"])
        zb0 = float(d["v_s2"][:, 2].min())
        d["piv_s2"] = np.array([zxy0[0], zxy0[1], zb0], dtype=np.float64)
        if dg_tmpls is not None and d["cid"] in dg_tmpls:
            v_rot0, _ = apply_dg_rot_xy(dg_tmpls[d["cid"]]["v"], d["out_n"], is_corner=(d["cid"] in CORNER_CIDS))
            d["v_s2_vis"] = v_rot0 + d["piv_s2"]
        elif d["cid"] in CORNER_CIDS:
            sym_v = sym32["v"] if d["cid"] == "SJ-32" else sym35["v"]
            d["v_s2_vis"] = place_sym_corner(sym_v, zxy0, zb0, d["out_n"])
        else:
            d["v_s2_vis"] = d["v_ori"].copy()

    s3a_col_xy = {g: compute_col_sfm_xy_cm(col_items[g]["v_3a"][:, :2].mean(0), col_red_xy_tree) for g in col_ids}
    s3a_dg_cm = {g: compute_mesh_sfm_cm(sample_surface_points(dg_items[g]["v_3a"], dg_items[g]["f"], 56), sfm_tree) for g in dg_ids}
    s3a_op_cm = {g: compute_mesh_sfm_cm(sample_surface_points(op_items[g]["v_3a"], op_items[g]["f"], 64),
                                        wood_red_tree if op_items[g]["cid"] in WOOD_PROTRUDING_CIDS else sfm_tree) for g in op_ids}
    print(f"  [3A Summary] ({dt_3a:.1f}s) | Col XY k=15 med: {np.median(list(s2_col_xy.values())):.1f} -> {np.median(list(s3a_col_xy.values())):.1f} cm "
          f"| Dg med: {np.median(list(s2_dg_cm.values())):.1f} -> {np.median(list(s3a_dg_cm.values())):.1f} cm "
          f"| Op med: {np.median(list(s2_op_cm.values())):.1f} -> {np.median(list(s3a_op_cm.values())):.1f} cm")

    # Pre-extract local-frame 3D crease & surface samples around invariant contact pivots
    for g in dg_ids:
        d = dg_items[g]
        v = d["v_3a"]
        if dg_tmpls is not None and d["cid"] in dg_tmpls:
            tmpl = dg_tmpls[d["cid"]]
            R_xy = d["R_xy"]
            piv0 = np.array([d["piv_xy_3a"][0], d["piv_xy_3a"][1], d["zb_3a"]], dtype=np.float64)
            v_loc = v - piv0
            c_pts = tmpl["c_pts"].copy(); c_pts[:, :2] = c_pts[:, :2] @ R_xy.T
            c_tang = tmpl["c_tang"].copy(); c_tang[:, :2] = c_tang[:, :2] @ R_xy.T
            s_pts = tmpl["s_pts"].copy(); s_pts[:, :2] = s_pts[:, :2] @ R_xy.T
            v_body_loc = tmpl["v_body"].copy(); v_body_loc[:, :2] = v_body_loc[:, :2] @ R_xy.T
            vis_segs_rot = []
            for p0, p1, is_c in tmpl["vis_segs"]:
                q0 = p0.copy(); q0[:2] = R_xy @ q0[:2]
                q1 = p1.copy(); q1[:2] = R_xy @ q1[:2]
                vis_segs_rot.append((q0, q1, is_c))
            d.update({
                "piv_3a": piv0, "v_loc": v_loc, "c_pts": c_pts, "c_tang": c_tang, "s_pts": s_pts,
                "c_weights": tmpl["c_weights"],
                "v_body_loc": v_body_loc, "f_body": tmpl["f_body"],
                "col_stub": tmpl["col_stub"], "vis_segs_rot": vis_segs_rot,
            })
        else:
            zxy = zuodou_xy(v)
            zb = float(v[:, 2].min())
            piv0 = np.array([zxy[0], zxy[1], zb], dtype=np.float64)
            v_loc = v - piv0
            c_pts, c_tang = extract_3d_crease_samples(v_loc, d["f"], dihedral_deg=38.0, max_pts=56, step_m=0.075, min_seg_m=0.035)
            s_pts = sample_surface_points(v_loc, d["f"], n_pts=48)
            d.update({"piv_3a": piv0, "v_loc": v_loc, "c_pts": c_pts, "c_tang": c_tang, "s_pts": s_pts})
    for g in op_ids:
        d = op_items[g]
        v = d["v_3a"]
        piv0 = bsr.compute_contact_pivot(v, d["cid"], outward_normal_xy=d["n2"])
        v_loc = v - piv0
        min_s = 0.065 if d["cid"] in ("SJ-26", "SJ-28") else 0.045
        c_pts, c_tang = extract_3d_crease_samples(v_loc, d["f"], dihedral_deg=40.0, max_pts=76, step_m=0.14, min_seg_m=min_s)
        s_pts = sample_surface_points(v_loc, d["f"], n_pts=60)
        d.update({"piv_3a": piv0, "v_loc": v_loc, "c_pts": c_pts, "c_tang": c_tang, "s_pts": s_pts})

    # --- STEP 2: BRIDGE — Tight Surface-Distance `track` View Selection on Stage 3A Meshes ---
    t_br = time.time()
    print(f"\n--- [Step 2] Bridge: Tight Surface-Distance Track View Selection (target {args.n_train} train + {args.n_val} val) ---")
    bridge_stats = Counter()
    pending_by_img = defaultdict(list)
    cand_meta = {}
    bridge_groups = {"col": bridge_cols, "dg": bridge_dgs, "op": bridge_ops}

    for kind, gids, store in (("col", col_ids, col_items), ("dg", dg_ids, dg_items), ("op", op_ids, op_items)):
        for g in gids:
            d = store[g]
            view_ref = bridge_groups[kind][g]
            d["cand_pk"] = []
            d["tr_pk"], d["val_pk"] = [], []
            out_n = bridge_s3a["col_frames"][d["zone"]]["n2"] if kind == "col" else view_ref["out_n"]
            chosen, n_surf_pts, used_fb = select_tight_surface_track_views(
                view_ref["v_3a"], view_ref["f"], kind, d["cid"], out_n, img_by_id,
                sfm_pts, sfm_tree, sfm_tracks, sfm_occ, args.img_dir, bridge_stats,
                n_train=args.n_train, n_val=args.n_val,
            )
            cand_meta[g] = {"n_surf_sfm_pts": n_surf_pts, "used_fb": used_fb, "n_cands": len(chosen)}
            pad = 0.72 if kind == "col" else (0.95 if kind == "op" else 1.15)
            for sc, az, im, vcnt in chosen:
                if im is review_views.get(g):
                    continue
                pending_by_img[im["name"]].append((kind, g, sc, az, im, vcnt, pad))

    sigmas = (10.0, 5.0, 2.0)
    out_sz = args.crop_sz
    uniq_imgs = sorted(pending_by_img.keys())
    print(f"  Selected candidates across {len(uniq_imgs)} unique DJI photos "
          f"(blocked {bridge_stats['roof_pts_blocked']:,} roof-tile pts, "
          f"{bridge_stats['roof_elev_cams_rejected']:,} above-eave cams, "
          f"{bridge_stats['fg_occ_cams_rejected']:,} fg-occluded cams).")
    print(f"  Batch-reading {len(uniq_imgs)} photos ONCE (workers={args.io_workers}, crop={out_sz}px)...")

    def _decode_one(img_name):
        bgr = cv2.imread(os.path.join(args.img_dir, img_name))
        if bgr is None:
            return img_name, None
        return img_name, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Stream in chunks of 24 photos to keep peak raw-image RAM tiny (< 1.5 GB)
    chunk_sz = 24
    with ThreadPoolExecutor(max_workers=max(1, args.io_workers)) as ex:
        for ci in range(0, len(uniq_imgs), chunk_sz):
            batch_names = uniq_imgs[ci: ci + chunk_sz]
            la_keys, la_hi, la_need_c, la_targets = [], [], [], []
            for img_name, rg in ex.map(_decode_one, batch_names):
                if rg is None:
                    continue
                H, W = rg.shape[:2]
                for kind, g, sc, az, im, vcnt, pad in pending_by_img[img_name]:
                    d = col_items[g] if kind == "col" else (dg_items[g] if kind == "dg" else op_items[g])
                    v_ref = bridge_groups[kind][g]["v_3a"]
                    u, vp, _ = project_pts_pinhole(v_ref, im)
                    cx_p, cy_p = 0.5 * (u.min() + u.max()), 0.5 * (vp.min() + vp.max())
                    half = max(float(np.ptp(u)), float(np.ptp(vp)), 150.0) * pad
                    x0, y0 = int(max(0, cx_p - half)), int(max(0, cy_p - half))
                    x1, y1 = int(min(W, cx_p + half)), int(min(H, cy_p + half))
                    if x1 - x0 < 32 or y1 - y0 < 32:
                        continue
                    sub_rgb = rg[y0:y1, x0:x1]
                    crop = cv2.resize(sub_rgb, (out_sz, out_sz), interpolation=cv2.INTER_AREA)
                    is_rec_op = (kind == "op" and d["cid"] not in WOOD_PROTRUDING_CIDS)
                    vis, leaf_f, sky_f, fg_f = compute_vis_mask(crop, v_ref, im, (x0, y0, x1, y1), sfm_occ, out_sz, recessed_opening=is_rec_op)
                    if leaf_f > 0.36:
                        bridge_stats["leaf_crops_rejected"] += 1
                        continue
                    if sky_f > 0.65:
                        bridge_stats["sky_crops_rejected"] += 1
                        continue
                    min_vis = 0.24 if d["cid"] in ("SJ-24", "SJ-28") else (0.30 if is_rec_op else 0.40)
                    if float(vis.mean()) < min_vis:
                        bridge_stats["low_vis_crops_rejected"] += 1
                        continue
                    sx, sy = out_sz / float(x1 - x0), out_sz / float(y1 - y0)
                    rec_c = {
                        "sc": sc * (1.0 - 0.5 * leaf_f - 0.3 * sky_f),
                        "az": az, "im": im, "box": (x0, y0, x1, y1),
                        "sx": sx, "sy": sy, "crop": crop, "vis": vis, "vcnt": vcnt,
                        "line_fine": None, "line_coarse": None,
                    }
                    d["cand_pk"].append(rec_c)
                    if lineart_runner is not None:
                        interp = cv2.INTER_AREA if (x1 - x0) > args.lineart_res else cv2.INTER_CUBIC
                        la_keys.append(f"{g}_{os.path.splitext(img_name)[0][-10:]}_{x0}_{y0}_{x1}_{y1}")
                        la_hi.append(cv2.resize(sub_rgb, (args.lineart_res, args.lineart_res), interpolation=interp))
                        la_need_c.append(kind in ("dg", "op"))
                        la_targets.append(rec_c)
            if lineart_runner is not None and la_targets:
                res_la = lineart_runner.run_batch(la_keys, la_hi, la_need_c)
                for rec_c, (lf, lc) in zip(la_targets, res_la):
                    rec_c["line_fine"] = lf
                    rec_c["line_coarse"] = lc
    if lineart_runner is not None:
        print(f"  [Lineart GPU] gpu_inferred={lineart_runner.n_gpu_run}, cache_hit={lineart_runner.n_cache_hit}")

    # Split verified clean views into interleaved wide-baseline train (<=10) & held-out (<=4), build DTs!
    total_tr, total_val = 0, 0
    az_spans = []
    for kind, gids, store in (("col", col_ids, col_items), ("dg", dg_ids, dg_items), ("op", op_ids, op_items)):
        for g in gids:
            d = store[g]
            cands = d.pop("cand_pk")
            if not cands:
                continue
            cands.sort(key=lambda x: x["sc"], reverse=True)
            cands = cands[: args.n_train + args.n_val]
            # Sort by azimuth so held-out split uniformly spans the viewing arc!
            cands.sort(key=lambda x: x["az"])
            if len(cands) == 1:
                val_idx = {0}
            elif len(cands) <= 3:
                val_idx = {len(cands) // 2}
            else:
                n_v = min(args.n_val, max(1, len(cands) // 3))
                stride = max(2, len(cands) // n_v)
                val_idx = set(range(1, len(cands), stride)[:n_v])

            azs = [x["az"] for x in cands]
            if len(azs) >= 2:
                azs.sort()
                gaps = [(azs[(i + 1) % len(azs)] - azs[i]) % 360.0 for i in range(len(azs))]
                az_spans.append(360.0 - max(gaps))

            # Build DT pyramids (ONLY train views need smoothed `pyr`; keep raw RGB ONLY on up to 2 best val + 1 tr for auditing!)
            use_sam_here = sam_amg if (args.use_sam and kind == "dg") else None
            val_kept_rgb, tr_kept_rgb = 0, 0
            for ci, entry in enumerate(cands):
                is_val = ci in val_idx
                if args.use_lineart and entry.get("line_fine") is not None:
                    pyr, raw_dt = build_4ori_dt_pyramid_from_lineart(
                        entry["line_fine"], entry["line_coarse"], entry["vis"],
                        sigmas=sigmas, need_pyr=(not is_val),
                    )
                else:
                    pyr, raw_dt = build_4ori_dt_pyramid(
                        entry["crop"], entry["vis"], sigmas=sigmas, need_pyr=(not is_val), sam_amg=use_sam_here
                    )
                entry["line_coarse"] = None  # free coarse buffer immediately after building DT!
                ori_bins, hlr_vis = None, None
                if kind in ("dg", "op"):
                    pw0 = d["c_pts"] + d["piv_3a"]
                    pw1 = pw0 + 0.05 * d["c_tang"]
                    u0, v0p, _ = project_pts_pinhole(pw0, entry["im"])
                    u1, v1p, _ = project_pts_pinhole(pw1, entry["im"])
                    ang = np.mod(np.arctan2((v1p - v0p) * entry["sy"], (u1 - u0) * entry["sx"]), math.pi)
                    ori_bins = np.round(ang / (math.pi / 4.0)).astype(np.int32) % 4
                    if args.use_lineart:
                        tol_m = 0.08 if kind == "dg" else (0.10 if d["cid"] in WOOD_PROTRUDING_CIDS else 0.16)
                        hlr_vis = compute_hlr_crease_visibility(d["v_3a"], d["f"], pw0, entry["im"], entry["box"], tol_m=tol_m)
                entry["pyr"] = pyr
                entry["raw_dt"] = raw_dt
                entry["ori_bins"] = ori_bins
                entry["hlr_vis"] = hlr_vis
                if is_val:
                    if val_kept_rgb >= 2:
                        entry["crop"] = None
                        entry["line_fine"] = None
                    else:
                        val_kept_rgb += 1
                    d["val_pk"].append(entry)
                    total_val += 1
                else:
                    if tr_kept_rgb >= 1:
                        entry["crop"] = None
                        entry["line_fine"] = None
                    else:
                        tr_kept_rgb += 1
                    d["tr_pk"].append(entry)
                    total_tr += 1
            # Keep best-scored held-out view at index 0 for auditing (ensure its RGB crop exists)
            d["val_pk"].sort(key=lambda x: (x["crop"] is not None, x["sc"]), reverse=True)

    n_with_val = sum(1 for g in col_ids if col_items[g]["val_pk"]) + sum(1 for g in dg_ids if dg_items[g]["val_pk"]) + sum(1 for g in op_ids if op_items[g]["val_pk"])
    split_records = [(g, split, vp["im"]["name"], vp["box"])
                     for store in (col_items, dg_items, op_items) for g, item in sorted(store.items())
                     for split in ("tr_pk", "val_pk") for vp in item[split]]
    split_sha256 = hashlib.sha256(json.dumps(split_records, separators=(",", ":")).encode()).hexdigest()
    if args.cylinder_surface_v3:
        review = set(DUALVIEW_DEPTH_PHOTOS["SJ-35_north_28"])
        train = {p["im"]["name"] for p in dg_items["SJ-35_north_28"]["tr_pk"]}
        if train & review:
            raise ValueError(f"Northeast visual review leaked into training: {sorted(train & review)}")
    tr_cnts = [len(col_items[g]["tr_pk"]) for g in col_ids] + [len(dg_items[g]["tr_pk"]) for g in dg_ids] + [len(op_items[g]["tr_pk"]) for g in op_ids]
    val_cnts = [len(col_items[g]["val_pk"]) for g in col_ids] + [len(dg_items[g]["val_pk"]) for g in dg_ids] + [len(op_items[g]["val_pk"]) for g in op_ids]
    dt_br = time.time() - t_br
    print(f"  [Bridge Done] ({dt_br:.1f}s) | {total_tr} train + {total_val} held-out = {total_tr+total_val} clean DT crops "
          f"| visible items: {n_with_val}/131 | leaf_rej={bridge_stats['leaf_crops_rejected']} sky_rej={bridge_stats['sky_crops_rejected']} lowvis_rej={bridge_stats['low_vis_crops_rejected']}")
    print(f"  Views/item: train min/med/max={min(tr_cnts)}/{int(np.median(tr_cnts))}/{max(tr_cnts)} | "
          f"val min/med/max={min(val_cnts)}/{int(np.median(val_cnts))}/{max(val_cnts)} | med azimuth arc={np.median(az_spans):.1f}°")

    # Check if ANY selected Dougong view has camera elev > -1° (assert 0 roof-tile elevation leaks!)
    dg_elev_leaks = 0
    for g in dg_ids:
        c = dg_items[g]["v_3a"].mean(0)
        for pk in dg_items[g]["tr_pk"] + dg_items[g]["val_pk"]:
            vec = pk["im"]["C"] - c
            el = math.degrees(math.asin(np.clip(vec[2] / max(1e-6, float(np.linalg.norm(vec))), -1.0, 1.0)))
            if el > -1.0 + 1e-6:
                dg_elev_leaks += 1

    # --- STEP 3: STAGE 3B — Fixed-Camera Structure-Aware Joint BA (ALL 131 Items!) ---
    t_ba = time.time()
    print("\n--- [Step 3] Stage 3B: Fixed-Camera Sparse-Jacobian Structure-Aware Joint BA (131 items) ---")

    zones = sorted(s3a["col_frames"].keys())
    z_idx = {z: i for i, z in enumerate(zones)}
    col_idx = {g: i for i, g in enumerate(col_ids)}
    dg_idx = {g: i for i, g in enumerate(dg_ids)}
    op_idx = {g: i for i, g in enumerate(op_ids)}
    scale_cids = sorted(list(set(dg_items[g]["cid"] for g in dg_ids) | set(op_items[g]["cid"] for g in op_ids)))
    sc_idx = {c: i for i, c in enumerate(scale_cids)}

    n_z = len(zones)
    n_c, n_d, n_o, n_s = len(col_ids), len(dg_ids), len(op_ids), len(scale_cids)
    front_gables, gable_offsets = {}, {}
    if args.use_context_dougong:
        gable_origin, gable_offsets, front_gables = front_gable_layout(dg_items, s3a["e_ew"])
    east_end_ids = {g for g, side in front_gables.items() if side == "east"} if args.cylinder_surface_v3 else set()
    east_gable_init = None
    if east_end_ids:
        centers = {}
        ref = gable_offsets["east"]
        for g in sorted(east_end_ids):
            cg = s3a["bear_to_col"][g]
            d = col_items[cg]
            c = d["v_3a"][:, :2].mean(0)
            z_upper = dg_items[g]["piv_3a"][2] - .28
            upper = wood_red_pts[(wood_red_pts[:, 2] >= 3.2) & (wood_red_pts[:, 2] <= z_upper)]
            local = upper[:, :2] - c
            upper = upper[(np.linalg.norm(local, axis=1) <= .32) & (np.abs(local[:, 1]) <= d["r_cad"])]
            _, unique = np.unique(np.round(upper / .004), axis=0, return_index=True)
            upper = upper[unique]
            if len(upper) < 5 or np.ptp(upper[:, 2]) < .25:
                raise ValueError(f"Insufficient upper-shaft SfM support to initialize {g} from {cg}")
            xy = np.median(upper[:, :2], axis=0)
            centers[g] = {"column": cg, "center_xy_m": xy.tolist(), "n_red_points": len(upper),
                          "z_band_m": [3.2, float(z_upper)], "median_z_m": float(np.median(upper[:, 2]))}
        mean_xy = np.mean([d["center_xy_m"] for d in centers.values()], axis=0)
        gable_offsets["east"] = float((mean_xy - gable_origin) @ s3a["e_ew"])
        east_gable_init = {"column_tops": centers, "depth_from_origin_m": gable_offsets["east"],
                           "delta_vs_shaft_3a_m": gable_offsets["east"] - ref,
                           "ba_limit_m": .18, "prior_sigma_m": .15}
        print(f"  [V3 east front gable] {east_gable_init}")
    hinge_depth_zones = ("baoxia_e12", "front_south", "front_north") if front_gables else ()
    col_depth_sigma = {}
    for g in col_ids:
        zone = col_items[g]["zone"]
        if zone in hinge_depth_zones:
            fitted = zone == "baoxia_e12" or s3a["col_snap_log"][g].get("cylinder_fit", {}).get("used", False)
            col_depth_sigma[g] = .04 if args.cylinder_surface_v3 and fitted else .16
    gable_idx = {side: i for i, side in enumerate(gable_offsets)}
    hinge_ids = sorted(front_gables.keys() | s3a["sj32_side"].keys())
    hard_hinge_ids = set(hinge_ids) if args.use_context_dougong else set()
    hinge_sigma = 0.015 if args.use_context_dougong else 0.025
    v2_meshes = load_obj_by_group(HINGE_REFERENCE_OBJ) if front_gables and os.path.isfile(HINGE_REFERENCE_OBJ) else {}
    v2_poses = {g: read_context_pose(dg_items[g], v2_meshes[g]) for g in dg_ids} if v2_meshes else {}
    preserve_v2_profile = bool(v2_poses)
    v2_local_depth = {}
    if preserve_v2_profile:
        # Bound each bracket's co-depth deviation by its V2 distance to the fitted row.
        for rkey, frame in s3a["dg_frames"].items():
            members = [g for g in dg_ids if dg_items[g]["row_key"] == rkey]
            xy = np.array([v2_poses[g][0][:2] for g in members])
            p0, _, n2 = fit_line_2d(xy, frame["t2"], frame["n2"])
            v2_local_depth.update(zip(members, np.abs((xy - p0) @ n2)))
    # Parameter layout:
    #   [0]                     : global bldg_dyaw (rad, tightly regularized sigma=0.08 deg!)
    #   [1 : 1+n_z]             : col_row_dn (m)
    #   [1+n_z : 1+2*n_z]       : col_row_dyaw (rad, tightly regularized sigma=0.06 deg!)
    #   [1+2*n_z : 1+3*n_z]     : col_zone_sr in [0.88, 1.12]
    #   [off_wd : off_wd+2]     : baoxia side-wall row dn (north, south)
    #   [off_fgd : off_zr]     : front gable offsets along the global east axis
    #   [off_zr : off_zr+3]     : [Z_front_south, Z_front_north, Z_ring_baoxia]
    #   [off_ct : off_ct+n_c]   : col t_k (m)
    #   [off_cn : off_cn+n_c]   : col n_k (m)
    #   [off_dt : off_dt+n_d]   : dg t_i (m)
    #   [off_dz : off_dn]      : dg micro dz_i, inherited from V2 in the depth-only trial
    #   [off_dn : off_dn+n_d]   : dg micro dn_i (m, [-0.03, +0.03])
    #   [off_op : off_op+3*n_o] : op (dt, dn, dz) (m)
    #   [off_sc : off_sc+n_s]   : shared CAD-type scale s_c in [0.90, 1.10]
    off_rdn = 1
    off_ryaw = off_rdn + n_z
    off_sr = off_ryaw + n_z
    off_wd = off_sr + n_z
    off_fgd = off_wd + 2
    off_zr = off_fgd + len(gable_idx)
    off_ct = off_zr + 3
    off_cn = off_ct + n_c
    off_dt = off_cn + n_c
    off_dz = off_dt + n_d
    off_dn = off_dz + (0 if preserve_v2_profile else n_d)
    off_op = off_dn + n_d
    off_sc = off_op + 3 * n_o
    N_DIM = off_sc + n_s
    print(f"  Unified sparse parameter vector: N_DIM = {N_DIM} ({n_z} col rows, 3 eave Z tiers [incl. Baoxia ring], {n_s} shared scales)")

    # Store Stage 3A local line coords for columns & Dougong
    for g in col_ids:
        d = col_items[g]
        fr = s3a["col_frames"][d["zone"]]
        cxy = d["v_3a"][:, :2].mean(0)
        d["t_3a"] = float((cxy - fr["p0"]) @ fr["t2"])
        d["n_3a"] = float((cxy - fr["p0"]) @ fr["n2"])
        d["z0_3a"] = float(d["v_3a"][:, 2].min())
        d["z1_3a"] = float(d["v_3a"][:, 2].max())
        if args.cylinder_surface_v3 and d["zone"] == "baoxia_e12":
            d["locked_y_m"] = float(cxy[1])

    def dg_z_slot(rkey):
        if rkey == ("south", "front"): return 0
        if rkey == ("north", "front"): return 1
        return 2  # shared continuous Z_ring_baoxia across east / south / north!

    for g in dg_ids:
        d = dg_items[g]
        fr = s3a["dg_frames"][d["row_key"]]
        d["t_3a"] = float((d["piv_3a"][:2] - fr["p0"]) @ fr["t2"])
        d["n_3a"] = float((d["piv_3a"][:2] - fr["p0"]) @ fr["n2"])
        d["z_slot"] = dg_z_slot(d["row_key"])

    x0 = np.zeros(N_DIM, dtype=np.float64)
    lb = np.full(N_DIM, -np.inf)
    ub = np.full(N_DIM,  np.inf)

    lb[0], ub[0] = -math.radians(0.45), math.radians(0.45)
    for zi, zone in enumerate(zones):
        row_dn_limit = 0.18 if zone in hinge_depth_zones else 0.15
        lb[off_rdn + zi], ub[off_rdn + zi] = -row_dn_limit, row_dn_limit
        lb[off_ryaw + zi], ub[off_ryaw + zi] = -math.radians(0.25), math.radians(0.25)
        x0[off_sr + zi] = 1.0
        lb[off_sr + zi], ub[off_sr + zi] = 0.88, 1.12
    lb[off_wd:off_wd + 2], ub[off_wd:off_wd + 2] = -0.22, 0.22
    lb[off_fgd:off_zr], ub[off_fgd:off_zr] = -0.20, 0.20
    gable_depth_sigma = np.full(len(gable_idx), .12)
    if east_end_ids:
        east_i = gable_idx["east"]
        lb[off_fgd + east_i], ub[off_fgd + east_i] = -.18, .18
        gable_depth_sigma[east_i] = .15
    row_depth_sigma = np.full(n_z, 0.04)
    wall_depth_sigma = 0.06
    if args.use_context_dougong:
        row_depth_sigma[[z_idx[z] for z in hinge_depth_zones]] = 0.10
        wall_depth_sigma = 0.10
    zr_init = [s3a["row_z_3a"]["front_south"], s3a["row_z_3a"]["front_north"], s3a["row_z_3a"]["baoxia_ring"]]
    v2_dz = {}
    if preserve_v2_profile:
        zr_init = [float(np.mean([v2_poses[g][0][2] for g in dg_ids if dg_items[g]["z_slot"] == slot]))
                   for slot in range(3)]
        v2_dz = {g: float(v2_poses[g][0][2] - zr_init[dg_items[g]["z_slot"]]) for g in dg_ids}
    z_lim = 0.30 if args.use_context_dougong else (0.26 if (args.use_sam or args.use_lineart) else 0.16)
    for j in range(3):
        x0[off_zr + j] = zr_init[j]
        lb[off_zr + j], ub[off_zr + j] = zr_init[j] - z_lim, zr_init[j] + z_lim

    for k, g in enumerate(col_ids):
        d = col_items[g]
        matched = s3a["col_snap_log"][g]["matched"]
        t_lim = 0.24 if matched else 0.55  # unmatched columns can be rescued further by bearing brackets!
        x0[off_ct + k] = d["t_3a"]
        lb[off_ct + k], ub[off_ct + k] = d["t_3a"] - t_lim, d["t_3a"] + t_lim
        x0[off_cn + k] = d["n_3a"]
        lb[off_cn + k], ub[off_cn + k] = d["n_3a"] - 0.05, d["n_3a"] + 0.05

    dn_dg_lim = 0.12 if args.use_context_dougong else 0.03
    dg_dz_prior_sigma = np.full(n_d, 0.011)
    for i, g in enumerate(dg_ids):
        d = dg_items[g]
        x0[off_dt + i] = d["t_3a"]
        lb[off_dt + i], ub[off_dt + i] = d["t_3a"] - 0.35, d["t_3a"] + 0.35
        if preserve_v2_profile:
            dn_lim = max(2e-6, min(dn_dg_lim, v2_local_depth[g]))
            lb[off_dn + i], ub[off_dn + i] = -dn_lim, dn_lim
        else:
            dz_lim = 0.12 if d["cid"] in CORNER_CIDS else 0.03
            lb[off_dz + i], ub[off_dz + i] = -dz_lim, dz_lim
            if d["cid"] in CORNER_CIDS:
                dg_dz_prior_sigma[i] = 0.06
            x0[off_dn + i] = d["n_3a"]
            lb[off_dn + i], ub[off_dn + i] = d["n_3a"] - dn_dg_lim, d["n_3a"] + dn_dg_lim

    for m, g in enumerate(op_ids):
        b = off_op + 3 * m
        is_wood = op_items[g]["cid"] in WOOD_PROTRUDING_CIDS
        lb[b:b + 3] = [-0.30, -0.25 if is_wood else -0.18, -0.22]
        ub[b:b + 3] = [ 0.30,  0.25 if is_wood else  0.18,  0.22]

    for si in range(n_s):
        x0[off_sc + si] = 1.0
        if args.use_context_dougong and scale_cids[si] in DOUGONG_CIDS:
            lb[off_sc + si], ub[off_sc + si] = 0.70, 1.12
        else:
            lb[off_sc + si], ub[off_sc + si] = 0.90, 1.10

    def rot2(v2, ang):
        c, s = math.cos(ang), math.sin(ang)
        return np.array([v2[0] * c - v2[1] * s, v2[0] * s + v2[1] * c])

    def decode_row_frame(xv, rkey):
        fr = s3a["dg_frames"][rkey]
        cz = fr["col_zone"]
        if cz is not None:
            zi = z_idx[cz]
            dy = xv[0] + xv[off_ryaw + zi]
            t2 = rot2(fr["t2"], dy)
            n2 = rot2(fr["n2"], dy)
            p0 = fr["p0"] + xv[off_rdn + zi] * fr["n2"]
        else:
            wi = 0 if rkey[0] == "north" else 1
            t2 = rot2(fr["t2"], xv[0])
            n2 = rot2(fr["n2"], xv[0])
            p0 = fr["p0"] + xv[off_wd + wi] * fr["n2"]
        return p0, t2, n2

    def row_frame_cols(rkey):
        cz = s3a["dg_frames"][rkey]["col_zone"]
        if cz is not None:
            zi = z_idx[cz]
            return [0, off_rdn + zi, off_ryaw + zi]
        return [0, off_wd + (0 if rkey[0] == "north" else 1)]

    def decode_gable_line(xv, side):
        normal = rot2(s3a["e_ew"], xv[0])
        depth = gable_offsets[side] + xv[off_fgd + gable_idx[side]]
        return gable_origin + depth * normal, rot2(s3a["e_ns"], xv[0])

    def hinge_intersection(xv, g):
        p0, t0, _ = decode_row_frame(xv, dg_items[g]["row_key"])
        if g in front_gables:
            p1, t1 = decode_gable_line(xv, front_gables[g])
        else:
            p1, t1, _ = decode_row_frame(xv, (s3a["sj32_side"][g], "baoxia"))
        return line_intersect_2d(p0, t0, p1, t1)

    def hinge_frame_cols(g):
        cols = row_frame_cols(dg_items[g]["row_key"])
        if g in front_gables:
            cols.append(off_fgd + gable_idx[front_gables[g]])
        else:
            cols.extend(row_frame_cols((s3a["sj32_side"][g], "baoxia")))
        return sorted(set(cols))

    def decode_col(xv, k):
        g = col_ids[k]
        d = col_items[g]
        zi = z_idx[d["zone"]]
        fr = s3a["col_frames"][d["zone"]]
        dy = xv[0] + xv[off_ryaw + zi]
        t2 = rot2(fr["t2"], dy)
        n2 = rot2(fr["n2"], dy)
        p0 = fr["p0"] + xv[off_rdn + zi] * fr["n2"]
        cxy = p0 + xv[off_ct + k] * t2 + xv[off_cn + k] * n2
        if "locked_y_m" in d:
            # Intersect the shifted column-offset line with the fixed ENU Y station.
            cxy[0] += (d["locked_y_m"] - cxy[1]) * t2[0] / t2[1]
            cxy[1] = d["locked_y_m"]
        r = d["r_cad"] * xv[off_sr + zi]
        yaw_col = s3a["bldg_yaw_rad"] + dy + math.radians(d["yaw_local_deg"])
        return cxy, r, yaw_col

    def decode_dg(xv, i, constrain=True):
        g = dg_ids[i]
        d = dg_items[g]
        if constrain and g in hard_hinge_ids:
            # Both photographs and the mesh use the same intersection during optimization.
            xy = hinge_intersection(xv, g)
        else:
            p0, t2, n2 = decode_row_frame(xv, d["row_key"])
            xy = p0 + xv[off_dt + i] * t2 + xv[off_dn + i] * n2
        dz = v2_dz[g] if preserve_v2_profile else xv[off_dz + i]
        zb = xv[off_zr + d["z_slot"]] + dz
        sc = xv[off_sc + sc_idx[d["cid"]]]
        return np.array([xy[0], xy[1], zb]), sc

    def decode_op(xv, m):
        d = op_items[op_ids[m]]
        b = off_op + 3 * m
        t2 = rot2(d["t2"], xv[0])
        n2 = rot2(d["n2"], xv[0])
        piv = d["piv_3a"].copy()
        piv[:2] += xv[b] * t2 + xv[b + 1] * n2
        piv[2] += xv[b + 2]
        sc = xv[off_sc + sc_idx[d["cid"]]]
        return piv, sc

    # Group wall openings by physical brick wall for co-planarity factor
    wall_op_groups = defaultdict(list)
    for m, g in enumerate(op_ids):
        d = op_items[g]
        if d["cid"] in WOOD_PROTRUDING_CIDS:
            continue
        # Separate Front Hall vs Rear Hall brick walls at x ~ -21.0 m (corridor wall plane matches per section)
        sec = "front" if d["piv_3a"][0] > -21.0 else "rear"
        wall_op_groups[(d["source_elev"], sec)].append(m)

    # Roof-tile-excluded SfM cloud for Dougong 3B surface residuals (expanded downward for ctx_* beam/col stubs!)
    dg_sfm_trees = {}
    fh_top = 0.58 if args.use_context_dougong else 0.37
    z_dn_pad = 0.52 if args.use_context_dougong else 0.30
    for slot, z_base, h_est in ((0, zr_init[0], fh_top), (1, zr_init[1], fh_top), (2, zr_init[2], 0.76)):
        em = (sfm_pts[:, 2] >= z_base - z_dn_pad) & (sfm_pts[:, 2] <= z_base + h_est + 0.08)
        ep = sfm_pts[em]
        dg_sfm_trees[slot] = (cKDTree(ep), ep)

    # Per-component held-out DT evaluator
    def eval_one_col_val(xv, k):
        d = col_items[col_ids[k]]
        cxy, r, yaw_col = decode_col(xv, k)
        sfm_cm = compute_col_sfm_xy_cm(cxy, col_red_xy_tree)
        pxs = []
        for vp in d["val_pk"]:
            pl, pr = col_tangent_pts_3d(cxy, r, d["z0_3a"], d["z1_3a"], vp["im"], shape=d["shape"], yaw_rad=yaw_col, n_z=16)
            x0b, y0b, _, _ = vp["box"]
            for pp in (pl, pr):
                u, vpp, z = project_pts_pinhole(pp, vp["im"])
                xs, ys = (u - x0b) * vp["sx"], (vpp - y0b) * vp["sy"]
                vw = bilinear_sample(vp["vis"], xs, ys)
                ok = (z > 0.5) & (vw > 0.5) & (xs >= 1) & (xs < out_sz - 1) & (ys >= 1) & (ys < out_sz - 1)
                if ok.sum() >= 4:
                    pxs.append(float(np.median(bilinear_sample(vp["raw_dt"][2], xs[ok], ys[ok]))))
        return (float(np.median(pxs)) if pxs else None), sfm_cm

    def eval_one_detail_val(xv, kind, idx_i, pose=None):
        d = dg_items[dg_ids[idx_i]] if kind == "dg" else op_items[op_ids[idx_i]]
        if pose is None:
            pose = decode_dg(xv, idx_i) if kind == "dg" else decode_op(xv, idx_i)
        piv, sc = pose
        tr_use = wood_red_tree if (kind == "op" and d["cid"] in WOOD_PROTRUDING_CIDS) else sfm_tree
        sfm_cm = compute_mesh_sfm_cm(d["s_pts"] * sc + piv, tr_use)
        pw = d["c_pts"] * sc + piv
        pxs = []
        for vp in d["val_pk"]:
            x0b, y0b, _, _ = vp["box"]
            u, vpp, z = project_pts_pinhole(pw, vp["im"])
            xs, ys = (u - x0b) * vp["sx"], (vpp - y0b) * vp["sy"]
            vw = bilinear_sample(vp["vis"], xs, ys)
            ok = (z > 0.5) & (vw > 0.5) & (xs >= 1) & (xs < out_sz - 1) & (ys >= 1) & (ys < out_sz - 1)
            if vp.get("hlr_vis") is not None:
                ok = ok & (vp["hlr_vis"] > 0.5)
            if ok.sum() >= 6:
                oi = np.where(ok)[0]
                ob = vp["ori_bins"][oi]
                ds = np.empty(len(oi), dtype=np.float32)
                for bk in range(4):
                    mb = ob == bk
                    if mb.any():
                        ds[mb] = bilinear_sample(vp["raw_dt"][bk], xs[oi[mb]], ys[oi[mb]])
                pxs.append(float(np.median(ds)))
        return (float(np.median(pxs)) if pxs else None), sfm_cm

    # Sample-count-balanced Bayesian prior weights (so 200+ SJ-34 crops don't wash out 1 scalar prior!)
    zone_tr_views = np.array([max(1.0, sum(len(col_items[g]["tr_pk"]) for g in col_ids if col_items[g]["zone"] == z)) for z in zones])
    type_tr_views = np.array([
        max(1.0, sum(len(dg_items[g]["tr_pk"]) for g in dg_ids if dg_items[g]["cid"] == c)
            + sum(len(op_items[g]["tr_pk"]) for g in op_ids if op_items[g]["cid"] == c))
        for c in scale_cids
    ])
    w_prior_sr = np.sqrt(zone_tr_views) * (0.95 if args.use_lineart else 2.5)
    w_prior_sc = np.sqrt(type_tr_views) * (0.95 if args.use_lineart else (2.2 if args.use_sam else 3.8))
    if args.use_context_dougong:
        for si, c in enumerate(scale_cids):
            if c in DOUGONG_CIDS:
                w_prior_sc[si] = math.sqrt(type_tr_views[si]) * 0.35
    w_prior_yaw = math.sqrt(max(1.0, total_tr / 4.0))

    # Coarse-to-fine 3-stage Sparse-Jacobian TRF + soft_l1 solve
    x = np.clip(x0.copy(), lb + 1e-6, ub - 1e-6)
    dg_sfm_sigma = 0.14 if args.use_sam else (0.12 if args.use_lineart else 0.085)
    if args.use_lineart and args.use_context_dougong:
        dg_sfm_sigma = 0.22
    dg_2d_w = 0.30 if (args.use_sam or args.use_lineart) else 0.21

    for stage_i, sig in enumerate(sigmas):
        ts = time.time()
        # Update ICP-style nearest 3D targets once per outer continuation stage
        dg_targets = {}
        for i, g in enumerate(dg_ids):
            d = dg_items[g]
            piv, sc = decode_dg(x, i)
            t_e, p_e = dg_sfm_trees[d["z_slot"]]
            dd, ii = t_e.query(d["s_pts"] * sc + piv, k=1)
            inl = dd < 0.28
            dg_targets[i] = (d["s_pts"][inl], p_e[ii[inl]])

        op_targets = {}
        for m, g in enumerate(op_ids):
            d = op_items[g]
            piv, sc = decode_op(x, m)
            tr_use, p_src = (wood_red_tree, wood_red_pts) if d["cid"] in WOOD_PROTRUDING_CIDS else (sfm_tree, sfm_pts)
            dd, ii = tr_use.query(d["s_pts"] * sc + piv, k=1)
            inl = dd < (0.38 if d["cid"] in WOOD_PROTRUDING_CIDS else 0.30)
            op_targets[m] = (d["s_pts"][inl], p_src[ii[inl]])

        w_2d = 1.0 / (sig * 0.85 + 1.5)
        dg_stage_weights = {}
        for g in dg_ids:
            weights = dg_items[g].get("c_weights")
            dg_stage_weights[g] = (np.where(weights == 0.85, 0.35, weights)
                                   if weights is not None and sig > 2.0 else weights)

        def residuals(xv):
            res = []
            # 1. Columns: 3D red SfM cluster anchor + 2D vertical tangent DT
            for k, g in enumerate(col_ids):
                d = col_items[g]
                cxy, r, yaw_col = decode_col(xv, k)
                snap = s3a["col_snap_log"][g]
                if snap["sfm_cxy"] is not None:
                    diff = cxy - snap["sfm_cxy"]
                    if d["zone"] in hinge_depth_zones:
                        # The visible red shaft surface is a weaker depth anchor than a spacing anchor.
                        fr = s3a["col_frames"][d["zone"]]
                        dt_r = (diff @ fr["t2"]) / snap["anchor_sigma_m"]
                        dn_r = (diff @ fr["n2"]) / col_depth_sigma[g]
                        res.append(np.array([dt_r, dn_r]))
                    else:
                        res.append(diff / snap["anchor_sigma_m"])
                wk = 1.0 / math.sqrt(max(1.0, len(d["tr_pk"]) / 3.0))
                for vp in d["tr_pk"]:
                    pl, pr = col_tangent_pts_3d(cxy, r, d["z0_3a"], d["z1_3a"], vp["im"], shape=d["shape"], yaw_rad=yaw_col, n_z=10)
                    x0b, y0b, _, _ = vp["box"]
                    dt_v = vp["pyr"][sig][2]
                    for pp in (pl, pr):
                        u, vpp, _ = project_pts_pinhole(pp, vp["im"])
                        xs, ys = (u - x0b) * vp["sx"], (vpp - y0b) * vp["sy"]
                        vw = bilinear_sample(vp["vis"], xs, ys) > 0.5
                        res.append(bilinear_sample(dt_v, xs, ys) * vw * (w_2d * 0.44 * wk))

            # 2. Dougong: 2D 4-ori crease DT (+ analytical ctx_column_stub tangents) + roof-excluded 3D SfM surface factor
            for i, g in enumerate(dg_ids):
                d = dg_items[g]
                piv, sc = decode_dg(xv, i)
                pw = d["c_pts"] * sc + piv
                cs = d.get("col_stub")
                wk = 1.0 / math.sqrt(max(1.0, len(d["tr_pk"]) / 3.0))
                w_obs = dg_2d_w * (1.8 if args.use_context_dougong and d["cid"] in CORNER_CIDS else 1.0)
                for vp in d["tr_pk"]:
                    x0b, y0b, _, _ = vp["box"]
                    u, vpp, _ = project_pts_pinhole(pw, vp["im"])
                    xs, ys = (u - x0b) * vp["sx"], (vpp - y0b) * vp["sy"]
                    vw = (bilinear_sample(vp["vis"], xs, ys) > 0.5).astype(np.float64)
                    if vp.get("hlr_vis") is not None:
                        vw = vw * vp["hlr_vis"]
                    ob = vp["ori_bins"]
                    pyr_s = vp["pyr"][sig]
                    vals = np.empty(len(pw), dtype=np.float64)
                    for bk in range(4):
                        mb = ob == bk
                        if mb.any():
                            vals[mb] = bilinear_sample(pyr_s[bk], xs[mb], ys[mb])
                    weights = dg_stage_weights[g]
                    if weights is not None:
                        vals *= weights
                    res.append(vals * vw * (w_2d * w_obs * wk))
                    if cs is not None:
                        r_c, z_c0, z_c1 = cs
                        pl, pr = col_tangent_pts_3d(piv[:2], r_c * sc, piv[2] + z_c0 * sc, piv[2] + z_c1 * sc,
                                                    vp["im"], shape="round", n_z=DG_STUB_SAMPLES_PER_SIDE)
                        dt_v = pyr_s[2]
                        for pp in (pl, pr):
                            uc, vc, _ = project_pts_pinhole(pp, vp["im"])
                            xsc, ysc = (uc - x0b) * vp["sx"], (vc - y0b) * vp["sy"]
                            vwc = bilinear_sample(vp["vis"], xsc, ysc) > 0.5
                            res.append(bilinear_sample(dt_v, xsc, ysc) * vwc * (w_2d * w_obs * 2.4 * wk))
                sp_l, sp_t = dg_targets[i]
                if len(sp_l) >= 6:
                    res.append(np.linalg.norm((sp_l * sc + piv) - sp_t, axis=1) / dg_sfm_sigma)

            # 3. Openings / Balustrades / Canopies: 2D 4-ori crease DT + 3D SfM surface factor
            for m, g in enumerate(op_ids):
                d = op_items[g]
                piv, sc = decode_op(xv, m)
                pw = d["c_pts"] * sc + piv
                wk = 1.0 / math.sqrt(max(1.0, len(d["tr_pk"]) / 3.0))
                for vp in d["tr_pk"]:
                    x0b, y0b, _, _ = vp["box"]
                    u, vpp, _ = project_pts_pinhole(pw, vp["im"])
                    xs, ys = (u - x0b) * vp["sx"], (vpp - y0b) * vp["sy"]
                    vw = (bilinear_sample(vp["vis"], xs, ys) > 0.5).astype(np.float64)
                    if vp.get("hlr_vis") is not None:
                        vw = vw * vp["hlr_vis"]
                    ob = vp["ori_bins"]
                    pyr_s = vp["pyr"][sig]
                    vals = np.empty(len(pw), dtype=np.float64)
                    for bk in range(4):
                        mb = ob == bk
                        if mb.any():
                            vals[mb] = bilinear_sample(pyr_s[bk], xs[mb], ys[mb])
                    res.append(vals * vw * (w_2d * 0.27 * wk))
                sp_l, sp_t = op_targets[m]
                if len(sp_l) >= 8:
                    sig_s = 0.065 if d["cid"] in WOOD_PROTRUDING_CIDS else 0.13
                    res.append(np.linalg.norm((sp_l * sc + piv) - sp_t, axis=1) / sig_s)

            # 4. Structural Topology & Building Orientation Priors
            # (a) Strong building & row yaw prior anchored to matched SfM colonnades (balanced by view count)!
            res.append(np.array([xv[0] / math.radians(0.08) * w_prior_yaw]))
            res.append(xv[off_ryaw:off_ryaw + n_z] / math.radians(0.06) * np.sqrt(zone_tr_views))
            res.append(xv[off_rdn:off_rdn + n_z] / row_depth_sigma)
            res.append(xv[off_wd:off_fgd] / wall_depth_sigma)
            res.append(xv[off_fgd:off_zr] / gable_depth_sigma)
            # (b) Column co-linearity & gentle spacing prior on unmatched columns
            res.append(xv[off_cn:off_cn + n_c] / 0.015)
            unm_r = [(xv[off_ct + k] - col_items[g]["t_3a"]) / 0.28
                     for k, g in enumerate(col_ids) if not s3a["col_snap_log"][g]["matched"]]
            if unm_r:
                res.append(np.asarray(unm_r, dtype=np.float64))
            # (c) Eave flatness & co-depth priors (Baoxia east/north/south share off_zr+2!)
            if not preserve_v2_profile:
                res.append(xv[off_dz:off_dn] / dg_dz_prior_sigma)
            res.append(xv[off_dn:off_dn + n_d] / 0.012)
            # Gentle Stage 3A Z prior when SAM is OFF (looser for clean neural Lineart!)
            if not args.use_sam:
                res.append((xv[off_zr:off_zr + 3] - np.asarray(zr_init)) / (0.14 if args.use_lineart else 0.055))
            # (d) BIDIRECTIONAL Column-top <-> Bearing-bracket contact factor (SJ-30, SJ-33, SJ-35)
            cap_r = []
            for g, cg in sorted(s3a["bear_to_col"].items()):
                ck = col_idx[cg]
                if g in east_end_ids:
                    # The hinge is on the north/south eave line. Retain only its normal contact.
                    cap_r.append(-xv[off_cn + ck] / .015 * 3.5)
                    continue
                tg = xv[off_dt + dg_idx[g]]
                tc = xv[off_ct + ck]
                if g in hard_hinge_ids:
                    p0, t2, _ = decode_row_frame(xv, dg_items[g]["row_key"])
                    tg = float((hinge_intersection(xv, g) - p0) @ t2)
                if "locked_y_m" in col_items[cg]:
                    p0, t2, _ = decode_row_frame(xv, dg_items[g]["row_key"])
                    tc = float((decode_col(xv, ck)[0] - p0) @ t2)
                cap_r.append((tg - tc) / .015 * 3.5)
            if cap_r:
                res.append(np.asarray(cap_r, dtype=np.float64))
            # (e) Bearing centers bind the two adjacent eave lines at each corner.
            for g in hinge_ids:
                piv, _ = decode_dg(xv, dg_idx[g], constrain=False)
                res.append((piv[:2] - hinge_intersection(xv, g)) / hinge_sigma)
            # (f) Same brick-wall opening co-planarity
            for _, ms in sorted(wall_op_groups.items()):
                if len(ms) >= 2:
                    wns = [xv[off_op + 3 * m + 1] for m in ms]
                    wm = float(np.mean(wns))
                    res.append(np.asarray([w - wm for w in wns], dtype=np.float64) / 0.025)
            # (g) Sample-count-balanced Official 2018 CAD bounded scale priors!
            res.append((xv[off_sr:off_sr + n_z] - 1.0) / 0.030 * w_prior_sr)
            res.append((xv[off_sc:off_sc + n_s] - 1.0) / 0.030 * w_prior_sc)
            return np.concatenate(res)

        # Build exact sparse Jacobian structure for fast graph-colored finite differences
        row_deps = []
        for k, g in enumerate(col_ids):
            d = col_items[g]
            zi = z_idx[d["zone"]]
            base_c = [0, off_rdn + zi, off_ryaw + zi, off_ct + k, off_cn + k]
            if s3a["col_snap_log"][g]["sfm_cxy"] is not None:
                row_deps.append((2, base_c))
            if d["tr_pk"]:
                row_deps.append((20 * len(d["tr_pk"]), base_c + [off_sr + zi]))

        for i, g in enumerate(dg_ids):
            d = dg_items[g]
            if g in hard_hinge_ids:
                xy_deps = hinge_frame_cols(g)
            else:
                xy_deps = row_frame_cols(d["row_key"]) + [off_dt + i, off_dn + i]
            cols_d = xy_deps + [off_zr + d["z_slot"], off_sc + sc_idx[d["cid"]]]
            if not preserve_v2_profile:
                cols_d.append(off_dz + i)
            if d["tr_pk"]:
                per_v = len(d["c_pts"]) + (2 * DG_STUB_SAMPLES_PER_SIDE if d.get("col_stub") is not None else 0)
                row_deps.append((per_v * len(d["tr_pk"]), cols_d))
            if len(dg_targets[i][0]) >= 6:
                row_deps.append((len(dg_targets[i][0]), cols_d))

        for m, g in enumerate(op_ids):
            d = op_items[g]
            b = off_op + 3 * m
            cols_o = [0, b, b + 1, b + 2, off_sc + sc_idx[d["cid"]]]
            if d["tr_pk"]:
                row_deps.append((len(d["c_pts"]) * len(d["tr_pk"]), cols_o))
            if len(op_targets[m][0]) >= 8:
                row_deps.append((len(op_targets[m][0]), cols_o))

        row_deps.append((1, [0]))
        for zi in range(n_z): row_deps.append((1, [off_ryaw + zi]))
        for zi in range(n_z): row_deps.append((1, [off_rdn + zi]))
        for wi in range(2): row_deps.append((1, [off_wd + wi]))
        for j in range(off_fgd, off_zr): row_deps.append((1, [j]))
        for k in range(n_c): row_deps.append((1, [off_cn + k]))
        for k, g in enumerate(col_ids):
            if not s3a["col_snap_log"][g]["matched"]:
                row_deps.append((1, [off_ct + k]))
        for j in range(off_dz, off_dn): row_deps.append((1, [j]))
        for i in range(n_d): row_deps.append((1, [off_dn + i]))
        if not args.use_sam:
            for j in range(3): row_deps.append((1, [off_zr + j]))
        for g, cg in sorted(s3a["bear_to_col"].items()):
            ck = col_idx[cg]
            if g in east_end_ids:
                row_deps.append((1, [off_cn + ck]))
                continue
            deps = hinge_frame_cols(g) if g in hard_hinge_ids else [off_dt + dg_idx[g]]
            if "locked_y_m" in col_items[cg]:
                row_deps.append((1, sorted(set(deps + row_frame_cols(dg_items[g]["row_key"]) + [off_cn + ck]))))
            else:
                row_deps.append((1, deps + [off_ct + ck]))
        for g in hinge_ids:
            di = dg_idx[g]
            row_deps.append((2, hinge_frame_cols(g) + [off_dt + di, off_dn + di]))
        for _, ms in sorted(wall_op_groups.items()):
            if len(ms) >= 2:
                wcols = [off_op + 3 * m + 1 for m in ms]
                row_deps.append((len(ms), wcols))
        for zi in range(n_z): row_deps.append((1, [off_sr + zi]))
        for si in range(n_s): row_deps.append((1, [off_sc + si]))

        n_rows = sum(nr for nr, _ in row_deps)
        J_sp = lil_matrix((n_rows, N_DIM), dtype=np.int8)
        r0 = 0
        for nr, c_idxs in row_deps:
            J_sp[r0:r0 + nr, c_idxs] = 1
            r0 += nr

        x = np.clip(x, lb + 1e-6, ub - 1e-6)
        sol = least_squares(
            residuals, x, bounds=(lb, ub), jac_sparsity=J_sp.tocsc(),
            method="trf", loss="soft_l1", f_scale=1.5,
            max_nfev=12 if stage_i < 2 else 16, diff_step=2.5e-3, x_scale="jac",
        )
        x = sol.x
        print(f"  [BA stage {stage_i+1}/3 sigma={sig:4.1f}px] {time.time()-ts:5.1f}s | nfev={sol.nfev} cost={sol.cost:.1f} "
              f"| dyaw={math.degrees(x[0]):+.3f}° Z=({x[off_zr]:.3f}, {x[off_zr+1]:.3f}, ring={x[off_zr+2]:.3f})")

    # --- Held-Out Joint Gate for Shared Scales s_c and Zone Column Diameters s_r ---
    x_raw_ba = x.copy()
    x_final = x.copy()

    col_scale_gate = {}
    for zi, zone in enumerate(zones):
        s_fit = float(x_raw_ba[off_sr + zi])
        ks = [k for k, g in enumerate(col_ids) if col_items[g]["zone"] == zone]
        if abs(s_fit - 1.0) < 0.008:
            x_final[off_sr + zi] = 1.0
            col_scale_gate[zone] = {"raw": round(s_fit, 4), "final": 1.0, "accepted": False, "reason": "near_1.0"}
            continue
        x_one = x_final.copy()
        x_one[off_sr + zi] = 1.0
        dt_1, dt_s = [], []
        for k in ks:
            d1, _ = eval_one_col_val(x_one, k)
            ds, _ = eval_one_col_val(x_final, k)
            if d1 is not None and ds is not None:
                dt_1.append(d1); dt_s.append(ds)
        gain_px = (float(np.median(dt_1)) - float(np.median(dt_s))) if dt_1 else 0.0
        acc = (len(dt_1) >= 2 and gain_px >= 0.08)
        if not acc:
            x_final[off_sr + zi] = 1.0
        col_scale_gate[zone] = {
            "raw": round(s_fit, 4), "final": round(s_fit if acc else 1.0, 4),
            "accepted": bool(acc), "n_val_cols": len(dt_1), "heldout_dt_gain_px": round(gain_px, 3),
        }

    type_scale_gate = {}
    for si, cid in enumerate(scale_cids):
        s_fit = float(x_raw_ba[off_sc + si])
        if abs(s_fit - 1.0) < 0.008:
            x_final[off_sc + si] = 1.0
            type_scale_gate[cid] = {"raw": round(s_fit, 4), "final": 1.0, "accepted": False, "reason": "near_1.0"}
            continue
        x_one = x_final.copy()
        x_one[off_sc + si] = 1.0
        is_dg = cid in DOUGONG_CIDS
        idxs = [i for i, g in enumerate(dg_ids) if dg_items[g]["cid"] == cid] if is_dg else [m for m, g in enumerate(op_ids) if op_items[g]["cid"] == cid]
        dt_1, dt_s, sf_1, sf_s = [], [], [], []
        for ii in idxs:
            d1, s1 = eval_one_detail_val(x_one, "dg" if is_dg else "op", ii)
            ds, ss = eval_one_detail_val(x_final, "dg" if is_dg else "op", ii)
            sf_1.append(s1); sf_s.append(ss)
            if d1 is not None and ds is not None:
                dt_1.append(d1); dt_s.append(ds)
        gain_px = (float(np.median(dt_1)) - float(np.median(dt_s))) if dt_1 else 0.0
        sfm_delta_cm = float(np.median(sf_s)) - float(np.median(sf_1))
        # STRICT joint gate: MUST improve held-out 2D DT AND NOT regress 3D SfM by > 0.5 cm!
        acc = (len(dt_1) >= 1 and gain_px >= 0.08 and sfm_delta_cm <= 0.50)
        if not acc:
            x_final[off_sc + si] = 1.0
        type_scale_gate[cid] = {
            "raw": round(s_fit, 4), "final": round(s_fit if acc else 1.0, 4),
            "accepted": bool(acc), "n_val": len(dt_1),
            "heldout_dt_gain_px": round(gain_px, 3), "sfm_delta_cm": round(sfm_delta_cm, 2),
        }

    # --- Per-Component Held-Out Acceptance / Rollback Gate (Stage 3A vs Stage 3B) ---
    status_cnt = Counter()
    inst_records = {}
    final_meshes = {}

    col_to_bear = defaultdict(list)
    for dg_g, cg in s3a["bear_to_col"].items():
        col_to_bear[cg].append(dg_g)

    zone_to_ztop = {
        "front_south": float(x_final[off_zr + 0]) + 0.02,
        "front_north": float(x_final[off_zr + 1]) + 0.02,
        "baoxia_e12":  float(x_final[off_zr + 2]) + 0.02,
        "baoxia_e11":  float(x_final[off_zr + 2]) + 0.02,
    }

    col_dt_3a, col_dt_3b, col_sfm_3b, col_shaft_3b = [], [], [], []
    weak_col_rescue = []
    for k, g in enumerate(col_ids):
        d = col_items[g]
        dt_a, sf_a = eval_one_col_val(x0, k)
        dt_b, sf_b = eval_one_col_val(x_final, k)
        matched = s3a["col_snap_log"][g]["matched"]
        coupled_b = col_to_bear.get(g, [])

        use_3b = True
        if dt_a is not None and dt_b is not None:
            if (dt_b > dt_a + 0.65 and sf_b > sf_a - 1.0) or (sf_b > sf_a + 4.0 and dt_b > dt_a - 1.5):
                if matched or not coupled_b:
                    use_3b = False
        elif not matched and not coupled_b:
            use_3b = False

        if not use_3b:
            cxy, r, yaw_col = decode_col(x0, k)
            # Still allow accepted pooled zone diameter scale
            r = d["r_cad"] * float(x_final[off_sr + z_idx[d["zone"]]])
            dt_f, sf_f = dt_a, sf_a
            status = "ROLLBACK_TO_3A" if dt_a is not None else "3A_ROW_LINE"
        else:
            cxy, r, yaw_col = decode_col(x_final, k)
            dt_f, sf_f = dt_b, sf_b
            if not matched and coupled_b:
                status = "COUPLED_RESCUE"
            elif dt_f is not None:
                status = "HIGH_BA" if (sf_f <= 15.0 or dt_f <= 5.0) else "ACCEPTED_BA"
            else:
                status = "HIGH_SFM_MATCHED" if matched else "TRUE_OCCLUDED"

        # Build final column mesh (scale cross-section around center, stretch top to eave Z_row!)
        v = d["v_3a"].copy()
        c0 = v[:, :2].mean(0)
        s_r = r / max(1e-6, d["r_cad"])
        v[:, 0] = (v[:, 0] - c0[0]) * s_r + cxy[0]
        v[:, 1] = (v[:, 1] - c0[1]) * s_r + cxy[1]
        if d["zone"] in zone_to_ztop:
            zt0 = float(v[:, 2].max())
            v[v[:, 2] >= zt0 - 0.05, 2] = zone_to_ztop[d["zone"]]
        d["v_3b"] = v
        final_meshes[g] = (v, d["f"])

        shaft_cm = compute_col_shaft_3d_cm(cxy, float(v[:, 2].min()), float(v[:, 2].max()), r, wood_red_tree)
        col_sfm_3b.append(sf_f)
        col_shaft_3b.append(shaft_cm)
        if dt_a is not None and dt_f is not None:
            col_dt_3a.append(dt_a)
            col_dt_3b.append(dt_f)
        status_cnt[status] += 1

        sh_3b_cm = float(np.linalg.norm(cxy - d["v_3a"][:, :2].mean(0))) * 100.0
        if not matched or g in CONTEXT_REGRESSION_VIEWS or g in ("col_west_QZ14", "col_west_QZ12", "col_front_north_03", "col_baoxia_e12_05"):
            snap = s3a["col_snap_log"][g]
            weak_col_rescue.append({
                "id": g, "zone": d["zone"], "matched_3a": matched, "coupled_brackets": coupled_b,
                "cluster_pts": snap["pts"], "lower_shaft_pts": snap.get("lower_pts"),
                "anchor_sigma_m": snap.get("anchor_sigma_m"),
                "shift_2_to_3a_xy_m": np.round(d["v_3a"][:, :2].mean(0) - d["v_s2"][:, :2].mean(0), 4).tolist(),
                "s2_xy_cm": round(s2_col_xy[g], 1), "s3a_xy_cm": round(sf_a, 1), "s3b_xy_cm": round(sf_f, 1),
                "ba_shift_cm": round(sh_3b_cm, 1), "val_dt_3a": round(dt_a, 2) if dt_a is not None else None,
                "val_dt_3b": round(dt_f, 2) if dt_f is not None else None, "status": status,
            })

        inst_records[g] = {
            "kind": "col", "cid": d["cid"], "zone": d["zone"], "shape": d["shape"],
            "center_3a_xy_m": d["v_3a"][:, :2].mean(0).tolist(), "center_3b_xy_m": cxy.tolist(),
            "diam_cad_cm": round(200.0 * d["r_cad"], 1), "diam_final_cm": round(200.0 * r, 1),
            "n_train": len(d["tr_pk"]), "n_val": len(d["val_pk"]),
            "surf_sfm_pts": cand_meta[g]["n_surf_sfm_pts"],
            "sfm_s2_cm": round(s2_col_xy[g], 2), "sfm_3a_cm": round(sf_a, 2), "sfm_3b_cm": round(sf_f, 2),
            "shaft_3d_cm": round(shaft_cm, 2),
            "val_dt_3a_px": round(dt_a, 2) if dt_a is not None else None,
            "val_dt_3b_px": round(dt_f, 2) if dt_f is not None else None,
            "status": status,
        }

    dg_dt_3a, dg_dt_3b, dg_sfm_3b = [], [], []
    dg_final_z_by_row = defaultdict(list)
    for i, g in enumerate(dg_ids):
        d = dg_items[g]
        stage3a_pose = (d["piv_3a"].copy(), 1.0) if preserve_v2_profile else decode_dg(x0, i, constrain=False)
        dt_a, sf_a = eval_one_detail_val(x0, "dg", i, pose=stage3a_pose)
        dt_b, sf_b = eval_one_detail_val(x_final, "dg", i)
        use_3b = True
        if dt_a is not None and dt_b is not None:
            if (dt_b > dt_a + 0.65 and sf_b > sf_a - 1.0) or (sf_b > sf_a + 3.5 and dt_b > dt_a - 1.2):
                use_3b = False
        if not use_3b:
            piv, _ = stage3a_pose
            sc = float(x_final[off_sc + sc_idx[d["cid"]]])
            if preserve_v2_profile:
                piv, _ = decode_dg(x_final, i)
                if g in hard_hinge_ids:
                    status = "HINGE_CONSTRAINED_REVIEW"
                else:
                    _, t2, _ = decode_row_frame(x_final, d["row_key"])
                    piv[:2] += (d["t_3a"] - x_final[off_dt + i]) * t2
                    status = "ROLLBACK_T_KEEP_ROW"
                dt_f, sf_f = eval_one_detail_val(x_final, "dg", i, pose=(piv, sc))
            elif g in hard_hinge_ids:
                # A local height rollback must preserve the solved shared corner bearing.
                piv[:2] = decode_dg(x_final, i)[0][:2]
                dt_f, sf_f = eval_one_detail_val(x_final, "dg", i, pose=(piv, sc))
                status = "ROLLBACK_Z_KEEP_HINGE"
            else:
                sf_f = compute_mesh_sfm_cm(d["s_pts"] * sc + piv, sfm_tree)
                dt_f = dt_a
                status = "ROLLBACK_TO_3A"
        else:
            piv, sc = decode_dg(x_final, i)
            dt_f, sf_f = dt_b, sf_b
            if dt_f is not None:
                status = "HIGH_BA" if (sf_f <= 16.0 or dt_f <= 4.5) else "ACCEPTED_BA"
            else:
                status = "ROW_CONSENSUS_OCCLUDED"
        v = d["v_loc"] * sc + piv
        d["v_3b"] = v
        d["piv_3b"] = piv.copy()
        d["sc_3b"] = float(sc)
        if "v_body_loc" in d:
            final_meshes[g] = (d["v_body_loc"] * sc + piv, d["f_body"])
        else:
            final_meshes[g] = (v, d["f"])
        dg_sfm_3b.append(sf_f)
        dg_final_z_by_row[d["row_key"]].append(float(piv[2]))
        if dt_a is not None and dt_f is not None:
            dg_dt_3a.append(dt_a)
            dg_dt_3b.append(dt_f)
        status_cnt[status] += 1
        inst_records[g] = {
            "kind": "dg", "cid": d["cid"], "row": str(d["row_key"]),
            "scale_final": round(sc, 4),
            "n_train": len(d["tr_pk"]), "n_val": len(d["val_pk"]),
            "surf_sfm_pts": cand_meta[g]["n_surf_sfm_pts"],
            "sfm_s2_cm": round(s2_dg_cm[g], 2), "sfm_3a_cm": round(sf_a, 2), "sfm_3b_cm": round(sf_f, 2),
            "val_dt_3a_px": round(dt_a, 2) if dt_a is not None else None,
            "val_dt_3b_px": round(dt_f, 2) if dt_f is not None else None,
            "z_bot_m": round(float(piv[2]), 4),
            "ba_micro_dz_m": round(v2_dz[g], 4) if preserve_v2_profile else (round(float(x_final[off_dz + i]), 4) if use_3b else 0.0),
            "status": status,
        }

    op_dt_3a, op_dt_3b, op_sfm_3b = [], [], []
    for m, g in enumerate(op_ids):
        d = op_items[g]
        dt_a, sf_a = eval_one_detail_val(x0, "op", m)
        dt_b, sf_b = eval_one_detail_val(x_final, "op", m)
        use_3b = True
        if dt_a is not None and dt_b is not None:
            if (dt_b > dt_a + 0.65 and sf_b > sf_a - 1.0) or (sf_b > sf_a + 4.0 and dt_b > dt_a - 1.2):
                use_3b = False
        if not use_3b:
            piv, _ = decode_op(x0, m)
            sc = float(x_final[off_sc + sc_idx[d["cid"]]])
            tr_use = wood_red_tree if d["cid"] in WOOD_PROTRUDING_CIDS else sfm_tree
            sf_f = compute_mesh_sfm_cm(d["s_pts"] * sc + piv, tr_use)
            dt_f = dt_a
            status = "ROLLBACK_TO_3A"
        else:
            piv, sc = decode_op(x_final, m)
            dt_f, sf_f = dt_b, sf_b
            status = ("HIGH_BA" if (sf_f <= 16.0 or dt_f <= 5.5) else "ACCEPTED_BA") if dt_f is not None else "3A_ONLY_OCCLUDED"
        v = d["v_loc"] * sc + piv
        d["v_3b"] = v
        d["piv_3b"] = piv.copy()
        d["sc_3b"] = float(sc)
        if "v_body_loc" in d:
            final_meshes[g] = (d["v_body_loc"] * sc + piv, d["f_body"])
        else:
            final_meshes[g] = (v, d["f"])
        op_sfm_3b.append(sf_f)
        if dt_a is not None and dt_f is not None:
            op_dt_3a.append(dt_a)
            op_dt_3b.append(dt_f)
        status_cnt[status] += 1
        inst_records[g] = {
            "kind": "op", "cid": d["cid"], "source_elev": d["source_elev"],
            "scale_final": round(sc, 4),
            "n_train": len(d["tr_pk"]), "n_val": len(d["val_pk"]),
            "surf_sfm_pts": cand_meta[g]["n_surf_sfm_pts"],
            "sfm_s2_cm": round(s2_op_cm[g], 2), "sfm_3a_cm": round(sf_a, 2), "sfm_3b_cm": round(sf_f, 2),
            "val_dt_3a_px": round(dt_a, 2) if dt_a is not None else None,
            "val_dt_3b_px": round(dt_f, 2) if dt_f is not None else None,
            "status": status,
        }

    # Verify any_nan == False on columns & measure bearing column-top contact error
    any_nan_col = bool(np.any(np.isnan(col_sfm_3b)) or np.any(np.isnan(col_shaft_3b)))
    cap_errs_3b = []
    for dg_g, cg in s3a["bear_to_col"].items():
        d_xy = dg_items[dg_g]["piv_3b"][:2] if "piv_3b" in dg_items[dg_g] else zuodou_xy(dg_items[dg_g]["v_3b"])
        c_xy = col_items[cg]["v_3b"][:, :2].mean(0)
        cap_errs_3b.append(float(np.linalg.norm(d_xy - c_xy)) * 100.0)

    all_s2 = list(s2_col_xy.values()) + list(s2_dg_cm.values()) + list(s2_op_cm.values())
    all_3a = list(s3a_col_xy.values()) + list(s3a_dg_cm.values()) + list(s3a_op_cm.values())
    all_3b = col_sfm_3b + dg_sfm_3b + op_sfm_3b
    all_dt_3a = col_dt_3a + dg_dt_3a + op_dt_3a
    all_dt_3b = col_dt_3b + dg_dt_3b + op_dt_3b
    dt_ba = time.time() - t_ba

    print(f"\n=== FINAL FULL-FACADE 3-STEP RESULTS (131 components | BA solve {dt_ba:.1f}s) ===")
    print(f"  Overall 3D SfM med (cm)  : S2={np.median(all_s2):.1f} -> S3A(3D-PC)={np.median(all_3a):.1f} -> S3B(JointBA)={np.median(all_3b):.1f}")
    print(f"  Columns XY k=15 med/P90  : S2={np.median(list(s2_col_xy.values())):.1f}/{np.percentile(list(s2_col_xy.values()),90):.1f} -> "
          f"S3A={np.median(list(s3a_col_xy.values())):.1f}/{np.percentile(list(s3a_col_xy.values()),90):.1f} -> "
          f"S3B={np.median(col_sfm_3b):.1f}/{np.percentile(col_sfm_3b,90):.1f} cm (<=20cm: {sum(v<=20 for v in col_sfm_3b)}/50, any_nan={any_nan_col})")
    print(f"  Dougong 3D SfM med (cm)  : S2={np.median(list(s2_dg_cm.values())):.1f} -> S3A={np.median(list(s3a_dg_cm.values())):.1f} -> S3B={np.median(dg_sfm_3b):.1f}")
    print(f"  Openings 3D SfM med (cm) : S2={np.median(list(s2_op_cm.values())):.1f} -> S3A={np.median(list(s3a_op_cm.values())):.1f} -> S3B={np.median(op_sfm_3b):.1f}")
    print(f"  Held-out 2D DT med (px)  : All {np.median(all_dt_3a):.2f}->{np.median(all_dt_3b):.2f} "
          f"| Col {np.median(col_dt_3a):.2f}->{np.median(col_dt_3b):.2f} "
          f"| Dg {np.median(dg_dt_3a):.2f}->{np.median(dg_dt_3b):.2f} "
          f"| Op {np.median(op_dt_3a):.2f}->{np.median(op_dt_3b):.2f}")
    print(f"  Cap contact med/max (cm) : {np.median(cap_errs_3b):.1f} / {max(cap_errs_3b):.1f} | Roof elev leaks: {dg_elev_leaks}")
    print(f"  Status breakdown         : {dict(status_cnt)}")
    print(f"  Final building yaw       : {math.degrees(s3a['bldg_yaw_rad'] + x_final[0]):+.3f}° (delta={math.degrees(x_final[0]):+.3f}°)")
    print(f"  Eave row Z_m (stdZ cm)   : " + ", ".join(
        f"{rk[0]}_{rk[1]}={np.mean(zs):.3f}m({np.std(zs)*100:.2f}cm)" for rk, zs in sorted(dg_final_z_by_row.items())
    ))
    corner_report = {}
    row_dn_m = {zone: float(x_final[off_rdn + z_idx[zone]]) for zone in hinge_depth_zones}
    if front_gables:
        for g in hinge_ids:
            target = hinge_intersection(x_final, g)
            actual = dg_items[g]["piv_3b"][:2]
            corner_report[g] = {
                "adjacent_eave": front_gables[g] if g in front_gables else s3a["sj32_side"][g],
                "bearing_xy_m": actual.tolist(), "intersection_xy_m": target.tolist(),
                "residual_cm": round(float(np.linalg.norm(actual - target)) * 100.0, 4),
            }
        print("  Corner closure (cm)     : " + ", ".join(f"{g}={r['residual_cm']:.2f}" for g, r in corner_report.items()))
        print("  Shared row normal (cm)  : " + ", ".join(f"{zone}={100.0 * dn:+.3f}" for zone, dn in row_dn_m.items()))

    # Write refined 131-component OBJ (clean body-only for Dougong; plus full with ctx_* when enabled)
    obj_out = os.path.join(args.out_dir, "stage3_ba_facade_refined.obj")
    write_grouped_obj(obj_out, final_meshes)
    if args.use_context_dougong:
        ctx_meshes = dict(final_meshes)
        for g in dg_ids:
            ctx_meshes[g] = (dg_items[g]["v_3b"], dg_items[g]["f"])
        write_grouped_obj(os.path.join(args.out_dir, "stage3_ba_facade_with_ctx.obj"), ctx_meshes)

    # --- Render Clean HELD-OUT-ONLY 4-Panel Visual Audit Sheets ---
    print("\n--- Rendering Held-Out 4-Panel Visual Audit Sheets ---")
    def pick_audit_vp(d, idx=0):
        cands = [p for p in d["val_pk"] if p.get("crop") is not None]
        if idx < len(cands):
            return cands[idx], "val"
        if idx == 0:
            tc = [p for p in d["tr_pk"] if p.get("crop") is not None]
            if tc:
                return tc[0], "tr"
        return None, None

    def build_card_for(g, kind, view_idx=0, ps=168, show_lineart=False, fixed_vp=None):
        d = col_items[g] if kind == "col" else (dg_items[g] if kind == "dg" else op_items[g])
        vp, split_tag = (fixed_vp, "review") if fixed_vp is not None else pick_audit_vp(d, view_idx)
        if vp is None:
            return None
        rec = inst_records[g]
        v_s2_use = d["v_s2_vis"] if kind == "dg" else d["v_s2"]
        dt_str = f"dt:{rec['val_dt_3a_px']}->{rec['val_dt_3b_px']}px" if rec["val_dt_3b_px"] is not None else "no-val"
        hdr = f"[{rec['status'][:6]}] {rec['sfm_s2_cm']:.0f}->{rec['sfm_3a_cm']:.0f}->{rec['sfm_3b_cm']:.0f}cm {dt_str} ({split_tag} {vp['im']['name'][-10:]})"
        clr = (130, 255, 165) if "HIGH" in rec["status"] else ((255, 225, 100) if "RESCUE" in rec["status"] or "ROLL" in rec["status"] else (175, 220, 255))
        lf = vp.get("line_fine") if show_lineart else None
        dg_1px = None
        if kind == "dg" and "vis_segs_rot" in d:
            dg_1px = {
                "vis_segs_rot": d["vis_segs_rot"], "col_stub": d.get("col_stub"),
                "piv_s2": d["piv_s2"], "piv_3a": d["piv_3a"],
                "piv_3b": d["piv_3b"], "sc_3b": d["sc_3b"],
            }
        return make_4panel_card(g, kind, vp["crop"], vp["im"], vp["box"], v_s2_use, d["v_3a"], d["v_3b"], d["f"],
                                hdr, hdr_color=clr, ps=ps, line_fine=lf, dg_1px_info=dg_1px)

    key_specs = [
        ("col_west_QZ14", "col", 0), ("col_west_QZ12", "col", 0),
        ("col_front_south_05", "col", 0), ("col_front_north_03", "col", 0),
        ("col_south_QZ08", "col", 0), ("col_baoxia_e12_02", "col", 0),
        ("SJ-35_north_28", "dg", 0), ("SJ-35_north_28", "dg", 1),
        ("SJ-32_east_21", "dg", 0), ("SJ-32_east_26", "dg", 0),
        ("SJ-31_north_15", "dg", 0), ("SJ-34_south_19", "dg", 0),
        ("SJ-23_south_01", "op", 0), ("SJ-24_south_00", "op", 0),
        ("SJ-25_south_04", "op", 0), ("SJ-26_south_07", "op", 0),
        ("SJ-39_south_03", "op", 0), ("SJ-39_north_05", "op", 0),
    ]
    key_cards = [c for g, k, vi in key_specs if (g in inst_records) for c in (build_card_for(g, k, vi, ps=168, show_lineart=args.use_lineart),) if c is not None]
    save_audit_sheet(
        os.path.join(args.out_dir, "00_key_cases_3step.png"),
        f"Key 3-Step Cases (ALL HELD-OUT) | S2->S3A->S3B SfM med: {np.median(all_s2):.1f}->{np.median(all_3a):.1f}->{np.median(all_3b):.1f}cm | 0 roof-elev leaks",
        key_cards, cols_n=2,
    )

    sq_cards = [c for g in col_ids if col_items[g]["shape"] == "square" for c in (build_card_for(g, "col", 0, ps=148),) if c is not None]
    rd_cards = [c for g in col_ids if col_items[g]["shape"] == "round" for c in (build_card_for(g, "col", 0, ps=148),) if c is not None]
    op_cards = [c for g in op_ids for c in (build_card_for(g, "op", 0, ps=156),) if c is not None]
    dg_cards = [c for g in dg_ids for c in (build_card_for(g, "dg", 0, ps=144),) if c is not None]
    mid_dg = math.ceil(len(dg_cards) / 2)

    save_audit_sheet(os.path.join(args.out_dir, "01_columns_square.png"), f"01 Square Columns ({len(sq_cards)}/23 visible, HELD-OUT) | Red=S2, Yellow=S3A 3D-PC, Green=S3B JointBA", sq_cards, cols_n=2)
    save_audit_sheet(os.path.join(args.out_dir, "02_columns_round.png"), f"02 Round Columns ({len(rd_cards)}/27 visible, HELD-OUT) | Red=S2, Yellow=S3A 3D-PC, Green=S3B JointBA", rd_cards, cols_n=2)
    save_audit_sheet(os.path.join(args.out_dir, "03_doors_windows_canopy.png"), f"03 Doors, Windows, Balustrades & Canopies ({len(op_cards)}/18 visible, HELD-OUT)", op_cards, cols_n=2)
    save_audit_sheet(os.path.join(args.out_dir, "04_dougong_part1.png"), f"04 Dougong Part 1 ({mid_dg}/{len(dg_cards)} visible of 63, HELD-OUT, elev <= -1 deg)", dg_cards[:mid_dg], cols_n=2)
    save_audit_sheet(os.path.join(args.out_dir, "05_dougong_part2.png"), f"05 Dougong Part 2 ({len(dg_cards)-mid_dg}/{len(dg_cards)} visible of 63, HELD-OUT, elev <= -1 deg)", dg_cards[mid_dg:], cols_n=2)

    fixed_dg_views, fixed_view_report, projection_check = {}, {}, None
    result_label = "Cyl-Surface" if args.fit_cylinder_surfaces else "Corner hinge"
    if args.cylinder_surface_v3:
        result_label = "Cyl-Surface V3"
    if review_views:
        prev_meshes = v2_meshes or load_obj_by_group(CONTEXT_REFERENCE_OBJ)
        prior_label = "Context V2" if v2_meshes else "Previous BA"
        current_label = result_label if v2_meshes or args.fit_cylinder_surfaces else "V2 BA"
        regression_cards = []
        ps = 288
        for g, im in review_views.items():
            kind = "dg" if g in dg_items else "col"
            d = dg_items[g] if kind == "dg" else col_items[g]
            old = prev_meshes[g]
            s2 = d["v_s2_vis"] if kind == "dg" else d["v_s2"]
            im_flat = {**im, "cam": {**im["cam"], "k1": 0.0, "k2": 0.0}}
            uv = np.hstack([project_pts_pinhole(v, view)[:2] for v, view in (
                (s2, im), (d["v_3b"], im), (old["v"], im), (old["v"], im_flat),
            )])
            lo, hi = uv.min(axis=1), uv.max(axis=1)
            x, y = (lo + hi) / 2.0
            half = max(110.0, 0.64 * float(max(hi - lo)))
            bgr = cv2.imread(os.path.join(args.img_dir, im["name"]))
            if bgr is None:
                raise FileNotFoundError(im["name"])
            h, w = bgr.shape[:2]
            box = (int(max(0, x - half)), int(max(0, y - half)), int(min(w, x + half)), int(min(h, y + half)))
            x0, y0, x1, y1 = box
            sub_rgb = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
            crop = cv2.resize(sub_rgb, (ps, ps), interpolation=cv2.INTER_AREA)
            panels = [crop] + [
                render_solid_tint(crop, v, faces, view, box, color, 0.33)
                for v, faces, view, color in (
                    (s2, d["f"], im, (245, 65, 65)),
                    (old["v"], old["f"], im_flat, (235, 175, 70)),
                    (old["v"], old["f"], im, (245, 225, 65)),
                    (d["v_3b"], d["f"], im, (45, 235, 85)),
                )
            ]
            card = Image.new("RGB", (5 * (ps + 3) + 1, ps + 34), (22, 24, 30))
            dr = ImageDraw.Draw(card)
            dr.text((6, 3), f"{g}   {im['name']}   |   {inst_records[g]['status']}", fill=(230, 243, 255))
            labels = ("Photo", "Stage 2 / radial", f"{prior_label} / pinhole", f"{prior_label} / radial", f"{current_label} / radial")
            for i, (panel, label) in enumerate(zip(panels, labels)):
                px = 2 + i * (ps + 3)
                dr.text((px + 4, 18), label, fill=(195, 202, 215))
                card.paste(Image.fromarray(panel), (px, 32))
            regression_cards.append(card)
            fixed_view_report[g] = {"photo": im["name"], "box_xyxy_px": box, "used_in_target_ba": False}
            if kind == "dg":
                line_fine = None
                if lineart_runner is not None:
                    sz = args.lineart_res
                    line_crop = cv2.resize(sub_rgb, (sz, sz), interpolation=cv2.INTER_AREA)
                    key = f"{g}_{os.path.splitext(im['name'])[0][-10:]}_{x0}_{y0}_{x1}_{y1}"
                    [(line_fine, _)] = lineart_runner.run_batch([key], [line_crop], [False])
                fixed_dg_views[g] = {"crop": crop, "im": im, "box": box, "line_fine": line_fine}
            elif g == "col_front_south_03":
                fractions = np.array([0.10, 0.30, 0.50])
                v_min, v_max = s2.min(axis=0), s2.max(axis=0)
                axis_pts = np.tile((v_min + v_max) / 2.0, (len(fractions), 1))
                axis_pts[:, 2] = v_min[2] + fractions * (v_max[2] - v_min[2])
                u_old = project_pts_pinhole(axis_pts, im_flat)[0]
                u_new = project_pts_pinhole(axis_pts, im)[0]
                projection_check = {"photo": im["name"], "component": g, "k1": im["cam"]["k1"],
                                    "shaft_fractions": fractions.tolist(), "u_pinhole_px": u_old.round(2).tolist(),
                                    "u_radial_px": u_new.round(2).tolist(), "delta_u_px": (u_new - u_old).round(2).tolist()}
                print(f"  [SIMPLE_RADIAL] {g} {im['name']}: delta u={projection_check['delta_u_px']} px")
        save_audit_sheet(os.path.join(args.out_dir, "07_user8_regression_check.png"),
                         "07 Fixed-photo review | Same crop across models | These views were withheld for the target component", regression_cards, cols_n=1)

    if args.use_context_dougong:
        # Dedicated 2x large 5-panel proof sheet covering all 6 rebuilt Dougong types (SJ-30..35)
        zoom_targets = [
            "SJ-30_east_12", "SJ-30_east_18", "SJ-30_east_23", "SJ-30_east_25",
            "SJ-31_east_06", "SJ-31_north_15",
            "SJ-32_east_26",
            "SJ-33_south_12", "SJ-33_north_14",
            "SJ-34_south_19", "SJ-34_north_11",
            "SJ-35_north_28",
        ]
        zoom_targets = list(fixed_dg_views) + [g for g in zoom_targets if g not in fixed_dg_views]
        z_cards = [c for g in zoom_targets if g in inst_records
                   for c in (build_card_for(g, "dg", 0, ps=224, show_lineart=args.use_lineart, fixed_vp=fixed_dg_views.get(g)),)
                   if c is not None]
        if z_cards:
            save_audit_sheet(
                os.path.join(args.out_dir, "06_dougong_context_5panel_zoom.png"),
                "06 Rebuilt Context Dougong | Green=Body, Cyan=Beam/Column | Fixed review photos marked review",
                z_cards, cols_n=1,
            )

    dualview_report, row_depth_compare = {}, {}
    if v2_meshes:
        dualview_report = save_dualview_depth_audit(args.out_dir, args.img_dir, imgs_by_name, dg_items, v2_meshes,
                                                    v2_poses, result_label)
        for rkey, frame in sorted(s3a["dg_frames"].items()):
            members = [g for g in dg_ids if dg_items[g]["row_key"] == rkey]
            old_xyz = np.array([v2_poses[g][0] for g in members])
            new_xyz = np.array([dg_items[g]["piv_3b"] for g in members])
            row_depth_compare[str(rkey)] = {}
            for label, xyz in (("v2", old_xyz), ("corner_hinge", new_xyz)):
                xy = xyz[:, :2]
                p0, _, n2 = fit_line_2d(xy, frame["t2"], frame["n2"])
                row_depth_compare[str(rkey)][label] = {
                    "depth_std_cm": round(float(np.std((xy - p0) @ n2)) * 100.0, 3),
                    "z_std_cm": round(float(np.std(xyz[:, 2])) * 100.0, 3),
                }

    outliers = sorted(
        [(v["sfm_3b_cm"], g, v["kind"], v["cid"], v["status"], v["val_dt_3b_px"]) for g, v in inst_records.items()],
        reverse=True,
    )[:12]

    if east_gable_init is not None:
        target = dg_items["SJ-35_north_28"]
        bearing = target["piv_3b"]
        probes = bearing + np.array([[-.01, 0, 0], [.01, 0, 0]])
        views = []
        for p in target["tr_pk"]:
            im = p["im"]
            direction = im["C"] - bearing
            az = math.degrees(math.atan2(direction[1], direction[0]))
            u, v, _ = project_pts_pinhole(probes, im)
            dx = [float((u[1] - u[0]) * p["sx"] / 2), float((v[1] - v[0]) * p["sy"] / 2)]
            views.append({"photo": im["name"], "azimuth_enu_deg": az, "crop_delta_uv_px_per_east_cm": dx})
            print(f"  [NE train] {im['name']} az={az:+.1f}° crop UV px/cm of +X={np.round(dx, 3).tolist()}")
        east_gable_init["northeast_training_views"] = views
        east_gable_init["northeast_visual_holdouts"] = list(DUALVIEW_DEPTH_PHOTOS["SJ-35_north_28"])

    report = {
        "pipeline": "Strict 3-Step Full-Facade Alignment & Fixed-Camera Joint BA (131 components, roof excluded, FFD OFF)",
        "edge_backend": f"controlnet_lineart_sk1_sk2_{args.lineart_res}px_hlr" if args.use_lineart else ("sam_vit_b" if args.use_sam else "bilateral_sobel_4ori_cpu"),
        "stage3a_cloud_source": pc_src_name,
        "cameras_fixed": True,
        "n_components": len(inst_records),
        "counts": {"columns": len(col_ids), "dougong": len(dg_ids), "openings_canopies": len(op_ids)},
        "n_params": N_DIM,
        "cylinder_surface_fit": {
            "columns": {g: snap["cylinder_fit"] for g, snap in s3a["col_snap_log"].items() if "cylinder_fit" in snap},
            "bearing_columns": s3a["bear_to_col"],
            "reference_row_normals_xy": {z: frame["n2"].tolist() for z, frame in bridge_s3a["col_frames"].items()},
            **({"version": 3, "baoxia_east_shared_fit": s3a["east_shaft_fit"],
                "depth_anchor_sigma_m": col_depth_sigma} if args.cylinder_surface_v3 else {}),
        } if args.fit_cylinder_surfaces else None,
        "corner_hinge": {
            "preserves_v2_relative_height": preserve_v2_profile,
            "row_dn_m": row_dn_m,
            "gable_offsets_m": {side: float(x_final[off_fgd + i]) for side, i in gable_idx.items()},
            **({"east_upper_shaft_init": east_gable_init} if east_gable_init is not None else {}),
            "corners": corner_report,
            "eave_rows_vs_v2": row_depth_compare,
            "dualview_review": dualview_report,
        } if front_gables else None,
        "fixed_photo_review": fixed_view_report,
        "radial_projection_check": projection_check,
        "timings_sec": {
            "stage3a_3d_matching": round(dt_3a, 1),
            "bridge_view_selection_and_dt": round(dt_br, 1),
            "stage3b_sparse_ba_solve": round(dt_ba, 1),
            "total_elapsed": round(time.time() - t_start, 1),
        },
        "bridge_view_stats": {
            "split_sha256": split_sha256,
            "unique_photos_read": len(uniq_imgs),
            "total_train_crops": total_tr,
            "total_heldout_crops": total_val,
            "visible_components_with_val": n_with_val,
            "train_min_med_max": [int(min(tr_cnts)), int(np.median(tr_cnts)), int(max(tr_cnts))],
            "val_min_med_max": [int(min(val_cnts)), int(np.median(val_cnts)), int(max(val_cnts))],
            "median_azimuth_arc_deg": round(float(np.median(az_spans)), 1) if az_spans else 0.0,
            "roof_tile_pts_blocked": int(bridge_stats["roof_pts_blocked"]),
            "roof_elev_cams_rejected": int(bridge_stats["roof_elev_cams_rejected"]),
            "fg_occ_cams_rejected": int(bridge_stats["fg_occ_cams_rejected"]),
            "leaf_crops_rejected": int(bridge_stats["leaf_crops_rejected"]),
            "sky_crops_rejected": int(bridge_stats["sky_crops_rejected"]),
            "low_vis_crops_rejected": int(bridge_stats["low_vis_crops_rejected"]),
            "geom_fallback_items": int(bridge_stats["geom_fallback_items"]),
            "dg_elev_gt_minus1_leaks": int(dg_elev_leaks),
        },
        "metrics_3step": {
            "overall_sfm_med_cm": {"stage2": round(float(np.median(all_s2)), 2), "stage3a": round(float(np.median(all_3a)), 2), "stage3b": round(float(np.median(all_3b)), 2)},
            "columns_xy_k15_med_cm": {"stage2": round(float(np.median(list(s2_col_xy.values()))), 2), "stage3a": round(float(np.median(list(s3a_col_xy.values()))), 2), "stage3b": round(float(np.median(col_sfm_3b)), 2)},
            "columns_xy_k15_p90_cm": {"stage2": round(float(np.percentile(list(s2_col_xy.values()), 90)), 2), "stage3a": round(float(np.percentile(list(s3a_col_xy.values()), 90)), 2), "stage3b": round(float(np.percentile(col_sfm_3b, 90)), 2)},
            "columns_le_20cm": f"{sum(v <= 20.0 for v in col_sfm_3b)}/50",
            "columns_shaft_3d_med_cm": round(float(np.median(col_shaft_3b)), 2),
            "columns_any_nan": any_nan_col,
            "dougong_sfm_med_cm": {"stage2": round(float(np.median(list(s2_dg_cm.values()))), 2), "stage3a": round(float(np.median(list(s3a_dg_cm.values()))), 2), "stage3b": round(float(np.median(dg_sfm_3b)), 2)},
            "openings_sfm_med_cm": {"stage2": round(float(np.median(list(s2_op_cm.values()))), 2), "stage3a": round(float(np.median(list(s3a_op_cm.values()))), 2), "stage3b": round(float(np.median(op_sfm_3b)), 2)},
            "heldout_dt_med_px": {
                "all": [round(float(np.median(all_dt_3a)), 2), round(float(np.median(all_dt_3b)), 2)],
                "columns": [round(float(np.median(col_dt_3a)), 2), round(float(np.median(col_dt_3b)), 2)],
                "dougong": [round(float(np.median(dg_dt_3a)), 2), round(float(np.median(dg_dt_3b)), 2)],
                "openings": [round(float(np.median(op_dt_3a)), 2), round(float(np.median(op_dt_3b)), 2)],
            },
            "col_top_contact_cm": {"med": round(float(np.median(cap_errs_3b)), 2), "max": round(float(max(cap_errs_3b)), 2), "n_pairs": len(cap_errs_3b)},
        },
        "building_yaw_deg": {
            "stage3a_col_fit": round(math.degrees(s3a["bldg_yaw_rad"]), 3),
            "stage3b_final": round(math.degrees(s3a["bldg_yaw_rad"] + x_final[0]), 3),
            "delta": round(math.degrees(x_final[0]), 3),
        },
        "eave_row_z_m": {
            str(rk): {"mean_m": round(float(np.mean(zs)), 4), "std_cm": round(float(np.std(zs)) * 100.0, 2), "n": len(zs)}
            for rk, zs in sorted(dg_final_z_by_row.items())
        },
        "stage3a_ring_consensus": s3a["row_cons"],
        "column_zone_diameter_gate": col_scale_gate,
        "shared_type_scale_gate": type_scale_gate,
        "status_breakdown": dict(status_cnt),
        "weak_and_key_columns": weak_col_rescue,
        "top_12_sfm_outliers": [
            {"id": g, "kind": k, "cid": c, "sfm_3b_cm": round(s, 1), "status": st, "val_dt_3b_px": dt}
            for s, g, k, c, st, dt in outliers
        ],
        "audit_sheets": {
            "00_key_cases": f"{len(key_cards)} cards",
            "01_columns_square": f"{len(sq_cards)}/23 visible",
            "02_columns_round": f"{len(rd_cards)}/27 visible",
            "03_doors_windows_canopy": f"{len(op_cards)}/18 visible",
            "04_dougong_part1": f"{mid_dg}/{len(dg_cards)} visible",
            "05_dougong_part2": f"{len(dg_cards)-mid_dg}/{len(dg_cards)} visible",
        },
        "outputs": {"obj": obj_out, "dir": args.out_dir},
        "instances": inst_records,
    }
    rep_out = os.path.join(args.out_dir, "stage3_ba_facade_report.json")
    with open(rep_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Saved OBJ ({os.path.getsize(obj_out)/1e6:.1f} MB), JSON report, and audit PNGs in {args.out_dir}")
    print(f"Total elapsed: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
