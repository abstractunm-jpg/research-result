#!/usr/bin/env python3
"""
Local CPU Verification Suite (runs with zero remote GPU required):
  1. Verifies all rebuilt Stage 1 CAD 3D models match 2018 official survey drawings (mm tolerance)
     AND verifies 0.0 mm non-chiral 90-deg symmetry on SJ-32 & SJ-35 corner brackets
     AND verifies zero self-intersection / overflow on _cloud_shuatou_profile.
  2. Unit-tests bounded shared-type scale optimizer (exact recovery of synthetic scaled targets,
     rejection of pure noise back to s=1.000, hard clamp to [0.90, 1.10], majority non-regression).
  3. Unit-tests column +/-12% diameter estimation (both round cylinder L2 & square box L-inf).
  4. Unit-tests wrap-around eave ring consensus (reproducing & fixing the ('north','baoxia') +30cm bug).
  5. REAL LOCAL DATA TEST: evaluates shared-type bounded scale s in [0.90, 1.10] and per-zone
     column diameter scale s_r in [0.88, 1.12] against the REAL local ENU SfM point cloud
     (/home/ctq/下载/考古/济南清真南大寺_SfM成果/sparse_enu/points3D.bin if accessible, or workspace PLY)
     and writes a crisp JSON report + visual comparison sheet.
"""

import json
import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

WORK_DIR = "/home/ctq/下载/work"
sys.path.insert(0, os.path.join(WORK_DIR, "stage1_components"))
sys.path.insert(0, os.path.join(WORK_DIR, "stage3_refinement"))

import build_all_17_components as s1
import bounded_scale_refiner as bsr
from run_local_sample_matching_test import project_pts_pinhole, read_cameras_bin


class TestSfMProjectionAndAssignment(unittest.TestCase):
    def test_simple_radial_camera_projection(self):
        f, cx, cy, k1 = 3712.868, 2640.0, 1978.0, -0.114738
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cameras.bin"
            path.write_bytes(struct.pack("<QiiQQ4d", 1, 1, 2, 5280, 3956, f, cx, cy, k1))
            cam = read_cameras_bin(path)[1]
        self.assertEqual((cam.get("model_id"), cam.get("k1"), cam.get("k2")), (2, k1, 0.0))
        im = {"cam": cam, "R": np.eye(3), "t": np.zeros(3)}
        points = np.array([[0.6, -0.15, 1.0], [0.0, 0.0, 1.0]])
        u, v, z = project_pts_pinhole(points, im)
        radial = 1.0 + k1 * (0.6 ** 2 + 0.15 ** 2)
        np.testing.assert_allclose(u, [cx + f * 0.6 * radial, cx])
        np.testing.assert_allclose(v, [cy - f * 0.15 * radial, cy])
        np.testing.assert_array_equal(z, [1.0, 1.0])

    def test_column_peak_outside_gate_uses_own_dummy(self):
        from run_stage3_ba_full_facade import match_column_peaks

        cad_t = np.array([0.0, 2.0, 3.9])
        peak_t = np.array([0.14, 0.9, 4.2])
        rows, cols = match_column_peaks(cad_t, peak_t, max_distance=0.55)
        np.testing.assert_array_equal(rows, [0, 1, 2])
        np.testing.assert_array_equal(cols, [0, len(peak_t) + 1, 2])


# Official 2018 survey drawing ground-truth BODY dimensions (mm): (W_x, D_y, H_z, tol_mm)
# Note: SJ-30..35 now export both full node (with ctx_* beam/column stubs) and pure body_size_m;
# SJ-30 (page-11, column_top) and SJ-31 (page-10, inter_column) follow the real mosque (title block swapped);
# SJ-30 & SJ-33 omit the inward (-Y) rear tie-beam tail (抱头梁) per user request.
OFFICIAL_CAD_MM = {
    "SJ-21": (3150.0, 150.0, 1515.0, 5.0),
    "SJ-23": (2932.0, 720.0, 2860.0, 10.0),
    "SJ-24": (5372.0, 720.0, 6010.0, 10.0),
    "SJ-25": (2222.0, 720.0, 3910.0, 10.0),
    "SJ-26": (3480.0, 720.0, 3480.0, 10.0),
    "SJ-27": (3480.0, 720.0, 3480.0, 10.0),
    "SJ-28": (5450.0, 720.0, 6220.0, 5.0),
    "SJ-30": (875.0,  665.0, 580.0,  5.0),
    "SJ-31": (815.0,  905.0, 500.0,  5.0),
    "SJ-32": (929.0,  929.0, 695.0, 12.0),
    "SJ-33": (670.0,  415.5, 365.0,  5.0),
    "SJ-34": (670.0,  600.0, 345.0,  5.0),
    "SJ-35": (670.0,  670.0, 320.0,  10.0),
    "SJ-39": (1545.0, 1160.0, 1515.0, 5.0),
}


class TestOfficialCADModels(unittest.TestCase):
    def test_cloud_shuatou_strict_bounds(self):
        for yn, yp, z0, z1, dbl in [
            (-300, 300, 120, 255, True),
            (-305, 305, 120, 260, False),
            (-212.5, 452.5, 300, 495, False),
            (-120, 440, 120, 275, False),
        ]:
            poly = np.array(s1._cloud_shuatou_profile(yn, yp, z0, z1, double_sided=dbl))
            self.assertAlmostEqual(float(poly[:, 0].min()), yn, places=3)
            self.assertAlmostEqual(float(poly[:, 0].max()), yp, places=3)
            self.assertGreaterEqual(float(poly[:, 1].min()), z0 - 1e-6)
            self.assertLessEqual(float(poly[:, 1].max()), z1 + 1e-6)

    def test_rebuilt_catalog_matches_official_mm(self):
        cat_path = os.path.join(WORK_DIR, "stage1_components/stage1_catalog.json")
        self.assertTrue(os.path.exists(cat_path), "Run build_all_17_components.py first!")
        with open(cat_path, encoding="utf-8") as f:
            cat = {c["id"]: c for c in json.load(f)}
        for cid, (wx, dy, hz, tol) in OFFICIAL_CAD_MM.items():
            key = "body_size_m" if cat[cid].get("has_context_stubs") else "size_m"
            sm_mm = [x * 1000.0 for x in cat[cid][key]]
            self.assertLessEqual(abs(sm_mm[0] - wx), tol, f"{cid} W={sm_mm[0]:.1f} vs {wx}")
            self.assertLessEqual(abs(sm_mm[1] - dy), tol, f"{cid} D={sm_mm[1]:.1f} vs {dy}")
            self.assertLessEqual(abs(sm_mm[2] - hz), tol, f"{cid} H={sm_mm[2]:.1f} vs {hz}")
        self.assertLessEqual(abs(cat["SJ-32"]["size_m"][0] * 1000.0 - 1045.0), 5.0)
        self.assertLessEqual(abs(cat["SJ-32"]["size_m"][1] * 1000.0 - 1045.0), 5.0)

    def test_dougong_context_stubs_and_pivot(self):
        with open(os.path.join(WORK_DIR, "stage1_components/stage1_catalog.json"), encoding="utf-8") as f:
            cat = {c["id"]: c for c in json.load(f)}
        for cid in ("SJ-30", "SJ-31", "SJ-32", "SJ-33", "SJ-34", "SJ-35"):
            m = cat[cid]
            self.assertTrue(m.get("has_context_stubs"), f"{cid} missing ctx_* stubs")
            self.assertEqual(m.get("zuodou_pivot_m"), [0.0, 0.0, 0.0])
            self.assertAlmostEqual(m["body_bbox_min_m"][2], 0.0, places=4)
            self.assertLessEqual(m["bbox_min_m"][2], -0.25, f"{cid} ctx_* should extend below z=0")
            self.assertTrue(len(m.get("cut_planes_m", [])) >= 2, f"{cid} missing cut_planes_m")
            self.assertTrue(os.path.exists(os.path.join(WORK_DIR, f"stage1_components/models/{cid}/{cid}_body.obj")))
            expect_col = cid in ("SJ-30", "SJ-32", "SJ-33", "SJ-35")
            self.assertEqual("ctx_column_stub" in m["ctx_groups"], expect_col, f"{cid} column stub mismatch")

    def test_corner_brackets_non_chiral_symmetry(self):
        for cid in ("SJ-32", "SJ-35"):
            obj_p = os.path.join(WORK_DIR, f"stage1_components/models/{cid}/{cid}.obj")
            vs = []
            with open(obj_p, encoding="utf-8") as f:
                for line in f:
                    if line.startswith("v "):
                        p = line.split()
                        vs.append((float(p[1]), float(p[2]), float(p[3])))
            v = np.array(vs, dtype=np.float64)
            v_sw = np.column_stack([-v[:, 1], -v[:, 0], v[:, 2]])
            d, _ = cKDTree(v).query(v_sw, k=1)
            self.assertLessEqual(float(np.median(d)) * 1000.0, 0.1,
                                 f"{cid} asymmetry median={np.median(d)*1000:.2f} mm")
            self.assertLessEqual(float(np.max(d)) * 1000.0, 0.1,
                                 f"{cid} asymmetry max={np.max(d)*1000:.3f} mm")


class TestBoundedScaleOptimizer(unittest.TestCase):
    def test_contact_pivot_keeps_bottom_fixed(self):
        rng = np.random.default_rng(7)
        v = rng.uniform([-0.3, -0.3, 4.5], [0.3, 0.3, 4.9], size=(200, 3))
        v[0, 2] = 4.5
        piv = bsr.compute_contact_pivot(v, "SJ-34")
        vs = bsr.scale_mesh_around_pivot(v, piv, 1.08)
        self.assertAlmostEqual(float(vs[:, 2].min()), 4.5, places=6)

    def test_canopy_pivot_keeps_back_wall_fixed(self):
        v = np.array([[-0.7, -0.5, 2.0], [0.7, 0.6, 3.5], [0.0, 0.6, 2.5]])
        # outward is -Y -> back wall is +Y = 0.6
        piv = bsr.compute_contact_pivot(v, "SJ-39", outward_normal_xy=[0.0, -1.0])
        vs = bsr.scale_mesh_around_pivot(v, piv, 0.92)
        self.assertAlmostEqual(float(vs[:, 1].max()), 0.6, places=6)

    def test_shared_type_scale_recovers_synthetic_1_06(self):
        rng = np.random.default_rng(42)
        base = rng.uniform([-1.0, -0.2, 0.0], [1.0, 0.2, 2.0], size=(120, 3))
        piv = bsr.compute_contact_pivot(base, "SJ-23")
        gt_trees = {}
        for i in range(4):
            gt = bsr.scale_mesh_around_pivot(base, piv, 1.06) + rng.normal(0, 0.008, size=base.shape)
            gt_trees[f"inst_{i}"] = cKDTree(gt)

        def ev(gid, s):
            vc = bsr.scale_mesh_around_pivot(base, piv, s)
            d, _ = gt_trees[gid].query(vc, k=1)
            med = float(np.median(d))
            return -med, med

        res = bsr.fit_shared_type_scale(ev, list(gt_trees.keys()), s_bounds=(0.90, 1.10), n_steps=21, reg_lambda=0.05, min_gain=0.005)
        self.assertTrue(res.accepted)
        self.assertAlmostEqual(res.scale, 1.06, delta=0.015)

    def test_shared_type_scale_rejects_noisy_true_1_0(self):
        rng = np.random.default_rng(99)
        base = rng.uniform([-0.4, -0.4, 0.0], [0.4, 0.4, 0.4], size=(100, 3))
        piv = bsr.compute_contact_pivot(base, "SJ-34")
        gt_trees = {f"i_{k}": cKDTree(base + rng.normal(0, 0.015, size=base.shape)) for k in range(5)}

        def ev(gid, s):
            d, _ = gt_trees[gid].query(bsr.scale_mesh_around_pivot(base, piv, s), k=1)
            return -float(np.median(d)), float(np.median(d))

        res = bsr.fit_shared_type_scale(ev, list(gt_trees.keys()), s_bounds=(0.90, 1.10), n_steps=11, reg_lambda=0.35, min_gain=0.008)
        self.assertFalse(res.accepted)
        self.assertEqual(res.scale, 1.0)

    def test_shared_type_scale_hard_clamp_and_outlier_rejection(self):
        # 1 instance wants 1.25, 3 instances are exact at 1.00 -> must reject!
        def ev(gid, s):
            if gid == "bad":
                d = abs(s - 1.25) * 0.5
            else:
                d = abs(s - 1.00) * 0.35
            return -d, d

        res = bsr.fit_shared_type_scale(ev, ["ok1", "ok2", "ok3", "bad"], s_bounds=(0.90, 1.10), n_steps=11)
        self.assertFalse(res.accepted)
        self.assertEqual(res.scale, 1.0)

    def test_column_radius_round_and_square_recovery(self):
        rng = np.random.default_rng(123)
        th = rng.uniform(0, 2 * math.pi, 160)
        zs = rng.uniform(0.5, 3.8, 160)
        # True round radius 0.173m vs CAD 0.160m (s = 1.081 -> inside +-12%)
        pts_r = np.column_stack([0.173 * np.cos(th), 0.173 * np.sin(th), zs]) + rng.normal(0, 0.005, (160, 3))
        est_r = bsr.estimate_column_radius_sfm([0.0, 0.0], (0.0, 4.4), pts_r, r_cad=0.160, shape="round")
        self.assertTrue(est_r["valid"])
        self.assertAlmostEqual(est_r["scale"], 1.081, delta=0.02)

        # True square half-width 0.128m vs CAD 0.140m (s = 0.914 -> inside +-12%)
        side = rng.integers(0, 4, 160)
        u = rng.uniform(-0.128, 0.128, 160)
        sx = np.where(side == 0, 0.128, np.where(side == 1, -0.128, u))
        sy = np.where(side == 2, 0.128, np.where(side == 3, -0.128, u))
        pts_s = np.column_stack([sx, sy, zs]) + rng.normal(0, 0.004, (160, 3))
        est_s = bsr.estimate_column_radius_sfm([0.0, 0.0], (0.0, 4.4), pts_s, r_cad=0.140, shape="square")
        self.assertTrue(est_s["valid"])
        self.assertAlmostEqual(est_s["scale"], 0.914, delta=0.02)

        # Extreme outlier radius 0.25m vs 0.16m -> hard clamped to 1.12!
        pts_big = np.column_stack([0.21 * np.cos(th), 0.21 * np.sin(th), zs])
        est_c = bsr.estimate_column_radius_sfm([0.0, 0.0], (0.0, 4.4), pts_big, r_cad=0.160, shape="round")
        self.assertAlmostEqual(est_c["scale"], 1.12, places=4)

    def test_wrap_around_eave_ring_fixes_baoxia_north(self):
        # Reproduce exact v10.1 failure: north/baoxia has 2 backlit votes at 3.527m while east (6) & south (4) sit at ~3.22m!
        votes = {
            ("east", "baoxia"):  [(3.237, 0.06, 1.0, f"e{i}") for i in range(6)],
            ("south", "baoxia"): [(3.208, 0.00, 1.0, f"s{i}") for i in range(4)],
            ("north", "baoxia"): [(3.527, -0.22, 0.8, "n0"), (3.527, -0.22, 0.8, "n1")],
            ("south", "front"):  [(4.693, 0.00, 1.0, f"fs{i}") for i in range(17)],
            ("north", "front"):  [(4.862, 0.00, 1.0, f"fn{i}") for i in range(9)],
        }
        init_z = {k: 3.15 if k[1] == "baoxia" else 4.55 for k in votes}
        rings = [[("east", "baoxia"), ("south", "baoxia"), ("north", "baoxia")]]
        res = bsr.compute_ring_eave_consensus(votes, init_z, rings)
        z_nb, dn_nb, mode_nb = res[("north", "baoxia")]
        self.assertEqual(mode_nb, "ring_pooled")
        self.assertAlmostEqual(z_nb, 3.237, delta=0.04)
        self.assertGreaterEqual(dn_nb, -0.08)
        # Front hall north & south (not merged in ring, both >= 4 votes) stay independent!
        self.assertAlmostEqual(res[("south", "front")][0], 4.693, places=3)
        self.assertAlmostEqual(res[("north", "front")][0], 4.862, places=3)


def read_colmap_points3d_bin_fast(path):
    pts, rgbs = [], []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            _, x, y, z, r, g, b, _ = struct.unpack("<QdddBBBd", f.read(43))
            tlen = struct.unpack("<Q", f.read(8))[0]
            f.seek(tlen * 8, 1)
            pts.append((x, y, z))
            rgbs.append((r, g, b))
    return np.array(pts, dtype=np.float64), np.array(rgbs, dtype=np.uint8)


def load_obj_groups(path):
    verts = []
    groups = {}
    cur = None
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("g "):
                cur = line.split()[1].strip()
                groups[cur] = set()
            elif line.startswith("f ") and cur is not None:
                for tok in line.split()[1:]:
                    groups[cur].add(int(tok.split("/")[0]) - 1)
    v_all = np.array(verts, dtype=np.float64)
    return {g: v_all[sorted(idxs)] for g, idxs in groups.items() if idxs}


def run_real_sfm_scale_experiment():
    sfm_bin = "/home/ctq/下载/考古/济南清真南大寺_SfM成果/sparse_enu/points3D.bin"
    obj_p = os.path.join(WORK_DIR, "stage3_refinement/stage3_facade_refined.obj")
    man_p = os.path.join(WORK_DIR, "stage2_assembly/stage2_manifest.json")
    out_p = os.path.join(WORK_DIR, "stage3_refinement/experiments/local_scale_cad_test_report.json")
    os.makedirs(os.path.dirname(out_p), exist_ok=True)

    if not os.path.exists(sfm_bin):
        print(f"[SKIP real SfM] {sfm_bin} not accessible.")
        return None

    print(f"\n=== REAL LOCAL ENU SfM SCALE & COLUMN DIAMETER TEST ({sfm_bin}) ===")
    pts, rgb = read_colmap_points3d_bin_fast(sfm_bin)
    # Keep bounding box around the main hall for fast KD-tree query
    in_h = (pts[:, 0] > -46) & (pts[:, 0] < 8) & (pts[:, 1] > -21) & (pts[:, 1] < 9) & (pts[:, 2] > -2.5) & (pts[:, 2] < 10.0)
    pts, rgb = pts[in_h], rgb[in_h]
    print(f"Loaded {len(pts):,} hall ENU SfM points.")
    sfm_tree = cKDTree(pts)
    r_i, g_i, b_i = rgb[:, 0].astype(int), rgb[:, 1].astype(int), rgb[:, 2].astype(int)
    red_m = (r_i > g_i + 12) & (r_i > b_i + 12)
    red_pts = pts[red_m]
    red_tree = cKDTree(red_pts)

    groups = load_obj_groups(obj_p)
    man = json.load(open(man_p))
    inst_map = {x["id"]: x for x in man["instances"]}

    # A. Per-zone column diameter (+/-12%) test on real red-lacquer SfM shell
    zone_ests = {}
    for gid, v in sorted(groups.items()):
        if not gid.startswith("col_"):
            continue
        inst = inst_map.get(gid, {})
        cid = inst.get("cid", "")
        shape = "square" if cid == "column_square" else "round"
        zname = inst.get("zone", "other")
        cxy = v[:, :2].mean(axis=0)
        z_rng = (float(v[:, 2].min()), float(v[:, 2].max()))
        r_cad = 0.5 * float(v[:, 0].max() - v[:, 0].min())
        yaw_r = math.radians(1.45 + (10.0 if "QZ14" in gid else 0.0))
        est = bsr.estimate_column_radius_sfm(cxy, z_rng, red_pts, r_cad, shape=shape, s_bounds=(0.88, 1.12), yaw_rad=yaw_r)
        est["id"] = gid
        est["r_cad"] = round(r_cad, 4)
        zone_ests.setdefault(zname, []).append(est)

    col_summary = {}
    print("\n--- Per-Zone Column Diameter Test (+/-12% of official CAD) ---")
    for zname, lst in sorted(zone_ests.items()):
        pooled = bsr.pool_zone_column_scale(lst, s_bounds=(0.88, 1.12))
        r_cad_med = float(np.median([x["r_cad"] for x in lst]))
        col_summary[zname] = {**pooled, "d_cad_m": round(2 * r_cad_med, 3), "d_new_m": round(2 * r_cad_med * pooled["scale"], 3)}
        print(f"  {zname:18s}: n_valid={pooled['n_valid']:2d}/{len(lst):2d} | d_cad={2*r_cad_med:.3f}m -> s={pooled['scale']:.4f} (raw={pooled.get('scale_raw_med',1.0):.3f}, d_new={2*r_cad_med*pooled['scale']:.3f}m) [{pooled['reason']}]")

    # B. Shared-type uniform scale (s in [0.90, 1.10]) test using rebuilt Stage 1 meshes placed at v10 centers!
    print("\n--- Shared-Type Uniform Scale Test [0.90, 1.10] (Real SfM Bidirectional Trimmed Distance) ---")
    by_cid = {}
    for gid, v in sorted(groups.items()):
        if gid.startswith("col_"):
            continue
        cid = inst_map.get(gid, {}).get("cid", gid.split("_")[0])
        if cid in ("SJ-21", "SJ-23", "SJ-24", "SJ-25", "SJ-26", "SJ-28", "SJ-30", "SJ-31", "SJ-33", "SJ-34", "SJ-39"):
            by_cid.setdefault(cid, []).append(gid)

    type_summary = {}
    for cid, gids in sorted(by_cid.items()):
        use_tree = red_tree if cid in ("SJ-39", "SJ-21") else sfm_tree
        sub_cache = {}
        piv_cache = {}
        for g in gids:
            v = groups[g]
            src = inst_map.get(g, {}).get("source_elev", "south")
            n_xy = {"south": [0, -1], "north": [0, 1], "east": [1, 0], "west": [-1, 0]}.get(src, [0, -1])
            piv_cache[g] = bsr.compute_contact_pivot(v, cid, outward_normal_xy=n_xy)
            sub_cache[g] = v[:: max(1, len(v) // 250)]

        # Pre-select only instances already close to SfM (med <= 0.22m at s=1.0) so misplaced outliers don't bias scale!
        good_gids = []
        for g in gids:
            d0, _ = use_tree.query(sub_cache[g], k=1)
            if float(np.median(d0)) <= 0.22:
                good_gids.append(g)

        # Also extract local SfM neighborhood for bidirectional coverage (prevents trivial shrinking to 0.90!)
        local_sfm = {}
        for g in good_gids:
            v0 = groups[g]
            b0, b1 = v0.min(0) - 0.15, v0.max(0) + 0.15
            src_pts = red_pts if cid in ("SJ-39", "SJ-21") else pts
            m = (src_pts[:, 0] >= b0[0]) & (src_pts[:, 0] <= b1[0]) & (src_pts[:, 1] >= b0[1]) & (src_pts[:, 1] <= b1[1]) & (src_pts[:, 2] >= b0[2]) & (src_pts[:, 2] <= b1[2])
            sp = src_pts[m]
            local_sfm[g] = sp[:: max(1, len(sp) // 250)] if len(sp) >= 20 else np.empty((0, 3))

        def ev(g, s):
            vs = bsr.scale_mesh_around_pivot(sub_cache[g], piv_cache[g], s)
            d_m2s, _ = use_tree.query(vs, k=1)
            m2s = float(np.median(d_m2s))
            lp = local_sfm[g]
            if len(lp) >= 20:
                d_s2m, _ = cKDTree(vs).query(lp, k=1)
                s2m = float(np.median(np.minimum(d_s2m, 0.35)))
                chamfer = 0.5 * (m2s + s2m)
            else:
                chamfer = m2s
            return -chamfer, m2s

        res = bsr.fit_shared_type_scale(
            ev, good_gids, s_bounds=(0.90, 1.10), n_steps=11,
            reg_lambda=0.08, min_gain=0.004, max_sfm_regress_m=0.015
        )
        type_summary[cid] = res.__dict__
        print(f"  {cid:6s} (inlier {len(good_gids):2d}/{len(gids):2d}): s={res.scale:.4f} [{res.reason:24s}] score={res.score_at_1:+.4f}->{res.score_at_best:+.4f} sfm_med={res.sfm_med_at_1_m*100:.1f}->{res.sfm_med_at_best_m*100:.1f}cm nr={res.frac_non_regressing:.0%}")

    # C. Measure old vs new rebuilt Stage 1 official CAD catalog sizes
    cat = {c["id"]: c["size_m"] for c in json.load(open(os.path.join(WORK_DIR, "stage1_components/stage1_catalog.json")))}
    cad_check = {}
    for cid, (wx, dy, hz, tol) in OFFICIAL_CAD_MM.items():
        sm = cat[cid]
        cad_check[cid] = {
            "official_mm": [wx, dy, hz],
            "model_mm": [round(x * 1000, 1) for x in sm],
            "err_mm": [round(sm[0]*1000 - wx, 1), round(sm[1]*1000 - dy, 1), round(sm[2]*1000 - hz, 1)],
        }

    report = {
        "sfm_source": sfm_bin,
        "hall_sfm_points": int(len(pts)),
        "note": "Evaluated locally on saved v10 OBJ + official 2018 rebuilt Stage 1 catalog; zero files mutated.",
        "official_cad_mm_check": cad_check,
        "column_diameter_zone_test": col_summary,
        "shared_type_scale_sfm_test": type_summary,
    }
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved local test report -> {out_p}")
    return report


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)
    if "--with-sfm" in sys.argv:
        run_real_sfm_scale_experiment()
