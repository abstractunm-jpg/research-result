#!/usr/bin/env python3
"""
Step 1: Calibrate multi-scale architectural CAD raster drawings (Plan, Elevations, Sections)
into a unified metric 3D CAD frame and align 1:1 with the ENU SfM point cloud.
Also generates alignment overlay diagnostics.
"""
import argparse
import os
from pathlib import Path
import json
import math
import struct
import zlib
from PIL import Image, ImageDraw

WORK_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = WORK_DIR / "data"

# ---------------------------------------------------------------------------
# 1. Exact Architectural Axis Grid (in meters, CAD local frame)
#    X: West -> East, Axis (1) = 0.0
#    Y: South -> North, Building centerline = 0.0
#    Z: Plinth top (±0.000) = 0.0
# ---------------------------------------------------------------------------
AXIS_X = {
    "1": 0.000,
    "2": 5.260,
    "3": 11.050,
    "4": 16.280,
    "5": 19.590,
    "6": 22.995,
    "7": 26.810,
    "8": 30.640,
    "9": 34.025,
    "10": 35.195,
    "11": 39.365,
    "12": 40.725,
}
AXIS_Y = {
    "A": -9.290,
    "B": -6.090,
    "C": -2.900,
    "D": -2.220,
    "E": 2.260,
    "F": 2.820,
    "G": 6.090,
    "H": 9.290,
}

# Verified pixel-to-meter calibration for each drawing:
# Each entry maps (u_px, v_px) <-> (h_meter, z_meter)
# where h_meter = (u - u0) / scale_h * sign_h, z_meter = (v0 - v) / scale_v
DRAWING_CALIB = {
    "south": {
        "file": "media_1796195936599_2463fddb.jpg",
        "axis": "X", "sign_h": +1.0,
        "u0": 173.5, "scale_h": 17.075,   # X=0 at u=173.5, X=40.725 at u=869.0
        "v0": 327.0, "scale_v": 16.988,   # Z=0 at v=327.0, Z=17.130 at v=36.0
        "roi_m": (-4.5, 43.5, -0.7, 17.5),
    },
    "north": {
        "file": "media_1796195936602_e72f55cd.jpg",
        "axis": "X", "sign_h": -1.0,
        "u0": 852.5, "scale_h": 17.075,   # X=0 at u=852.5, X=40.725 at u=157.0
        "v0": 332.0, "scale_v": 16.988,   # Z=0 at v=332.0, Z=17.130 at v=41.0
        "roi_m": (-4.5, 43.5, -0.7, 17.5),
    },
    "east": {
        "file": "media_1796195936597_abc29a00.jpg",
        "axis": "Y", "sign_h": +1.0,
        "u0": 512.25, "scale_h": 26.184,  # Y=0 at u=512.25, A(-9.29)->269, H(+9.29)->755.5
        "v0": 475.0, "scale_v": 26.036,   # Z=0 at v=475.0, Z=17.130 at v=29.0
        "roi_m": (-12.8, 12.8, -1.8, 17.5),
    },
    "west": {
        "file": "media_1796195936603_5b1f48d4.jpg",
        "axis": "Y", "sign_h": -1.0,
        "u0": 507.0, "scale_h": 26.157,   # Y=0 at u=507.0, H(+9.29)->264, A(-9.29)->750
        "v0": 499.0, "scale_v": 26.095,   # Z=0 at v=499.0, Z=17.130 at v=52.0
        "roi_m": (-12.8, 12.8, -0.8, 17.5),
    },
    "sec22_hou": {
        "file": "media_1796195936578_f9219e75.jpg",
        "axis": "X", "sign_h": +1.0,
        "u0": 286.0, "scale_h": 26.167,   # X=0 at u=286, X=16.28 at u=712
        "v0": 507.0, "scale_v": 26.095,
        "roi_m": (-3.5, 19.2, -0.7, 17.5),
    },
    "sec55_hou": {
        "file": "media_1796195936618_e0a665a8.jpg",
        "axis": "Y", "sign_h": +1.0,
        "u0": 511.0, "scale_h": 26.265,   # A(-9.29)->267, H(+9.29)->755
        "v0": 504.0, "scale_v": 26.153,
        "roi_m": (-12.8, 12.8, -0.7, 17.5),
    },
}

# Initial CAD-to-ENU transform (pivot at Rear Ridge X_cad=8.155, Y_cad=0.0, Z_cad=0.0)
CAD_TO_ENU = {
    "pivot_x": 8.155,
    "pivot_y": 0.0,
    "enu_x": -30.65,
    "enu_y": -6.15,
    "enu_z0": -0.77,
    "yaw_deg": 1.50,
    "scale": 1.000,
}

def cad_to_enu(xc, yc, zc, tf=CAD_TO_ENU):
    rad = math.radians(tf["yaw_deg"])
    c, s = math.cos(rad), math.sin(rad)
    dx = (xc - tf["pivot_x"]) * tf["scale"]
    dy = (yc - tf["pivot_y"]) * tf["scale"]
    xe = c * dx - s * dy + tf["enu_x"]
    ye = s * dx + c * dy + tf["enu_y"]
    ze = zc * tf["scale"] + tf["enu_z0"]
    return xe, ye, ze

def enu_to_cad(xe, ye, ze, tf=CAD_TO_ENU):
    rad = math.radians(-tf["yaw_deg"])
    c, s = math.cos(rad), math.sin(rad)
    dx = (xe - tf["enu_x"]) / tf["scale"]
    dy = (ye - tf["enu_y"]) / tf["scale"]
    xc = c * dx - s * dy + tf["pivot_x"]
    yc = s * dx + c * dy + tf["pivot_y"]
    zc = (ze - tf["enu_z0"]) / tf["scale"]
    return xc, yc, zc

def load_sfm_in_cad(tf=CAD_TO_ENU):
    ply_path = os.path.join(UPLOAD_DIR, "sparse_points_enu.ply")
    with open(ply_path, "rb") as f:
        while f.readline().strip() != b"end_header":
            pass
        raw = f.read()
    n = 752038
    sz = 15
    pts_cad = []
    for i in range(n):
        x, y, z, r, g, b = struct.unpack_from("<fffBBB", raw, i * sz)
        if -55 <= x <= 20 and -25 <= y <= 20 and -5 <= z <= 20:
            xc, yc, zc = enu_to_cad(x, y, z, tf)
            if -6.0 <= xc <= 48.0 and -15.0 <= yc <= 15.0 and -3.0 <= zc <= 19.0:
                pts_cad.append((xc, yc, zc, r, g, b))
    return pts_cad

def render_overlay_check(pts_cad, tf, out_dir):
    """Overlay CAD South, East, West line drawings (RED) directly over SfM cloud (GRAY)."""
    panels = []
    for view in ["south", "east", "west"]:
        cfg = DRAWING_CALIB[view]
        im = Image.open(os.path.join(UPLOAD_DIR, cfg["file"])).convert("L")
        W, H = im.size
        pix = im.load()
        # Base white canvas
        out = Image.new("RGB", (W, H), (255, 255, 255))
        opix = out.load()

        # Draw SfM points projected into this drawing's exact pixel space (in cool gray-blue)
        dbuf = [-1e9] * (W * H)
        for xc, yc, zc, r, g, b in pts_cad:
            if view == "south":
                if not (-13.5 <= yc <= 13.5): continue
                h_m, depth = xc, -yc
            elif view == "east":
                if not (-4.0 <= xc <= 46.0): continue
                h_m, depth = yc, xc
            elif view == "west":
                if not (-4.0 <= xc <= 20.0): continue
                h_m, depth = yc, -xc
            u = int(round(cfg["u0"] + cfg["sign_h"] * h_m * cfg["scale_h"]))
            v = int(round(cfg["v0"] - zc * cfg["scale_v"]))
            if 0 <= u < W and 0 <= v < H:
                idx = v * W + u
                if depth > dbuf[idx]:
                    dbuf[idx] = depth
                    # Softened original RGB so red CAD lines pop out clearly
                    opix[u, v] = (int(r * 0.65 + 70), int(g * 0.65 + 70), int(b * 0.65 + 85))

        # Overlay dark CAD pixels inside building ROI in crisp RED
        hmin, hmax, zmin, zmax = cfg["roi_m"]
        for v in range(H):
            zm = (cfg["v0"] - v) / cfg["scale_v"]
            if not (zmin <= zm <= zmax): continue
            for u in range(W):
                hm = (u - cfg["u0"]) / cfg["scale_h"] * cfg["sign_h"]
                if not (hmin <= hm <= hmax): continue
                if pix[u, v] < 170:
                    opix[u, v] = (225, 25, 25)
        panels.append((view, out))

    # Stack south (1024x442) on top, east+west side-by-side (512x340 each) below
    south_im = panels[0][1]
    east_im = panels[1][1].resize((512, 340), Image.BILINEAR)
    west_im = panels[2][1].resize((512, 340), Image.BILINEAR)
    canvas = Image.new("RGB", (1024, 442 + 340), (255, 255, 255))
    canvas.paste(south_im, (0, 0))
    canvas.paste(east_im, (0, 442))
    canvas.paste(west_im, (512, 442))
    out_path = os.path.join(out_dir, "01_cad_vs_sfm_alignment_check.png")
    canvas.save(out_path)
    print("Saved alignment overlay:", out_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify the historical Nandasi CAD-to-ENU seed.")
    parser.add_argument("--output-dir", type=Path, default=WORK_DIR / "output")
    out_dir = parser.parse_args().output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading SfM cloud into CAD metric frame...")
    pts_cad = load_sfm_in_cad(CAD_TO_ENU)
    print(f"Loaded {len(pts_cad)} hall points inside CAD bounding box.")

    # Quick quantitative refinement check on X_offset and Z_offset using Rear Hall ridge
    rear_top = [p for p in pts_cad if 6.0 < p[0] < 10.3 and -5.0 < p[1] < 5.0 and p[2] > 14.8]
    front_top = [p for p in pts_cad if 25.0 < p[0] < 28.5 and -9.0 < p[1] < 9.0 and p[2] > 11.0]
    if rear_top:
        rx = sum(p[0] for p in rear_top) / len(rear_top)
        rz_max = max(p[2] for p in rear_top)
        print(f"Rear ridge in CAD frame: X_mean={rx:.3f} (CAD=8.155, err={rx-8.155:+.3f}m), Z_max={rz_max:.3f} (CAD=17.130)")
    if front_top:
        fx = sum(p[0] for p in front_top) / len(front_top)
        fz_max = max(p[2] for p in front_top)
        print(f"Front ridge in CAD frame: X_mean={fx:.3f} (CAD=26.810, err={fx-26.810:+.3f}m), Z_max={fz_max:.3f} (CAD=12.430)")

    # Save calibration JSON for downstream modules
    with open(os.path.join(out_dir, "calibration.json"), "w") as f:
        json.dump({"axis_x": AXIS_X, "axis_y": AXIS_Y, "cad_to_enu": CAD_TO_ENU, "drawings": DRAWING_CALIB}, f, indent=2)

    render_overlay_check(pts_cad, CAD_TO_ENU, out_dir)
