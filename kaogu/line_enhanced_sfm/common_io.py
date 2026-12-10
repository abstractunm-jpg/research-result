#!/usr/bin/env python3
"""
Common I/O & Geometry Utilities for Line-Enhanced SfM (Zero-Hardcoding General Package).
Supports COLMAP binary models (cameras.bin, images.bin, points3D.bin), binary PLY,
and canonical building frame <-> ENU transformations.
"""
import math
import os
import struct
import numpy as np

CAMERA_MODEL_PARAMS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
}

def load_binary_ply(path):
    """Returns (xyz: float32[N,3], rgb: uint8[N,3])."""
    with open(path, "rb") as f:
        n = 0
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            if line == "end_header":
                break
        raw = f.read(n * 15)
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    arr = np.frombuffer(raw, dtype=dt)
    xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float32)
    rgb = np.stack([arr["r"], arr["g"], arr["b"]], axis=1).astype(np.uint8)
    return xyz, rgb

def write_binary_ply(path, xyz, rgb):
    """Writes float32[N,3] xyz and uint8[N,3] rgb to binary little-endian PLY."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = len(xyz)
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    arr = np.empty(n, dtype=dt)
    if n > 0:
        arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        arr["r"], arr["g"], arr["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    hdr = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    ).encode("ascii")
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(arr.tobytes())

def read_colmap_cameras_bin(path):
    cams = {}
    with open(path, "rb") as f:
        nc = struct.unpack("<Q", f.read(8))[0]
        for _ in range(nc):
            cid, mid, w, h = struct.unpack("<iiQQ", f.read(24))
            mname, npar = CAMERA_MODEL_PARAMS.get(mid, ("PINHOLE", 4))
            params = list(struct.unpack(f"<{npar}d", f.read(8 * npar)))
            cams[cid] = {"camera_id": cid, "model_id": mid, "model": mname, "width": int(w), "height": int(h), "params": params}
    return cams

def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z,     2*x*z + 2*w*y],
        [2*x*y + 2*w*z,     1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
        [2*x*z - 2*w*y,     2*y*z + 2*w*x,     1 - 2*x*x - 2*y*y],
    ], dtype=np.float64)

def read_colmap_images_bin(path):
    imgs = {}
    with open(path, "rb") as f:
        ni = struct.unpack("<Q", f.read(8))[0]
        for _ in range(ni):
            iid = struct.unpack("<I", f.read(4))[0]
            qvec = np.array(struct.unpack("<4d", f.read(32)), dtype=np.float64)
            tvec = np.array(struct.unpack("<3d", f.read(24)), dtype=np.float64)
            cid = struct.unpack("<I", f.read(4))[0]
            nb = bytearray()
            while True:
                ch = f.read(1)
                if ch == b"\x00":
                    break
                nb.extend(ch)
            name = nb.decode("utf-8")
            n2d = struct.unpack("<Q", f.read(8))[0]
            f.seek(n2d * 24, 1)
            R = qvec2rotmat(qvec)
            C = -R.T @ tvec
            imgs[name] = {"image_id": iid, "name": name, "camera_id": cid, "qvec": qvec, "tvec": tvec, "R": R, "C": C}
    return imgs

def read_colmap_points3d_bin(path):
    xyzs, rgbs = [], []
    with open(path, "rb") as f:
        np3 = struct.unpack("<Q", f.read(8))[0]
        for _ in range(np3):
            struct.unpack("<Q", f.read(8))
            x, y, z = struct.unpack("<3d", f.read(24))
            r, g, b = struct.unpack("<3B", f.read(3))
            struct.unpack("<d", f.read(8))
            tlen = struct.unpack("<Q", f.read(8))[0]
            f.seek(tlen * 8, 1)
            xyzs.append((x, y, z))
            rgbs.append((r, g, b))
    return np.array(xyzs, dtype=np.float32), np.array(rgbs, dtype=np.uint8)

def project_pts_colmap(pts_enu, R, t, cam, img_scale=1.0):
    """General COLMAP projection supporting SIMPLE_PINHOLE (0), PINHOLE (1), SIMPLE_RADIAL (2), RADIAL (3)."""
    p_cam = (pts_enu @ R.T) + t[None, :]
    z = p_cam[:, 2]
    xn = p_cam[:, 0] / np.maximum(1e-6, z)
    yn = p_cam[:, 1] / np.maximum(1e-6, z)
    mid = cam["model_id"]
    par = cam["params"]
    if mid == 0:  # SIMPLE_PINHOLE: f, cx, cy
        fx = fy = par[0]; cx, cy = par[1], par[2]
        xd, yd = xn, yn
    elif mid == 1:  # PINHOLE: fx, fy, cx, cy
        fx, fy, cx, cy = par[0], par[1], par[2], par[3]
        xd, yd = xn, yn
    elif mid == 2:  # SIMPLE_RADIAL: f, cx, cy, k1
        fx = fy = par[0]; cx, cy, k1 = par[1], par[2], par[3]
        r2 = xn * xn + yn * yn
        d = 1.0 + k1 * r2
        xd, yd = xn * d, yn * d
    elif mid == 3:  # RADIAL: f, cx, cy, k1, k2
        fx = fy = par[0]; cx, cy, k1, k2 = par[1], par[2], par[3], par[4]
        r2 = xn * xn + yn * yn
        d = 1.0 + k1 * r2 + k2 * r2 * r2
        xd, yd = xn * d, yn * d
    else:
        fx, fy, cx, cy = par[0], par[1], par[2], par[3]
        xd, yd = xn, yn
    u = (fx * xd + cx) * img_scale
    v = (fy * yd + cy) * img_scale
    return u, v, z

def is_foliage_mask(rgb):
    """Generic green-vegetation mask (Excess Green index)."""
    r = rgb[:, 0].astype(np.int32)
    g = rgb[:, 1].astype(np.int32)
    b = rgb[:, 2].astype(np.int32)
    return (g > r + 10) & (g > b + 6) & (g > 35)

def enu_to_canon(xyz_enu, frame):
    """Transforms ENU[N,3] into canonical building frame (X=West->East, Y=South->North, Z=Up)."""
    rad = -math.radians(frame["yaw_deg"])
    c, s = math.cos(rad), math.sin(rad)
    dx = xyz_enu[:, 0] - frame["origin_enu"][0]
    dy = xyz_enu[:, 1] - frame["origin_enu"][1]
    dz = xyz_enu[:, 2] - frame["origin_enu"][2]
    xc = dx * c - dy * s
    yc = dx * s + dy * c
    return np.stack([xc, yc, dz], axis=1).astype(np.float32)

def canon_to_enu(xyz_can, frame):
    """Transforms canonical building frame[N,3] back to ENU[N,3]."""
    rad = math.radians(frame["yaw_deg"])
    c, s = math.cos(rad), math.sin(rad)
    xe = xyz_can[:, 0] * c - xyz_can[:, 1] * s + frame["origin_enu"][0]
    ye = xyz_can[:, 0] * s + xyz_can[:, 1] * c + frame["origin_enu"][1]
    ze = xyz_can[:, 2] + frame["origin_enu"][2]
    return np.stack([xe, ye, ze], axis=1).astype(np.float32)
