#!/usr/bin/env python3
"""
Extract compact Main Hall geometry from the user's PGSR dense mesh + 3DGS cloud
and COLMAP camera poses for the preview views into the local workspace,
so all matching optimization runs fast and reproducibly inside the workspace.
"""
import os
import json
import math
import struct
import shutil

DATA_DS = "/media/ctq/44D6FA6CD6FA5E1C/济南清真南大寺_数据集"
DATA_GS = "/media/ctq/44D6FA6CD6FA5E1C/济南清真南大寺_3DGS与PGSR"
LOCAL_DIR = "/home/ctq/下载/work/cad_pgsr_matching/data"
os.makedirs(LOCAL_DIR, exist_ok=True)

# Hall ENU bounding box (generous around Main Hall)
XMIN, XMAX = -46.0, 10.0
YMIN, YMAX = -20.0, 8.0
ZMIN, ZMAX = -3.0, 18.5

def extract_3dgs_hall_points():
    gs_path = os.path.join(DATA_GS, "3dgs/point_cloud/iteration_30000/point_cloud.ply")
    with open(gs_path, "rb") as f:
        n_verts = 0
        props = []
        in_vertex = False
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line.startswith("element vertex"):
                n_verts = int(line.split()[-1])
                in_vertex = True
            elif line.startswith("element "):
                in_vertex = False
            elif in_vertex and line.startswith("property"):
                props.append(line.split()[1:])
            if line == "end_header":
                break
        pnames = [p[1] for p in props]
        print(f"3DGS 30k PLY: {n_verts} gaussians, {len(props)} props")
        tmap = {"float": "f", "float32": "f", "double": "d", "float64": "d", "uchar": "B", "uint8": "B", "int": "i", "int32": "i"}
        fmt = "<" + "".join(tmap[p[0]] for p in props)
        sz = struct.calcsize(fmt)
        ix, iy, iz = pnames.index("x"), pnames.index("y"), pnames.index("z")
        iop = pnames.index("opacity") if "opacity" in pnames else -1
        idc0 = pnames.index("f_dc_0") if "f_dc_0" in pnames else -1
        idc1 = pnames.index("f_dc_1") if "f_dc_1" in pnames else -1
        idc2 = pnames.index("f_dc_2") if "f_dc_2" in pnames else -1
        C0 = 0.28209479177387814

        kept = []
        chunk_v = 100000
        read_v = 0
        while read_v < n_verts:
            cnt = min(chunk_v, n_verts - read_v)
            buf = f.read(cnt * sz)
            for i in range(cnt):
                vals = struct.unpack_from(fmt, buf, i * sz)
                x, y, z = vals[ix], vals[iy], vals[iz]
                if not (XMIN <= x <= XMAX and YMIN <= y <= YMAX and ZMIN <= z <= ZMAX):
                    continue
                # Filter transparent floaters: keep solid Gaussians with sigmoid(opacity) > 0.5 (logit > 0)
                if iop >= 0 and vals[iop] < 0.0:
                    continue
                if idc0 >= 0:
                    r = max(0, min(255, int((0.5 + C0 * vals[idc0]) * 255)))
                    g = max(0, min(255, int((0.5 + C0 * vals[idc1]) * 255)))
                    b = max(0, min(255, int((0.5 + C0 * vals[idc2]) * 255)))
                else:
                    r = g = b = 180
                kept.append((x, y, z, r, g, b))
            read_v += cnt
        print(f"Extracted {len(kept)} opaque 3DGS hall centers (opacity>0.5) inside hall bbox.")

    out_ply = os.path.join(LOCAL_DIR, "hall_3dgs_surface.ply")
    hdr = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(kept)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    out_buf = bytearray(len(kept) * 15)
    for idx, (x, y, z, r, g, b) in enumerate(kept):
        struct.pack_into("<fffBBB", out_buf, idx * 15, x, y, z, r, g, b)
    with open(out_ply, "wb") as f:
        f.write(hdr)
        f.write(out_buf)
    print("Saved:", out_ply)

def parse_colmap_cameras_and_images():
    sparse_dir = os.path.join(DATA_DS, "training/colmap_1600/sparse/0")
    print("Sparse dir contents:", os.listdir(sparse_dir))
    # Load preview sample filenames
    with open(os.path.join(DATA_GS, "preview/3dgs/preview-metrics.json")) as f:
        preview_meta = json.load(f)
    target_names = set(s["filename"] for s in preview_meta["samples"])

    # Read cameras.bin (or cameras.txt)
    cam_info = {}
    cam_bin = os.path.join(sparse_dir, "cameras.bin")
    if os.path.exists(cam_bin):
        # COLMAP camera model param counts
        MODEL_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5}
        with open(cam_bin, "rb") as f:
            num_cams = struct.unpack("<Q", f.read(8))[0]
            for _ in range(num_cams):
                cam_id, model_id, w, h = struct.unpack("<iiQQ", f.read(24))
                n_p = MODEL_PARAMS.get(model_id, 4)
                params = struct.unpack(f"<{n_p}d", f.read(8 * n_p))
                cam_info[cam_id] = {"model_id": model_id, "width": w, "height": h, "params": list(params)}
    print("Loaded cameras:", cam_info)

    # Read images.bin
    img_bin = os.path.join(sparse_dir, "images.bin")
    matched_poses = {}
    if os.path.exists(img_bin):
        with open(img_bin, "rb") as f:
            num_imgs = struct.unpack("<Q", f.read(8))[0]
            for _ in range(num_imgs):
                img_id = struct.unpack("<I", f.read(4))[0]
                qvec = struct.unpack("<4d", f.read(32))  # qw, qx, qy, qz
                tvec = struct.unpack("<3d", f.read(24))  # tx, ty, tz
                cam_id = struct.unpack("<I", f.read(4))[0]
                name_bytes = bytearray()
                while True:
                    ch = f.read(1)
                    if ch == b"\x00" or not ch:
                        break
                    name_bytes.extend(ch)
                name = name_bytes.decode("utf-8")
                num_pts2d = struct.unpack("<Q", f.read(8))[0]
                f.seek(num_pts2d * 24, os.SEEK_CUR)
                base = os.path.basename(name)
                if base in target_names:
                    matched_poses[base] = {
                        "image_id": img_id,
                        "name": name,
                        "camera_id": cam_id,
                        "qvec": list(qvec),
                        "tvec": list(tvec),
                    }
    print(f"Matched {len(matched_poses)}/{len(target_names)} preview camera poses.")
    with open(os.path.join(LOCAL_DIR, "preview_cameras.json"), "w") as f:
        json.dump({"cameras": cam_info, "images": matched_poses}, f, indent=2)

    # Copy those 9 training images (1600x1159) AND their 3DGS/PGSR preview renders if present
    img_out = os.path.join(LOCAL_DIR, "preview_images")
    os.makedirs(img_out, exist_ok=True)
    train_img_root = os.path.join(DATA_DS, "training/colmap_1600/images")
    for base, info in matched_poses.items():
        src = os.path.join(train_img_root, info["name"])
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(img_out, base))
    print("Copied preview training images to:", img_out)

    # Check actual resolutions of reference/drawings/ in dataset (in case they are higher res than uploaded!)
    draw_dir = os.path.join(DATA_DS, "reference/drawings")
    if os.path.exists(draw_dir):
        from PIL import Image
        print("=== Dataset reference/drawings/ sizes ===")
        for fn in sorted(os.listdir(draw_dir)):
            fp = os.path.join(draw_dir, fn)
            if os.path.isfile(fp):
                try:
                    im = Image.open(fp)
                    print(f"  {fn:45s} {im.size}")
                except Exception:
                    print(f"  {fn:45s} (non-image)")

if __name__ == "__main__":
    extract_3dgs_hall_points()
    parse_colmap_cameras_and_images()
