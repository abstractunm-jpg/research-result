#!/usr/bin/env python3
"""Render high-zoom 45-degree oblique 3D verification close-ups of the v3 volumetric components."""
import os, math, struct
from PIL import Image, ImageDraw

OUT_DIR = "/home/ctq/下载/work/cad_to_3d/output"

def load_ply(path):
    with open(path, "rb") as f:
        n = 0
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex"): n = int(line.split()[-1])
            if line == "end_header": break
        raw = f.read()
    return [struct.unpack_from("<fffBBB", raw, i * 15) for i in range(n)]

def look_at(cam, tgt, up=(0.0, 0.0, 1.0)):
    fx, fy, fz = tgt[0]-cam[0], tgt[1]-cam[1], tgt[2]-cam[2]
    fn = math.sqrt(fx*fx + fy*fy + fz*fz)
    fx, fy, fz = fx/fn, fy/fn, fz/fn
    rx, ry, rz = fy*up[2]-fz*up[1], fz*up[0]-fx*up[2], fx*up[1]-fy*up[0]
    rn = math.sqrt(rx*rx + ry*ry + rz*rz)
    rx, ry, rz = rx/rn, ry/rn, rz/rn
    ux, uy, uz = ry*fz-rz*fy, rz*fx-rx*fz, rx*fy-ry*fx
    return (rx, ry, rz), (ux, uy, uz), (fx, fy, fz)

def render(pts, cam, tgt, W=800, H=520, fov=40.0, bg=(14, 24, 38), rad=2):
    R, U, F = look_at(cam, tgt)
    focal = (W * 0.5) / math.tan(math.radians(fov * 0.5))
    cx, cy = W * 0.5, H * 0.5
    im = Image.new("RGB", (W, H), bg)
    pix = im.load()
    zbuf = [1e9] * (W * H)
    cpx, cpy, cpz = cam
    rx, ry, rz = R; ux, uy, uz = U; fx, fy, fz = F
    for x, y, z, r, g, b in pts:
        dx, dy, dz = x-cpx, y-cpy, z-cpz
        zc = dx*fx + dy*fy + dz*fz
        if zc <= 0.3: continue
        xc = dx*rx + dy*ry + dz*rz
        yc = dx*ux + dy*uy + dz*uz
        u = int(cx + focal * xc / zc)
        v = int(cy - focal * yc / zc)
        for dv in range(-rad + 1, rad):
            vv = v + dv
            if not (0 <= vv < H): continue
            for du in range(-rad + 1, rad):
                uu = u + du
                if not (0 <= uu < W): continue
                idx = vv * W + uu
                if zc < zbuf[idx]:
                    zbuf[idx] = zc
                    pix[uu, vv] = (r, g, b)
    return im

def main():
    vol  = load_ply(os.path.join(OUT_DIR, "cad_3d_volumetric_details.ply"))
    comp = load_ply(os.path.join(OUT_DIR, "cad_3d_components.ply"))
    wire = load_ply(os.path.join(OUT_DIR, "cad_3d_wireframe.ply"))
    merged = load_ply(os.path.join(OUT_DIR, "merged_sfm_plus_cad.ply"))
    all_cad = comp + wire

    # ENU locations:
    # Rear Baoding center: (-30.65, -6.22, 15.4)  (Z_enu = 16.2 - 0.78 = 15.4)
    # Baoxia East Dougong center: (+1.9, -5.4, 3.3)
    # Rear SW Chuishou/Zoushou: around (-37.5, -14.2, 8.8)

    # Panel 1: 45-deg oblique close-up of Rear Hall 3D Baoding (Sphere/Urn) + Twin 3D Chiwen!
    p1 = render(vol, (-35.5, -10.8, 16.2), (-30.65, -6.22, 15.1), 800, 520, fov=40, rad=2)
    # Panel 2: Tight close-up of Baoding 3D Sphere from 55-deg side-oblique angle!
    p2 = render(vol, (-33.0, -7.8, 16.0), (-30.65, -6.22, 15.55), 800, 520, fov=36, rad=2)
    # Panel 3: 45-deg oblique close-up of Baoxia TRUE 3D Stepped Dougong (East ∩ Sec22 1:50!)
    p3 = render(all_cad, (6.5, -10.2, 3.2), (2.0, -5.8, 3.2), 800, 520, fov=38, rad=2)
    # Panel 4: 45-deg oblique close-up of Rear Hall SW Diagonal Ridge 3D Inflated 垂兽 + 仙人走兽!
    p4 = render(all_cad, (-39.5, -20.5, 11.2), (-36.5, -13.5, 8.6), 800, 520, fov=38, rad=2)

    fig = Image.new("RGB", (1600, 1040), (14, 24, 38))
    fig.paste(p1, (0, 0)); fig.paste(p2, (800, 0))
    fig.paste(p3, (0, 520)); fig.paste(p4, (800, 520))
    dr = ImageDraw.Draw(fig)
    dr.text((16, 12), "1. 45-deg Oblique: Rear Hall 3D Baoding (Revolution) + 3D Chiwen (2-View Visual Hull)", fill=(255,230,180))
    dr.text((816, 12), "2. Ultra Close-Up (55-deg Side): 3D Spherical/Urn Baoding Solid (NOT 2D Cutout!)", fill=(255,230,180))
    dr.text((16, 532), "3. 45-deg Oblique: Baoxia TRUE 3D Stepped Dougong (East Y-Z  ∩  Sec22 1:50 X-Z!)", fill=(255,230,180))
    dr.text((816, 532), "4. 45-deg Oblique: Rear Hall Diagonal 3D Inflated Chuishou & Zoushou Sculptures", fill=(255,230,180))

    out_path = os.path.join(OUT_DIR, "05_v3_volumetric_3d_closeups.png")
    fig.save(out_path)
    print("Saved:", out_path)

if __name__ == "__main__":
    main()
