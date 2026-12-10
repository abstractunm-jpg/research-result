#!/usr/bin/env python3
"""
Brutal Self-Audit of v4 3D Prior across ALL regions (including previously uninspected North, West,
East Baoxia Dougong, Baoxia Roof Diagonals, Front Hall Xieshan Wings, and Rear Hall East Hips).
"""
import os, math, struct
from PIL import Image, ImageDraw

UPLOAD_DIR = "/home/ctq/.gemini/antigravity/brain/872d00ec-1c95-41c4-ae19-bf4a5bc9a535/.user_uploaded"
DATA_DIR = "/home/ctq/下载/work/cad_pgsr_matching/data"
V4_DIR = "/home/ctq/下载/work/cad_to_3d/output_v4"

CAD_TO_ENU = {"pivot_x": 8.155, "pivot_y": 0.0, "tx": -30.410, "ty": -6.220, "tz": -0.750, "yaw": 1.43, "scale": 0.9950}

def enu_to_cad(xe, ye, ze):
    cy, sy = math.cos(math.radians(-CAD_TO_ENU["yaw"])), math.sin(math.radians(-CAD_TO_ENU["yaw"]))
    inv_s = 1.0 / CAD_TO_ENU["scale"]
    dx, dy = (xe - CAD_TO_ENU["tx"]) * inv_s, (ye - CAD_TO_ENU["ty"]) * inv_s
    return cy*dx - sy*dy + CAD_TO_ENU["pivot_x"], sy*dx + cy*dy + CAD_TO_ENU["pivot_y"], (ze - CAD_TO_ENU["tz"]) * inv_s

def load_ply(path):
    with open(path, "rb") as f:
        n = 0
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex"): n = int(line.split()[-1])
            if line == "end_header": break
        raw = f.read()
    return [struct.unpack_from("<fffBBB", raw, i * 15) for i in range(n)]

def look_at(cam, tgt, up=(0.0,0.0,1.0)):
    fx,fy,fz = tgt[0]-cam[0], tgt[1]-cam[1], tgt[2]-cam[2]
    fn = math.sqrt(fx*fx+fy*fy+fz*fz); fx,fy,fz = fx/fn, fy/fn, fz/fn
    rx,ry,rz = fy*up[2]-fz*up[1], fz*up[0]-fx*up[2], fx*up[1]-fy*up[0]
    rn = math.sqrt(rx*rx+ry*ry+rz*rz); rx,ry,rz = rx/rn, ry/rn, rz/rn
    ux,uy,uz = ry*fz-rz*fy, rz*fx-rx*fz, rx*fy-ry*fx
    return (rx,ry,rz), (ux,uy,uz), (fx,fy,fz)

def render_persp(pts, cam, tgt, W=800, H=480, fov=38.0, bg=(12, 30, 46), rad=1):
    R, U, F = look_at(cam, tgt)
    focal = (W*0.5)/math.tan(math.radians(fov*0.5))
    cx, cy = W*0.5, H*0.5
    im = Image.new("RGB", (W, H), bg); pix = im.load()
    zbuf = [1e9]*(W*H)
    cpx,cpy,cpz = cam; rx,ry,rz = R; ux,uy,uz = U; fx,fy,fz = F
    for x,y,z,r,g,b in pts:
        dx,dy,dz = x-cpx, y-cpy, z-cpz
        zc = dx*fx + dy*fy + dz*fz
        if zc <= 0.3: continue
        xc = dx*rx + dy*ry + dz*rz; yc = dx*ux + dy*uy + dz*uz
        u = int(cx + focal*xc/zc); v = int(cy - focal*yc/zc)
        for dv in range(-rad+1, rad):
            vv = v+dv
            if not (0<=vv<H): continue
            for du in range(-rad+1, rad):
                uu = u+du
                if not (0<=uu<W): continue
                idx = vv*W + uu
                if zc < zbuf[idx]: zbuf[idx] = zc; pix[uu,vv] = (r,g,b)
    return im

def render_top_slice(real_cad, comp_cad, x0, x1, y0, y1, z0, z1, W=800, H=480):
    im = Image.new("RGB", (W, H), (12, 30, 46)); pix = im.load()
    for xc, yc, zc, r, g, b in real_cad:
        if x0<=xc<=x1 and y0<=yc<=y1 and z0<=zc<=z1:
            u = int((xc-x0)/(x1-x0)*(W-1)); v = H-1-int((yc-y0)/(y1-y0)*(H-1))
            pix[u, v] = (230, 230, 235)
    for xc, yc, zc, r, g, b in comp_cad:
        if x0<=xc<=x1 and y0<=yc<=y1 and z0<=zc<=z1:
            u = int((xc-x0)/(x1-x0)*(W-1)); v = H-1-int((yc-y0)/(y1-y0)*(H-1))
            for dv in (-1,0,1):
                for du in (-1,0,1):
                    if 0<=u+du<W and 0<=v+dv<H: pix[u+du, v+dv] = (r, g, b)
    return im

def main():
    gs = load_ply(os.path.join(DATA_DIR, "hall_3dgs_surface.ply"))
    sfm_all = load_ply(os.path.join(UPLOAD_DIR, "media_1796196734422_4e51a91f.ply"))
    sfm = [p for p in sfm_all if -46<=p[0]<=10 and -20<=p[1]<=8 and -3<=p[2]<=18.5]
    wire = load_ply(os.path.join(V4_DIR, "v4_cad_wireframe.ply"))
    comp = load_ply(os.path.join(V4_DIR, "v4_cad_components.ply"))
    merged = sfm + gs + wire + comp

    real_cad = [(*enu_to_cad(x,y,z), r,g,b) for x,y,z,r,g,b in (sfm + gs)]
    comp_cad = [(*enu_to_cad(x,y,z), r,g,b) for x,y,z,r,g,b in comp]

    # --- Quantitative nearest-neighbor audit in CAD space ---
    cell = 0.4
    grid = {}
    for x,y,z,r,g,b in real_cad:
        if g > r + 10 and g > b + 10: continue
        k = (int(math.floor(x/cell)), int(math.floor(y/cell)), int(math.floor(z/cell)))
        grid.setdefault(k, []).append((x,y,z))

    def audit_region(name, filter_fn):
        sub = [p for p in comp_cad if filter_fn(*p)]
        if not sub:
            print(f"  {name:30s}: EMPTY"); return
        step = max(1, len(sub)//600)
        dists = []
        far = 0
        for x,y,z,r,g,b in sub[::step]:
            gx,gy,gz = int(math.floor(x/cell)), int(math.floor(y/cell)), int(math.floor(z/cell))
            best = 1e9
            for ix in range(gx-2, gx+3):
                for iy in range(gy-2, gy+3):
                    for iz in range(gz-2, gz+3):
                        for rx,ry,rz in grid.get((ix,iy,iz), ()):
                            d2 = (rx-x)**2+(ry-y)**2+(rz-z)**2
                            if d2 < best: best = d2
            if best < 1e8:
                d = math.sqrt(best)
                dists.append(d)
                if d > 0.35: far += 1
            else:
                dists.append(1.2)
                far += 1
        dists.sort()
        n = len(dists)
        print(f"  {name:30s} (n={len(sub):6d}) | med={dists[n//2]*100:4.1f}cm  p90={dists[int(n*0.9)]*100:5.1f}cm  >35cm={far*100.0/n:4.1f}%")

    print("=== QUANTITATIVE SELF-AUDIT OF EVERY v4 REGION AGAINST REAL 3DGS+SfM ===")
    audit_region("South Wall (blue)",           lambda x,y,z,r,g,b: b>200 and y<-9.0 and 0.5<z<4.2)
    audit_region("North Wall (blue)",           lambda x,y,z,r,g,b: b>200 and y>9.0 and 0.5<z<4.2)
    audit_region("West Wall (blue)",            lambda x,y,z,r,g,b: b>200 and x<-0.3 and abs(y)<9.5 and 0.5<z<4.2)
    audit_region("South Rear Cols (red)",       lambda x,y,z,r,g,b: r>180 and g<80 and x<17 and y<-10.2 and 0.5<z<4.5)
    audit_region("North Rear Cols (red)",       lambda x,y,z,r,g,b: r>180 and g<80 and x<17 and y>10.2 and 0.5<z<4.5)
    audit_region("South Front Cols (red)",      lambda x,y,z,r,g,b: r>180 and g<80 and 18<x<35 and y<-10.2 and 0.5<z<4.5)
    audit_region("North Front Cols (red)",      lambda x,y,z,r,g,b: r>180 and g<80 and 18<x<35 and y>10.2 and 0.5<z<4.5)
    audit_region("West Gallery Cols (red)",     lambda x,y,z,r,g,b: r>180 and g<80 and x<-1.2 and 0.5<z<4.5)
    audit_region("East Baoxia Cols (red)",      lambda x,y,z,r,g,b: r>180 and g<80 and x>40.0 and 0.5<z<3.8)
    audit_region("Baoxia 3D Dougong (gold)",    lambda x,y,z,r,g,b: r>220 and g>150 and x>39.8 and 3.8<z<4.8)
    audit_region("Rear 4 Hip Beasts (pink)",    lambda x,y,z,r,g,b: r>180 and b>150 and x<20 and z<14.2)
    audit_region("Front Xieshan Beasts (pink)", lambda x,y,z,r,g,b: r>180 and b>150 and 18<x<36 and z<10.5)
    audit_region("Baoxia Diag Beasts (pink)",   lambda x,y,z,r,g,b: r>180 and b>150 and x>36 and z<9.0)
    audit_region("Rear Baoding+Chiwen (pink)",  lambda x,y,z,r,g,b: r>180 and b>150 and x<12 and z>=14.2)
    audit_region("Front Main Ridge (pink)",     lambda x,y,z,r,g,b: r>180 and b>150 and 24<x<29 and z>=10.7)

    # --- 6-Panel Visual Stress Test ---
    # 1. North Rear + Front Wall & Columns top-down slice
    p1 = render_top_slice(real_cad, comp_cad, -2.5, 35.0, 8.8, 12.0, 1.0, 2.8)
    # 2. West Wall + West Columns top-down slice (rotated: X on horiz [-3.2, 0.8], Y on vert [-11.8, +11.8])
    p2 = render_top_slice(real_cad, comp_cad, -3.2, 0.8, -11.8, 11.8, 1.0, 2.8)
    # 3. East Baoxia Columns + 3D Dougong + Stairs top-down slice (Z=0.5..4.7, X in [38.5, 45.5], Y in [-11.5, 11.5])
    p3 = render_top_slice(real_cad, comp_cad, 38.5, 45.5, -11.5, 11.5, 0.8, 4.6)
    # 4. Baoxia Roof + 2 East Diagonal Ridges (check +0.74m / +1.05m fit!)
    p4 = render_persp(merged, (12.0, -24.0, 9.5), (1.0, -6.0, 5.5), 800, 480, fov=40)
    # 5. Front Hall SE Xieshan Wing + Rear Hall SE Hip Close-Up!
    p5 = render_persp(merged, (-8.0, -28.0, 11.5), (-13.0, -15.5, 7.5), 800, 480, fov=38)
    # 6. East Baoxia 3D Dougong & Front Porch Oblique Close-Up (against real 3DGS+SfM)!
    p6 = render_persp(merged, (10.5, -15.5, 3.8), (1.8, -5.8, 3.2), 800, 480, fov=38)

    fig = Image.new("RGB", (1600, 1440), (12, 30, 46))
    fig.paste(p1, (0, 0));    fig.paste(p2, (800, 0))
    fig.paste(p3, (0, 480));  fig.paste(p4, (800, 480))
    fig.paste(p5, (0, 960));  fig.paste(p6, (800, 960))
    dr = ImageDraw.Draw(fig)
    dr.text((14, 10),  "1. AUDIT North Wall & North Cols (Z=1..2.8m, Rear+Front)", fill=(255,230,150))
    dr.text((814, 10), "2. AUDIT West Wall & West Cols (Z=1..2.8m, X=[-3.2..0.8])", fill=(255,230,150))
    dr.text((14, 490), "3. AUDIT East Baoxia Cols + 3D Dougong + Stairs (Z=0.8..4.6m)", fill=(255,230,150))
    dr.text((814, 490),"4. AUDIT Baoxia Roof & 2 East Diagonal Ridges (Check Fit!)", fill=(255,230,150))
    dr.text((14, 970), "5. AUDIT Front Hall SE Xieshan Wing & Rear Hall SE Hip", fill=(255,230,150))
    dr.text((814, 970),"6. AUDIT East Baoxia 3D Dougong & Front Porch vs Real 3DGS+SfM", fill=(255,230,150))
    out_p = os.path.join(V4_DIR, "v4_self_audit_6panels.png")
    fig.save(out_p)
    print("Saved 6-panel self-audit:", out_p)

if __name__ == "__main__":
    main()
