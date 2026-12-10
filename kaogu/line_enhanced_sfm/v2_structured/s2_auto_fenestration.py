#!/usr/bin/env python3
"""Detect and lift fenestration from calibrated elevations and a registered SfM cloud."""
import argparse
from dataclasses import dataclass, asdict
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_closing, gaussian_filter1d
from scipy.optimize import linear_sum_assignment

from s1_s2_segment_components import cad_to_enu_np, enu_to_cad_np, register_hires_to_lowres
from common_io import is_foliage_mask, load_binary_ply, write_binary_ply

FACADES = {'south': (1, -1), 'north': (1, 1), 'east': (0, 1), 'west': (0, -1)}
DEFAULT_OUTPUT = Path(__file__).resolve().parent / 'output' / 'auto_fenestration'


@dataclass(frozen=True)
class Drawing:
    gray: np.ndarray
    h_min: float
    z_max: float
    ppm: float

    def metric(self, u, v):
        return self.h_min + u / self.ppm, self.z_max - v / self.ppm

    def pixel(self, h, z):
        return (h - self.h_min) * self.ppm, (self.z_max - z) * self.ppm


@dataclass(frozen=True)
class Opening:
    kind: str
    bounds: tuple
    score: float
    radius: float | None = None
    source: str = 'drawing'

    @property
    def center(self):
        h0, h1, z0, z1 = self.bounds
        return (h0 + h1) / 2, (z0 + z1) / 2


def detect_wall(points, depth_axis, outward):
    """Identify the depth band with the greatest facade coverage, not the most points."""
    projection = np.column_stack((points[:, 1-depth_axis], points[:, 2]))
    depth = points[:, depth_axis] * outward
    if len(points) < 40 or np.ptp(projection[:, 0]) < 1:
        return None
    depth_bins = np.rint(depth / .08).astype(int)
    occupied = np.unique(np.c_[depth_bins, np.floor(projection / [.40, .38]).astype(int)], axis=0)
    bins, counts = np.unique(occupied[:, 0], return_counts=True)
    accum = dict(zip(bins, counts))
    peak = max(bins, key=lambda i: accum.get(i-1, 0) + 2*accum[i] + accum.get(i+1, 0))
    peak_mask = np.abs(depth - peak * .08) <= .10
    if np.unique(np.floor(projection[peak_mask, 0] / .40)).size < 4:
        return None
    return float(np.median(points[peak_mask, depth_axis]))


def detect_circles(drawing):
    """Detect full rims and reject arch segments using directional arc coverage."""
    ppm = drawing.ppm
    smooth = cv2.GaussianBlur(drawing.gray, (5, 5), 1)
    circles = cv2.HoughCircles(smooth, cv2.HOUGH_GRADIENT_ALT, 1.5, max(8, round(.65*ppm)),
                               param1=125, param2=.72, minRadius=round(.40*ppm), maxRadius=round(1.8*ppm))
    if circles is None:
        return []
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    angle = np.linspace(0, 2*np.pi, 72, endpoint=False)
    c, s = np.cos(angle), np.sin(angle)
    offsets = np.arange(-3, 4)[:, None]
    height, width = smooth.shape
    proposals = []
    for u, v, radius in circles[0]:
        if u-radius < 2 or v-radius < 2 or u+radius >= width-2 or v+radius >= height-2:
            continue
        x = np.clip(np.rint(u + (radius + offsets)*c).astype(int), 0, width-1)
        y = np.clip(np.rint(v + (radius + offsets)*s).astype(int), 0, height-1)
        dx, dy = gx[y, x], gy[y, x]
        amplitude = np.hypot(dx, dy)
        aligned = (amplitude > 65) & (np.abs(dx*c + dy*s) > .83*amplitude)
        visible = aligned.any(axis=0)
        score = float(visible.mean())
        if score < .76 or min(p.mean() for p in np.split(visible, 4)) < .60:
            continue
        h, z = drawing.metric(float(u), float(v))
        rm = float(radius) / ppm
        proposals.append(Opening('circle', (h-rm, h+rm, z-rm, z+rm), score, rm))
    return suppress_overlaps(proposals)


def overlap(a, b):
    ax0, ax1, az0, az1 = a.bounds
    bx0, bx1, bz0, bz1 = b.bounds
    area_a = (ax1-ax0)*(az1-az0)
    area_b = (bx1-bx0)*(bz1-bz0)
    inter = max(0., min(ax1,bx1)-max(ax0,bx0))*max(0., min(az1,bz1)-max(az0,bz0))
    return inter / (area_a+area_b-inter), inter / min(area_a, area_b)


def suppress_overlaps(candidates):
    selected = []
    for candidate in sorted(candidates, key=lambda c: (c.kind == 'circle', c.score - .08*(c.radius or 0)), reverse=True):
        if all(overlap(candidate, other)[1] < .66 for other in selected):
            selected.append(candidate)
    return sorted(selected, key=lambda c: c.center[0])


def match_openings(primary, secondary):
    """Associate detections one-to-one in the shared metric elevation coordinates."""
    if not primary or not secondary:
        return {}
    quality = np.array([[overlap(a,b)[0] if a.kind == b.kind else 0. for b in secondary] for a in primary])
    rows, cols = linear_sum_assignment(-quality)
    return {int(i):int(j) for i,j in zip(rows,cols) if quality[i,j] >= .49}


def is_red_wood(colors):
    r, g, b = colors.astype(int).T
    return (r > b + 14) & (r > g + 4) & (r > 40)


def opening_depth(points, colors, opening, depth_axis, outward, wall):
    """Estimate a visible recessed plane or leave its depth unresolved."""
    h, z = points[:, 1-depth_axis], points[:, 2]
    a, b, c, d = opening.bounds
    width, height = b-a, d-c
    recess = (wall-points[:, depth_axis])*outward
    inside = ((h > a+.08*width) & (h < b-.08*width) & (z > c+.08*height) & (z < d-.08*height)
              & (recess >= .13) & (recess <= 1.15))
    if opening.radius is not None:
        hc, zc = opening.center
        inside &= ((h-hc)**2+(z-zc)**2) < (.94*opening.radius)**2
    if inside.sum() < 24:
        return None
    x, y, rd = h[inside], z[inside], recess[inside]
    wood = is_red_wood(colors[inside])
    bins = np.rint(rd / .045).astype(int)
    hw = np.floor((x-a)/(.18*width)).astype(int)
    zh = np.floor((y-c)/(.18*height)).astype(int)
    candidates = []
    for k in np.unique(bins):
        local = abs(bins-k) <= 1
        planar = local & wood if (local & wood).sum() >= 24 else local
        if planar.sum() < 24:
            continue
        h_span = np.ptp(x[planar])/width
        z_span = np.ptp(y[planar])/height
        cells = len(np.unique(np.c_[hw[planar],zh[planar]],axis=0))
        if h_span < .30 or z_span < .32 or cells < 6:
            continue
        score = cells * (1 + .65 * float(wood[planar].mean()))
        candidates.append((score, planar))
    if not candidates:
        return None
    _, planar = max(candidates, key=lambda item: item[0])
    dist = float(np.median(rd[planar]))
    spread = float(np.quantile(rd[planar],.85)-np.quantile(rd[planar],.15))
    if spread > .105:
        return None
    return {'coordinate_m': float(wall-outward*dist), 'recess_m': dist, 'points': int(planar.sum()),
            'depth_spread_m': spread, 'wood_fraction': float(wood[planar].mean())}


def detect_closed_frames(drawing):
    """Trace enclosed, opening-sized regions in the drawing."""
    ink = (drawing.gray < 185).astype(np.uint8)
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    candidates = []
    ppm = drawing.ppm
    for contour, family in zip(contours, hierarchy[0]):
        if family[3] == -1:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)/(w*h)
        if not (.48*ppm <= w <= 5.8*ppm and .68*ppm <= h <= 5.0*ppm and .54 <= area <= .99):
            continue
        left, top = drawing.metric(x, y)
        right, bottom = drawing.metric(x+w-1, y+h-1)
        if bottom < -.25 or top > drawing.z_max-.04:
            continue
        candidates.append(Opening('frame', (left, right, bottom, top), float(.42+.33*area)))
    return candidates


def detect_recessed_frames(drawing, points, colors, depth_axis, outward, wall):
    """Use recessed colour returns to seed spans, then snap their sides to actual drawing strokes."""
    u, z = points[:, 1-depth_axis], points[:, 2]
    recess = (wall - points[:, depth_axis])*outward
    useful = (recess >= .14) & (recess <= .82) & (z > .10) & (z < drawing.z_max-.15) & is_red_wood(colors)
    if useful.sum() < 45:
        return []
    ppm = drawing.ppm
    h0, z0 = drawing.metric(0, drawing.gray.shape[0]-1)
    h1, z1 = drawing.metric(drawing.gray.shape[1]-1, 0)
    horizontal_bins = np.arange(h0, h1+.101, .10)
    vertical_bins = np.arange(z0, z1+.151, .15)
    grid, _, _ = np.histogram2d(u[useful], z[useful], bins=(horizontal_bins, vertical_bins))
    profile = gaussian_filter1d((grid > 0).sum(axis=1).astype(float), 1.65)
    intervals = np.flatnonzero(np.diff(np.r_[False, binary_closing(profile >= 3.3, structure=np.ones(6)), False]))
    ink = (drawing.gray < 185).astype(np.uint8)
    vertical_ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(3, round(.35*ppm)),1), np.uint8))
    horizontal_ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1,max(3, round(.28*ppm))), np.uint8))
    H, W = ink.shape

    def side(profile, pixel, radius):
        start, stop = max(0, int(pixel-radius)), min(len(profile), int(pixel+radius)+1)
        if stop <= start:
            return int(pixel), 0.
        positions = np.arange(start, stop)
        values = profile[start:stop] - .27*np.abs(positions-pixel)/max(1,radius)
        best = start+int(np.argmax(values))
        return best, float(profile[best])

    result = []
    for left, right in zip(intervals[::2], intervals[1::2]):
        lo, hi = horizontal_bins[left], horizontal_bins[right]
        if not .43 <= hi-lo <= 6.2:
            continue
        span = useful & (u >= lo) & (u <= hi)
        if span.sum() < 35:
            continue
        bottom, top = np.quantile(z[span], [.06, .94])
        if top-bottom < .52:
            continue
        x0, y0 = drawing.pixel(lo, top)
        x1, y1 = drawing.pixel(hi, bottom)
        yt, yb = max(0, int(y0)), min(H, int(y1)+1)
        if yt >= yb:
            continue
        by_x = vertical_ink[yt:yb].mean(axis=0)
        x_l, s_l = side(by_x, x0, .60*ppm)
        x_r, s_r = side(by_x, x1, .60*ppm)
        if not .40*ppm <= x_r-x_l <= 6.6*ppm or min(s_l,s_r) < .22:
            continue
        by_y = horizontal_ink[:, x_l:x_r+1].mean(axis=1)
        y_t, s_t = side(by_y, y0, .56*ppm)
        y_b, s_b = side(by_y, y1, .52*ppm)
        if max(s_t,s_b) < .19 or not .55*ppm <= y_b-y_t <= 5.3*ppm:
            continue
        left, top = drawing.metric(x_l,y_t)
        right, bottom = drawing.metric(x_r,y_b)
        score = float(.37+.23*(s_l+s_r)/2+.20*max(s_t,s_b))
        if 0 <= x_l < x_r < W:
            result.append(Opening('frame', (left,right,bottom,top), score, source='drawing_and_sfm'))
    return result


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f'Could not read calibrated drawing {path}')
    return image


def metric_drawing(gray, calibration, limits, ppm):
    h0,h1,z0,z1 = limits
    su = calibration['sign_h'] * ppm/calibration['scale_h']
    sv = ppm/calibration['scale_v']
    affine = np.array([[su,0,-su*calibration['u0']-h0*ppm], [0,sv,z1*ppm-sv*calibration['v0']]])
    W,H = round((h1-h0)*ppm)+1, round((z1-z0)*ppm)+1
    if min(W,H) < 4 or W*H > 16_000_000:
        raise ValueError('Metric raster outside supported dimensions. Supply tighter elevation bounds or lower --pixels-per-meter.')
    rectified = cv2.warpAffine(gray, affine, (W,H), flags=cv2.INTER_LINEAR, borderValue=255)
    for left,right,bottom,top in calibration.get('text_boxes', []):
        x0,x1 = round((left-h0)*ppm),round((right-h0)*ppm)
        y0,y1 = round((z1-top)*ppm),round((z1-bottom)*ppm)
        cv2.rectangle(rectified,(x0,y0),(x1,y1),255,-1)
    return Drawing(rectified,h0,z1,ppm)


def calibrated_scan(scan, reference, calibration):
    scale, dx, dy, ncc = register_hires_to_lowres(scan, reference)
    if ncc < .55:
        return None, ncc
    return {**calibration, 'u0': calibration['u0']*scale+dx, 'v0': calibration['v0']*scale+dy,
            'scale_h': calibration['scale_h']*scale, 'scale_v': calibration['scale_v']*scale}, ncc


def lift_ink(drawing, opening, depth_axis, surface):
    a,b,c,d = opening.bounds
    x0,y0 = map(round,drawing.pixel(a,d))
    x1,y1 = map(round,drawing.pixel(b,c))
    x0,y0 = max(0,x0), max(0,y0)
    x1,y1 = min(x1,drawing.gray.shape[1]-1), min(y1,drawing.gray.shape[0]-1)
    ys,xs = np.nonzero(drawing.gray[y0:y1+1,x0:x1+1] < 185)
    h,z = drawing.metric(xs+x0,ys+y0)
    if opening.radius is not None:
        hm,zm = opening.center
        take = (h-hm)**2+(z-zm)**2 <= (opening.radius+.025)**2
        h,z = h[take],z[take]
    rows = np.empty((len(h),3),np.float32)
    rows[:,1-depth_axis],rows[:,depth_axis],rows[:,2] = h,surface,z
    _,unique = np.unique(np.rint(rows/.018).astype(int),axis=0,return_index=True)
    return rows[np.sort(unique)]


def facade_candidates(drawing, points, colors, axis, outward, wall):
    circles = detect_circles(drawing)
    frames = detect_closed_frames(drawing)
    if wall is not None:
        frames += detect_recessed_frames(drawing, points, colors, axis, outward, wall)
    return suppress_overlaps(circles + frames)


def preview(drawing, candidates, records, facade):
    canvas = cv2.cvtColor(drawing.gray, cv2.COLOR_GRAY2BGR)
    for opening, record in zip(candidates, records):
        verified = record['status'] == 'lifted'
        col = (55,161,23) if verified else (10,104,232)
        x0,y0 = map(round,drawing.pixel(opening.bounds[0],opening.bounds[3]))
        x1,y1 = map(round,drawing.pixel(opening.bounds[1],opening.bounds[2]))
        if opening.radius is None:
            cv2.rectangle(canvas,(x0,y0),(x1,y1),col,2)
        else:
            u,v = map(round,drawing.pixel(*opening.center))
            cv2.circle(canvas,(u,v),round(opening.radius*drawing.ppm),col,2)
        cv2.putText(canvas,record['id'].rsplit('_',1)[-1],(max(0,x0),max(13,y0-4)),
                    cv2.FONT_HERSHEY_SIMPLEX,.43,col,1,cv2.LINE_AA)
    factor = min(1., 1150/canvas.shape[1])
    canvas = cv2.resize(canvas,(round(canvas.shape[1]*factor),round(canvas.shape[0]*factor)))
    result = np.full((canvas.shape[0]+31,1150,3),255,np.uint8)
    result[31:,:canvas.shape[1]] = canvas
    count = sum(r['status']=='lifted' for r in records)
    cv2.putText(result,f'{facade} | {count} SfM-backed / {len(records)} candidates',
                (6,22),cv2.FONT_HERSHEY_SIMPLEX,.58,(35,35,35),1,cv2.LINE_AA)
    return result


def register_facade(name, calibration, directory, scan, cad, rgb, transform, out, ppm, opening_top):
    axis, outward = FACADES[name]
    mid = np.median(cad[:,axis])
    facade_mask = ((cad[:,axis]-mid)*outward > 0) & (cad[:,2] >= -.25) & (cad[:,2] <= opening_top)
    points, colors = cad[facade_mask], rgb[facade_mask]
    if len(points) < 40:
        return {'facade':name,'status':'insufficient_facade_points','candidates':[]}, [], None
    wall_subset = (points[:,2] >= .25) & (points[:,2] <= min(3.8, opening_top))
    wall = detect_wall(points[wall_subset], axis, outward)
    facade_h = points[:,1-axis]
    lower, upper = np.quantile(facade_h,[.015,.985]) + [-.50,.50]
    limits = float(lower),float(upper),-.25,opening_top
    reference_name = directory / calibration['file']
    reference = read_image(reference_name)
    reference_drawing = metric_drawing(reference,calibration,limits,ppm)
    active, extra = reference_drawing, None
    source = reference_name
    ncc = None
    if scan is not None:
        comparison = read_image(scan)
        scan_calibration,ncc = calibrated_scan(comparison,reference,calibration)
        if scan_calibration is not None:
            active = metric_drawing(comparison,scan_calibration,limits,ppm)
            extra = reference_drawing
            source = scan
    candidates = facade_candidates(active,points,colors,axis,outward,wall)
    secondary = facade_candidates(extra,points,colors,axis,outward,wall) if extra is not None else []
    matches = match_openings(candidates,secondary)
    components, records = [], []
    for i, candidate in enumerate(candidates):
        prefix = 'circular_window' if candidate.kind == 'circle' else 'framed_opening'
        cid = f'{prefix}_{name}_auto_{i:02d}'
        evidence = opening_depth(points,colors,candidate,axis,outward,wall) if wall is not None else None
        record = {'id':cid,'geometry':asdict(candidate),'status':'depth_unresolved','depth':evidence,
                  'matched_drawing': str(reference_name) if i in matches else None}
        if i in matches:
            record['matched_bounds'] = secondary[matches[i]].bounds
        records.append(record)
        if evidence is None:
            continue
        cloud_cad = lift_ink(active,candidate,axis,evidence['coordinate_m'])
        if len(cloud_cad) < 35:
            record['status'] = 'insufficient_line_samples'
            continue
        cloud_enu = cad_to_enu_np(cloud_cad,transform)
        color = np.array([225,65,110],np.uint8)
        path = out / 'step2_components' / f'{cid}.npz'
        np.savez_compressed(path,pts_cad=cloud_cad,pts_enu=cloud_enu,color=color)
        bbox = lambda p: [p.min(axis=0).tolist(),p.max(axis=0).tolist()]
        components.append({'comp_id':cid,'family':'planar_fenestration','facade':name,'n_pts':len(cloud_enu),
                           'bbox_enu':bbox(cloud_enu),'bbox_cad':bbox(cloud_cad),'npz':str(path)})
        record['status'] = 'lifted'
    facade_record = {'facade':name,'wall_coordinate_m':wall,'depth_axis':axis,'source_drawing':str(source),
                     'second_scan_ncc':ncc,'candidates':records}
    return facade_record,components,preview(active,candidates,records,name)


def run(config_path, registration_path, scans, out, ppm, opening_top, base_index=None):
    config_path, out = config_path.resolve(),out.resolve()
    cfg = json.loads(config_path.read_text())
    registration = json.loads(registration_path.read_text())
    transform = registration['global_5dof_rtk']
    bbox = cfg['hall_enu_bbox']
    limits = np.array([[bbox[key] for key in ('xmin','ymin','zmin')], [bbox[key] for key in ('xmax','ymax','zmax')]])
    paths = cfg['paths']
    xyz,rgb = load_binary_ply(config_path.parent / paths['sfm_ply'])
    kept = np.all((xyz>=limits[0]) & (xyz<=limits[1]),axis=1) & ~is_foliage_mask(rgb)
    cad, colors = enu_to_cad_np(xyz[kept],transform), rgb[kept]
    if len(cad) < 40:
        raise ValueError('The SfM bounds contain insufficient non-vegetation points.')
    directory = config_path.parent / paths['drawings_dir']
    baseline = json.loads(base_index.read_text()) if base_index else None
    if baseline and baseline['global_tf'] != transform:
        raise ValueError('The base components and SfM registration use different frames.')
    (out/'step2_components').mkdir(parents=True,exist_ok=False)
    rows, components, panels = [], [], []
    for name in FACADES:
        if name not in cfg['drawings']:
            continue
        row, items, panel = register_facade(name,cfg['drawings'][name],directory,scans.get(name),cad,colors,
                                             transform,out,ppm,opening_top)
        rows.append(row)
        components.extend(items)
        if panel is not None:
            panels.append(panel)
        print(f'{name}: {len(items)} lifted from {len(row["candidates"])} drawing candidates',flush=True)
    if baseline:
        inherited = [c for c in baseline['components'] if c['family'] != 'planar_fenestration']
        components = inherited + components
    index = {'global_tf':transform,'total_components':len(components),'components':components}
    (out/'step2_components/index.json').write_text(json.dumps(index,indent=2,allow_nan=False)+'\n')
    (out/'auto_fenestration_report.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    if panels and not cv2.imwrite(str(out/'auto_fenestration_overlay.png'),np.vstack(panels)):
        raise OSError(f'Could not write detection overlay in {out}')
    if components:
        points, colors = [], []
        for component in components:
            with np.load(component['npz']) as data:
                points.append(data['pts_enu'])
                colors.append(np.tile(data['color'],(len(data['pts_enu']),1)))
        name = 'step1_structured_prior.ply' if baseline else 'detected_openings.ply'
        write_binary_ply(str(out/name),np.vstack(points),np.vstack(colors))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True,help='Scene with calibrated elevation images and an SfM cloud.')
    parser.add_argument('--registration',type=Path,required=True,help='JSON containing global_5dof_rtk CAD-to-ENU similarity.')
    parser.add_argument('--scan',action='append',default=[],metavar='FACADE=IMAGE',
                        help='Optional higher-resolution drawing of an already calibrated elevation.')
    parser.add_argument('--output-dir',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--base-index',type=Path,help='Carry non-opening components from an existing Step 2 index.')
    parser.add_argument('--pixels-per-meter',type=float,default=48.)
    parser.add_argument('--opening-top',type=float,default=5.)
    args = parser.parse_args()
    if not 20 <= args.pixels_per_meter <= 160 or not .8 <= args.opening_top <= 30:
        parser.error('Use 20–160 pixels per meter and a positive opening height limit between .8 and 30 m.')
    scans = {}
    for scan in args.scan:
        side,sep,path = scan.partition('=')
        if not sep or side not in FACADES or side in scans or not path:
            parser.error('Each --scan requires a different FACADE=IMAGE.')
        scans[side] = Path(path).resolve()
    cv2.setNumThreads(2)
    run(args.config,args.registration,scans,args.output_dir,args.pixels_per_meter,args.opening_top,args.base_index)
