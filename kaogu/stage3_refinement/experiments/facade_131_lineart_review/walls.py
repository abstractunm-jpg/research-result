"""Register the drawing's wall faces to adjacent masonry in the ENU survey."""
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d


def mode(values, expected, search, spacing=.012):
    bins = np.arange(expected-search, expected+search+spacing, spacing)
    counts, _ = np.histogram(values, bins)
    smoothed = gaussian_filter1d(counts.astype(float), 1.5)
    k = int(smoothed.argmax())
    peak = (bins[k]+bins[k+1])/2
    retained = values[abs(values-peak) < .035]
    if len(retained) < 12:
        return None
    return float(np.median(retained)), len(retained), float(np.median(abs(retained-np.median(retained))))


def calibrate(ba, data, models, drawing, axes, pivot, origin, correction):
    # The 4-4 section gives 1970 mm axis-to-platform minus 1420 mm
    # platform-to-outer-skin, with 720 mm between wall faces. The plan
    # traces the same wall skin through the rear hall to both round windows.
    wall_thickness = .720
    side_wall_cad = (18.580 / 2) + (1.970 - 1.420)
    path = Path(ba.DEFAULT_SFM_DIR) / 'points3D.bin'
    points, rgb, tracks = ba.read_points3d_with_tracks_hall(str(path))
    enough = np.fromiter((len(t) >= 3 for t in tracks), bool, len(tracks))
    colors = rgb.astype(float)
    nonwood = (np.ptp(colors, axis=1) < 36) & (colors.mean(axis=1) > 28)
    reddish = (colors[:,0] > colors[:,1] * 1.16) & (colors[:,0] > colors[:,2] * 1.12)
    results = {}
    for g, d in sorted(data[2].items()):
        mesh = models[g]['v']
        east = d['source_elev'] == 'east'
        sign = -1 if d['source_elev'] == 'south' else 1
        axis = 0 if east else 1
        n = sign * axes[axis]
        t = axes[1-axis]
        lo, hi = np.percentile(mesh[:,:2] @ t, [0,100])
        z0, z1 = mesh[:,2].min(), mesh[:,2].max()
        cad_normal = drawing['axis_x_m']['12'] if east else sign * side_wall_cad
        q = pivot.copy()
        q[axis] = cad_normal + correction[axis]
        drawing_plane = float(((q-pivot) @ axes + origin) @ n)
        station, measured = points[:,:2] @ t, points[:,:2] @ n
        lo_depth, hi_depth = (float(x) for x in np.percentile(mesh[:,:2] @ n, [0,100]))
        if east:
            # Rail panels occupy the two end bays of the outer axis-12
            # colonnade. Use the actual adjacent support centers on that axis.
            col_names = [name for name in data[0] if name.startswith('col_baoxia_e12_')]
            cols = sorted((float(models[k]['v'][:,:2].mean(axis=0) @ t), k) for k in col_names)
            mid = (lo+hi)/2
            left = max((p for p in cols if p[0] < mid), default=cols[0])
            right = min((p for p in cols if p[0] > mid), default=cols[-1])
            posts = [(p, k, float(models[k]['v'][:,:2].mean(axis=0) @ n)) for p,k in (left,right)]
            measured_axis = float(np.mean([p[2] for p in posts]))
            local = (station > lo+.16) & (station < hi-.16) & (points[:,2] > z0+.12) & (points[:,2] < z1+.05)
            front = mode(measured[local & enough & reddish], measured_axis+(hi_depth-lo_depth)/2, .14)
            target = measured_axis if front is None else front[0]-(hi_depth-lo_depth)/2
            # The wood face pick may be displaced by a paint chip or a post.
            # Keep the panel attached to the measured column axes in either case.
            target = float(np.clip(target, measured_axis-.055, measured_axis+.055))
            datum = (hi_depth+lo_depth)/2
            basis = {'drawing_sheet':drawing['sources']['东立面'], 'section':'抱厦2-2，⑫轴栏杆两端接柱',
                     'posts':posts, 'measured_support_axis_m':measured_axis, 'red_rail_face_peak':front,
                     'reference':'栏板厚度中线'}
        else:
            side = ((station >= lo-1.25) & (station <= lo-.15)) | ((station >= hi+.15) & (station <= hi+1.25))
            if d['cid'] == 'SJ-39':
                side |= (station >= lo-.45) & (station <= hi+.45) & (points[:,2] < z0-.15)
            local = side & (points[:,2] >= max(.28,z0-.5)) & (points[:,2] <= min(4.20,z1+.32))
            plane = mode(measured[local & enough & nonwood], drawing_plane, .55)
            if plane is None:
                raise ValueError(f'{g}: insufficient measured masonry around the target')
            target = plane[0]
            datum = lo_depth if d['cid'] == 'SJ-39' else hi_depth
            basis = {'drawing_sheet':drawing['sources']['前殿4-4剖面'], 'plan':drawing['sources']['平面'],
                     'dimension_chain_m':[1.970,1.420,.720], 'wall_thickness_m':wall_thickness,
                     'masonry_peak_m_count_mad_m':plane,
                     'reference':'披水后部接墙面' if d['cid']=='SJ-39' else '砖墙洞口最外承口'}
        results[g] = {'normal':n.tolist(), 'tangent':t.tolist(), 'drawing_plane_m':drawing_plane,
                      'measured_plane_m':target, 'old_datum_m':datum, 'delta_depth_cm':(target-datum)*100,
                      'input_depth_range_m':[lo_depth,hi_depth], 'basis':basis}
        print(g, f'CAD {drawing_plane:.3f} surveyed {target:.3f} previous {datum:.3f} Δ {(target-datum)*100:+.1f} cm', flush=True)
    return results
