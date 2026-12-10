"""Fit drawing-seeded tangential positions and row heights to the V3 Lineart views."""
from collections import defaultdict
import json
import math
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from prepare_views import ba, HERE

DRAWING = HERE.parent / 'dougong_elevation_xyz'
V3 = HERE.parent / 'full_facade_ba_cyl_surface_v3'
MANUAL = HERE.parent / 'manual_corner_alignment'
BODY = 'stage3_ba_facade_refined.obj'
CONTEXT = 'stage3_ba_facade_with_ctx.obj'
REPORT = 'stage3_ba_facade_report.json'
REVIEW = {'0309_V.JPG', '0688_V.JPG', '0499_V.JPG'}
OBSCURED = {'SJ-32_east_21', 'SJ-30_east_18'}
CORNER_COLUMNS = {'SJ-32_east_26': 'col_baoxia_e12_01', 'SJ-32_east_21': 'col_baoxia_e12_06'}
N_ROUND = 192


def row_key(r):
    return r['facade'], r['zone']


def camera_crop(points, vp):
    u, v, z = ba.project_pts_pinhole(points, vp['im'])
    return ((u - vp['box'][0]) * vp['sx'], (v - vp['box'][1]) * vp['sy'], z)


def valid_samples(x, y, z, vp):
    return ((z > .5) & (x >= 1) & (x < N_ROUND-1) & (y >= 1) & (y < N_ROUND-1) &
            (ba.bilinear_sample(vp['vis'], x, y) > .5))


def dt_samples(grid, x, y, bins):
    result = np.empty_like(x)
    for idx, layer in enumerate(grid):
        m = bins == idx
        if m.any():
            result[m] = ba.bilinear_sample(layer, x[m], y[m])
    return result


def prepare_dougong(drawing, templates, dgs, camera_yaw):
    models, used_training, excluded = {}, [], []
    for g, r in drawing.items():
        template = templates[r['type']]
        normal = r['orientation_outward_in_enu']
        corner = r['type'] in ba.CORNER_CIDS
        init = np.array(r['enu_xyz_m'])
        def rotate(v):
            return ba.apply_dg_rot_xy(v, normal, corner)[0]
        edges = rotate(template['c_pts'])
        tangent = rotate(template['c_tang'])
        verts = rotate(template['v'])
        body = rotate(template['v_body'])
        t = camera_yaw[1] if r['facade'] == 'east' else camera_yaw[0]
        shots = []
        for view in dgs[g]['tr_pk']:
            photo = view['im']['name']
            if g in OBSCURED or photo[-10:] in REVIEW:
                excluded.append((g, photo, 'obscured' if g in OBSCURED else 'fixed_review'))
                continue
            u, v, z = camera_crop(edges + init, view)
            u1, v1, _ = camera_crop(edges + init + .05*tangent, view)
            bins = np.rint(np.arctan2(v1-v,u1-u)/(math.pi/4)).astype(int) % 4
            visible = ba.compute_hlr_crease_visibility(
                verts+init, template['f'], edges+init, view['im'], view['box'], tol_m=.08)
            mask = valid_samples(u, v, z, view) & (visible > .5)
            if np.count_nonzero(mask) < 6:
                excluded.append((g, photo, 'insufficient_visible_CAD_edges'))
                continue
            used_training.append((g, photo))
            shots.append((view, edges[mask], bins[mask], template['c_weights'][mask]))
        models[g] = dict(initial=init, tangent=t, verts=verts, body=body, template=template,
                         edges=edges, shots=shots, row=row_key(r), corner=corner)
    assert not any(photo[-10:] in REVIEW for _, photo in used_training)
    return models, used_training, excluded


def fit_row(members, models, row):
    eligible = [g for g in members if models[g]['shots']]
    movable = {g: i+1 for i, g in enumerate(g for g in eligible if not models[g]['corner'])}
    n = len(movable) + 1
    start = np.zeros(n)
    if not eligible:
        return {g: models[g]['initial'].copy() for g in members}, 0., []

    point_count = {g: sum(len(p[1]) for p in models[g]['shots']) for g in eligible}
    shot_count = {g: len(models[g]['shots']) for g in eligible}
    structure = lil_matrix((n + sum(point_count.values()), n), dtype=np.int8)
    structure[:n, :] = np.eye(n, dtype=np.int8)
    i = n
    for g in eligible:
        sl = slice(i, i+point_count[g])
        structure[sl, 0] = 1
        if g in movable:
            structure[sl, movable[g]] = 1
        i += point_count[g]

    def pivot(x, g):
        m = models[g]
        p = m['initial'].copy()
        p[2] += x[0]
        if g in movable:
            p[:2] += m['tangent'] * x[movable[g]]
        return p

    costs = []
    bounds = np.asarray([.20]+[.25]*(n-1))
    for sig in (10., 5., 2., 0.):
        def objective(x):
            res = [x / np.r_[.135, np.full(n-1, .14)]]
            for g in eligible:
                for view, edges, bins, weight in models[g]['shots']:
                    xpix, ypix, z = camera_crop(edges+pivot(x,g),view)
                    grids = view['pyr'][sig] if sig else view['raw_dt']
                    dist = dt_samples(grids, xpix, ypix, bins)
                    # Fit the fixed set of visible CAD edges. Penalize leaving
                    # the view continuously so mask boundaries cannot trap the solve.
                    margin = np.maximum.reduce([1-xpix, xpix-(N_ROUND-2),
                                                1-ypix, ypix-(N_ROUND-2), 0*xpix])
                    visibility = ba.bilinear_sample(view['vis'], xpix, ypix)
                    dist += margin + 3.*(1.-visibility)
                    relative = np.sqrt(weight) / math.sqrt(max(1., shot_count[g] / 3.))
                    res.append(dist * relative / (1.8 + .25 * sig))
            return np.concatenate(res)

        initial_cost = np.square(objective(start)).mean()
        result = least_squares(objective, start, jac_sparsity=structure.tocsr(),
                               bounds=(-bounds,bounds), loss='soft_l1', f_scale=1.5,
                               x_scale=.05, max_nfev=44)
        start = result.x
        costs.append({'lineart_blur_px':sig,'initial_mse':float(initial_cost),
                      'final_mse':float(np.square(result.fun).mean()),
                      'cost':float(result.cost),'nfev':result.nfev})
    print(f' {row} Z={100*start[0]:+.2f} cm | {len(eligible)} photo-supported | {len(movable)} free tangent', flush=True)
    return {g: pivot(start,g) for g in members}, float(start[0]), costs


def fit_all(drawing, models, axes):
    by_row = defaultdict(list)
    for g, r in drawing.items():
        by_row[row_key(r)].append(g)
    solved, stats, details = {}, {}, {}
    for key, members in sorted(by_row.items()):
        final, dz, costs = fit_row(members, models, key)
        solved.update(final)
        n = axes[0] if key[0] == 'east' else axes[1]
        normal, tangent = [], []
        for g in members:
            delta = final[g]-models[g]['initial']
            normal.append(float(delta[:2]@n))
            tangent.append(abs(float(delta[:2]@models[g]['tangent'])))
        assert max(np.abs(normal)) < 1e-7 and max(tangent) <= .250001
        stats['/'.join(key)] = {
            'count':len(members), 'row_z_shift_cm':round(100*dz,3),
            'max_abs_normal_shift_cm':round(100*max(np.abs(normal)),7),
            'median_abs_tangent_shift_cm':round(100*float(np.median(tangent)),3),
            'max_abs_tangent_shift_cm':round(100*max(tangent),3),
            'trainable_members':sum(bool(models[g]['shots']) for g in members)}
        details['/'.join(key)] = costs
    return solved, stats, details


def replace_column(old, target, dims):
    # Use the original base and shaft, move its vertical axis as a whole, and
    # blend from the shaft radius to the drawing diameter at the bearing.
    v = old['v'].copy()
    lo, hi = v[:,2].min(), v[:,2].max()
    rings = np.unique(v[:,2])
    assert len(rings) >= 2
    # The stable lowest ring defines the original vertical axis.
    foot = v[v[:,2] <= lo + .00005]
    center = .5*(foot[:,:2].min(0)+foot[:,:2].max(0))
    upper = v[:,2] >= hi-.00005
    xy = v[:, :2] - center
    top_center = .5*(v[upper,:2].min(0)+v[upper,:2].max(0))
    xy[upper] = v[upper,:2] - top_center
    radius = np.max(np.linalg.norm(xy[upper],axis=1))
    radius_cad = dims['column_d'] / 2000.
    start = hi + dims['column_z'][0]/1000.
    w = np.clip((v[:,2]-start)/(hi-start),0.,1.)
    v[:,:2] = xy * (1 + w * (radius_cad/radius-1))[:,None] + target[:2]
    top = target[2]+dims['column_z'][1]/1000.
    v[:,2] += (top-hi)*(v[:,2]-lo)/(hi-lo)
    return {'v':v,'f':old['f']}, float(top), radius_cad


def evaluate_detail(item, points):
    scores = []
    for vp in item['val_pk']:
        u, v, z = camera_crop(points, vp)
        valid = valid_samples(u,v,z,vp)
        valid &= vp['hlr_vis'] > .5
        if np.count_nonzero(valid) >= 6:
            scores.append(np.median(dt_samples(vp['raw_dt'],u[valid],v[valid],vp['ori_bins'][valid])))
    return float(np.median(scores)) if scores else None


def evaluate_column(item, mesh, reference_center):
    scores = []
    zmin,zmax = mesh['v'][:,2].min(),mesh['v'][:,2].max()
    for vp in item['val_pk']:
        tangents = ba.col_tangent_pts_3d(reference_center, item['r_cad'], zmin, zmax,
                       vp['im'], shape=item['shape'], yaw_rad=0., n_z=16)
        for points in tangents:
            u,v,z = camera_crop(points,vp)
            valid = valid_samples(u,v,z,vp)
            if np.count_nonzero(valid) >= 4:
                scores.append(np.median(ba.bilinear_sample(vp['raw_dt'][2],u[valid],v[valid])))
    return float(np.median(scores)) if scores else None


def aggregate_dt(records):
    groups = {'all':records.values()}
    groups.update({kind:[r for r in records.values() if r['kind']==kind] for kind in ('col','dg','op')})
    result = {}
    for kind, items in groups.items():
        paired = [r['heldout_dt_px'] for r in items if all(v is not None for v in r['heldout_dt_px'])]
        result[kind] = {'paired_components':len(paired), 'v3_drawing_fusion_px':np.median(paired,axis=0).round(3).tolist()}
    return result


def main(cache):
    t0 = time.monotonic()
    with Path(cache).open('rb') as f:
        cols,dgs,ops,bears,split,digest,roof,cameras = pickle.load(f)
    source = json.loads((DRAWING/'cad_elevation_dougong_xyz.json').read_text())
    drawing = {r['instance']:r for r in source['instances']}
    base_report = json.loads((V3/REPORT).read_text())
    assert base_report['cylinder_surface_fit']['bearing_columns'] == bears
    bears.update(CORNER_COLUMNS)
    assert len(bears)==18 and len(set(bears.values()))==18
    assert set(drawing)==set(dgs) and len(dgs)==63 and len(cols)==50 and len(ops)==18
    angle = math.radians(source['cad_to_enu']['yaw_deg'])
    axes = np.array([[math.cos(angle),math.sin(angle)],[-math.sin(angle),math.cos(angle)]])
    templates = {cid:ba.load_grouped_dougong_template(ba.DEFAULT_MODELS_DIR,cid) for cid in ba.DOUGONG_CIDS}
    models, used_training, removed_training = prepare_dougong(drawing,templates,dgs,axes)
    poses, rows, stages = fit_all(drawing,models,axes)
    base_ctx = ba.load_obj_by_group(V3/CONTEXT)
    base_body = ba.load_obj_by_group(V3/BODY)
    pure_ctx = ba.load_obj_by_group(DRAWING/'facade_dougong_drawing_with_ctx.obj')
    ctx, body = dict(base_ctx), dict(base_body)
    instances = {}
    contacts = {}
    for g, m in models.items():
        p = poses[g]
        f, fb = m['template']['f'], m['template']['f_body']
        for output,v,faces in ((ctx,m['verts'],f),(body,m['body'],fb)):
            indices, local = np.unique(faces, return_inverse=True)
            output[g] = {'v':v[indices]+p,'f':local.reshape(-1,3)}
        np.testing.assert_array_equal(pure_ctx[g]['f'], ctx[g]['f'])
        np.testing.assert_allclose(pure_ctx[g]['v'], ctx[g]['v']-(p-m['initial']), atol=.000006, rtol=0)
        d = dgs[g]
        before = evaluate_detail(d,m['initial']+m['edges'])
        after = evaluate_detail(d,p+m['edges'])
        v3dt = base_report['instances'][g]['val_dt_3b_px']
        delta = p-m['initial']
        instances[g] = {'kind':'dg','type':drawing[g]['type'],'row':'/'.join(m['row']),
            'cad_seed_enu_m':m['initial'].tolist(),'fusion_enu_m':p.tolist(),
            'delta_enu_mm':(delta*1000).round(3).tolist(),
            'tangent_delta_mm':round(1000*float(delta[:2]@m['tangent']),3),
            'training_views':len(m['shots']), 'n_val':len(d['val_pk']),
            'heldout_dt_px':[v3dt,before,after]}
        if g in bears:
            cg = bears[g]
            dims = m['template']['meta']['cad_context_mm']
            fitted, top, radius = replace_column(base_body[cg],p,dims)
            ctx[cg] = body[cg] = fitted
            upper = fitted['v'][fitted['v'][:, 2]>=top-.00005]
            center = .5*(upper[:,:2].max(0)+upper[:,:2].min(0))
            initial_col, _, _ = replace_column(base_body[cg],m['initial'],dims)
            records = [base_report['instances'][cg]['val_dt_3b_px'],
                       evaluate_column(cols[cg],initial_col,m['initial'][:2]),
                       evaluate_column(cols[cg],fitted,center)]
            instances[cg] = {'kind':'col','bearing':g,'head_diameter_mm':radius*2000,
                         'heldout_dt_px':records,'bearing_enu_m':[float(center[0]),float(center[1]),top]}
            contacts[g] = {'column':cg, 'center_error_mm':float(np.linalg.norm(center-p[:2])*1000),
                           'z_error_mm':abs(float(upper[:,2].max())-top)*1000}
    for g in (*cols,*ops):
        if g not in instances:
            old = base_report['instances'][g]
            instances[g] = {'kind':old['kind'],'heldout_dt_px':[old['val_dt_3b_px']]*3}
    assert len(ctx)==len(body)==len(instances)==131
    for basename, meshes in ((CONTEXT,ctx),(BODY,body)):
        ba.write_grouped_obj(str(HERE/basename), {g:(m['v'],m['f']) for g,m in meshes.items()})
    corners = {}
    for g in sorted(q for q,m in models.items() if m['corner']):
        corners[g] = {'axis_intersection_error_mm':float(np.linalg.norm((poses[g]-models[g]['initial'])[:2])*1000),
                      'axes':'row and gable' if g.startswith('SJ-35') else 'east and return eave'}
    for g in ('SJ-35_north_28','SJ-32_east_26'):
        manual_old = np.asarray(drawing[g]['previous_enu_xyz_m'])
        corners[g]['manual_enu_m'] = manual_old.tolist()
        corners[g]['fusion_minus_manual_enu_mm'] = ((poses[g]-manual_old)*1000).round(2).tolist()
    renormalized_leaks = []
    for gid, photo in used_training:
        vec = cameras[photo]['C'] - (models[gid]['verts'].mean(axis=0)+poses[gid])
        if np.degrees(np.arcsin(vec[2]/np.linalg.norm(vec))) > -1.+1e-6:
            renormalized_leaks.append((gid,photo))
    assert not renormalized_leaks, renormalized_leaks
    report = {'method':'Hard CAD depth and corner XY; photo Lineart for five row heights and single-instance tangent.',
          'source_cad_transform':source['cad_to_enu'], 'camera_k1':list(cameras.values())[0]['cam']['k1'],
          'camera_fixed':True,'ffd':False,'column_tilt_fitted':False,
          'split':{'reference_sha256':digest,'train':1023,'holdout':416,'roof_leaks':roof,
                   'global_review_photo_exclusions':sorted(REVIEW),'used_dougong_training':len(used_training),
                   'removed_dougong_train_records':removed_training,'used_dougong_training_records':used_training},
          'rows':rows,'solve_stages':stages,'metrics':aggregate_dt(instances),
          'heldout_order':['Cylinder-Surface V3','drawing depth and CAD pose','fusion'],
          'heldout_definition':'V3 192px split and oriented Lineart DT. DG evaluated at their CAD orientation. Associated columns are scored on shaft tangents below the CAD head. Unchanged groups reuse V3 DT.',
          'fixed_review_eight':{g:instances[g]['heldout_dt_px'] for g in ba.CONTEXT_REGRESSION_VIEWS},
          'contact':contacts,'corners':corners,'instances':instances,'seconds':round(time.monotonic()-t0,1)}
    (HERE/REPORT).write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:report[k] for k in ('metrics','fixed_review_eight','corners','seconds')},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main(sys.argv[1])
