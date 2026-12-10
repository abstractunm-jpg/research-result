"""Translate the V3 eave rows in their original normal directions."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import pickle
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'full_facade_ba_cad_depth_fusion'))
from fuse import ba, camera_crop, valid_samples, dt_samples
from verify_outputs import seat_mask, center_xy
from render_review import card, page, TYPE_NAMES
import contours as ct

V3 = HERE.parent/'full_facade_ba_cyl_surface_v3'
DRAW = HERE.parent/'dougong_elevation_xyz'
SHEETS = Path('/home/ctq/下载/考古/济南清真南大寺_SfM交接/大殿平立剖图纸')
BODY = 'stage3_ba_facade_refined.obj'
CTX = 'stage3_ba_facade_with_ctx.obj'
REPORT = 'cad_depth_adjustment_report.json'
EAST, SOUTH, NORTH = 'east/baoxia', 'south/baoxia', 'north/baoxia'
FRONT_S, FRONT_N = 'south/front', 'north/front'
CORNERS = {
    'SJ-32_east_26':(EAST,SOUTH), 'SJ-32_east_21':(EAST,NORTH),
    'SJ-35_north_27':(FRONT_N,'west/gable'), 'SJ-35_south_27':(FRONT_S,'west/gable'),
    'SJ-35_north_28':(FRONT_N,'east/gable'), 'SJ-35_south_29':(FRONT_S,'east/gable'),
}
ENDPOINTS = {
    EAST:('SJ-32_east_26','SJ-32_east_21'),
    FRONT_N:('SJ-35_north_27','SJ-35_north_28'),
    FRONT_S:('SJ-35_south_27','SJ-35_south_29'),
    'west/gable':('SJ-35_south_27','SJ-35_north_27'),
    'east/gable':('SJ-35_south_29','SJ-35_north_28'),
}
ROW_NAMES = {EAST:'抱厦东', SOUTH:'抱厦南', NORTH:'抱厦北', FRONT_S:'前殿南', FRONT_N:'前殿北'}
COL_ZONES = {'baoxia_e12':EAST,'front_south':FRONT_S,'front_north':FRONT_N}
FOCUS = ['SJ-30_east_12','SJ-31_east_16','SJ-31_east_20','SJ-31_east_22','SJ-31_north_15',
         'SJ-31_north_18','SJ-32_east_26','SJ-33_north_08','SJ-33_south_12','SJ-35_north_28']
SIX = ['SJ-30_east_12','SJ-31_east_16','SJ-32_east_26','SJ-33_south_12','SJ-34_north_16','SJ-35_north_28']


def read_json(p):
    return json.loads(p.read_text())


def axis_transform(doc):
    a = math.radians(doc['cad_to_enu']['yaw_deg'])
    ax = np.array([[math.cos(a),math.sin(a)],[-math.sin(a),math.cos(a)]])
    return ax,np.asarray(doc['cad_to_enu']['pivot']),np.asarray(doc['cad_to_enu']['translation'][:2])


def printed_dimensions(doc):
    raw = doc['sources']
    plan = raw['平面']
    cross = raw['抱厦3-3剖面']
    front = raw['前殿4-4剖面']
    longcut = str(next(SHEETS.glob('*13.14.32.png')))
    longitudinal = [5.260,5.790,5.230,3.310,3.405,3.815,3.830,3.385,1.170,4.170,1.360]
    across = [3.200,3.870,4.480,3.830,3.200]
    purlins = [1.320,.830,.925,12.550,.930,.830,1.320]
    axis_width = sum(across)
    purlin_width = sum(purlins)
    extra = (purlin_width-axis_width)*.5
    assert np.isclose(axis_width,22.065-1.770-1.715)
    assert np.isclose(axis_width,22.520-2*1.970)
    assert np.isclose(longitudinal[-1],.350/2 + 1.030 + .310/2)
    px_scale = axis_width/(937.5-203.5)
    data = {
        EAST:{'cad_coordinate_m':round(sum(longitudinal),5),'cad_axis':'X',
              'source_files':[plan,longcut],'digit_precision':'printed axis chain',
              'printed_chain_m':longitudinal,'axis_11_to_12_check_m':[.175,1.030,.155],
              'basis_zh':'平面图底部 ①–⑫ 轴距相加。抱厦 2-2 剖面外檐柱在⑫轴，⑪到⑫由两柱半径与柱间净宽复核。'},
        SOUTH:{'cad_coordinate_m':-round(axis_width*.5+extra,5),'cad_axis':'Y',
               'source_files':[cross,plan],'digit_precision':'printed span, symmetric distribution',
               'printed_purlin_span_chain_m':purlins,'printed_axis_span_chain_m':across,
               'total_outward_offset_m':round(2*extra,5),
               'basis_zh':'抱厦 3-3 剖面檐檩铅垂线穿过坐斗，南北檐檩中心距 18.705 m。A–H 为 18.580 m，125 mm 按剖面近似对称两侧分配，单侧 62.5 mm。'},
        NORTH:{'cad_coordinate_m':round(axis_width*.5+extra,5),'cad_axis':'Y',
               'source_files':[cross,plan],'digit_precision':'printed span, symmetric distribution',
               'printed_purlin_span_chain_m':purlins,'printed_axis_span_chain_m':across,
               'total_outward_offset_m':round(2*extra,5),
               'basis_zh':'抱厦 3-3 剖面檐檩铅垂线穿过坐斗，南北檐檩中心距 18.705 m。A–H 为 18.580 m，125 mm 按剖面近似对称两侧分配，单侧 62.5 mm。'},
    }
    for key,direction,axis_px,center_px,section_px in (
        (FRONT_S,-1,937.5,999.5,(476.5,402.4)),(FRONT_N,1,203.5,142.0,(1356.5,1432.5))):
        cantilever = abs(axis_px-center_px)*px_scale
        check = abs(section_px[0]-section_px[1])*(axis_width/(1356.5-476.5))
        data[key]={'cad_coordinate_m':direction*round(axis_width*.5+cantilever,2),'cad_axis':'Y',
                   'source_files':[plan,front],'digit_precision':'printed datum plus image-scale column centre',
                   'printed_axis_to_terrace_m':1.970,'printed_terrace_to_wall_skin_m':1.420,
                   'plan_axis_mark_px':axis_px,'plan_row_column_center_px':center_px,
                   'digitized_axis_to_column_m':round(cantilever,4),
                   'estimated_terrace_edge_to_column_center_m':round(1.970-cantilever,4),
                   'section_4_4_rendered_axis_to_column_check_m':round(check,4),
                   'basis_zh':'平面图与前殿 4-4 剖面标明轴至台基边 1970 mm、台基边至外墙皮 1420 mm。直接标注的尺寸链用于定尺，轴至柱中心按平面同排柱心量读，4-4 剖面独立核对。'}
    return data


def registration(doc, cols, ax, pivot, origin):
    def local(pt):
        return (pt-origin)@ax.T+pivot
    xy = {g:local(center_xy(c['v'])) for g,c in cols.items()}
    axes_y = [doc['axis_y_m'][k] for k in ('B','D','E','G')]
    raw_checks = []
    axis_dx = []
    y_errors = []
    for axis, indices in (('11',range(1,5)),('12',range(2,6))):
        shift_x = []
        for i,y in zip(indices,axes_y):
            name = f'col_baoxia_e{axis}_{i:02d}'
            cad = np.array([doc['axis_x_m'][axis],y])
            x_res,y_res = xy[name]-cad
            raw_checks.append({'column':name,'drawing_xy_m':cad.tolist(),
                               'v3_xy_in_original_cad_m':xy[name].tolist(),
                               'residual_xy_m':[float(x_res),float(y_res)]})
            shift_x.append(x_res)
            y_errors.append(y_res)
        axis_dx.append(float(np.median(shift_x)))
    # Give each east-column line equal weight in the overall X translation.
    # Cross-grid stations B/D/E/G carry only Y and independent of the five target rows.
    shift = np.array([np.mean(axis_dx),np.median(y_errors)])
    return shift,{'method_zh':'使用抱厦⑪、⑫两排 B/D/E/G 八根柱的数值轴网。X 对两排残差各自取中位再等权平均，Y 对八柱残差取中位。保留原 CAD→ENU 偏航，只扣除整体 XY 平移，不动网格方向。',
                  'axis11_axis12_median_residual_x_m':axis_dx,'residual_translation_cad_xy_m':shift.tolist(),
                  'residual_translation_enu_xy_m':(shift@ax).tolist(),'control_columns':raw_checks}


def seat_centers(mesh, inventory, suffix=''):
    labels = {k:seat_mask(k,suffix) for k in ba.DOUGONG_CIDS}
    result = {}
    for g,r in inventory.items():
        f,ids = labels[r['type']]
        group = mesh[g]
        np.testing.assert_array_equal(f,group['f'])
        vs = group['v'][ids]
        bot = vs[:,2].min()
        result[g] = np.r_[center_xy(vs[vs[:,2]<bot+.00003]),bot]
    return result


def fit_eave_lines(centers, inventory, axes):
    outward = {EAST:axes[0], NORTH:axes[1], SOUTH:-axes[1], FRONT_N:axes[1], FRONT_S:-axes[1],
               'west/gable':-axes[0], 'east/gable':axes[0]}
    groups = defaultdict(list)
    for g,r in inventory.items():
        if g not in CORNERS:
            groups[r['facade']+'/'+r['zone']].append(g)
    lines = {}
    for name,n0 in outward.items():
        if name in ENDPOINTS:
            a,b = [centers[g][:2] for g in ENDPOINTS[name]]
            t = b-a
        else:
            k = 'SJ-32_east_21' if name==NORTH else 'SJ-32_east_26'
            a = centers[k][:2]
            local = np.asarray([centers[g][:2]-a for g in groups[name]])
            _,_,vt = np.linalg.svd(local,full_matrices=False)
            t = vt[0]
        t = t/np.linalg.norm(t)
        n = np.array([-t[1],t[0]])
        if n@n0 < 0:
            n = -n
        lines[name] = {'normal':n,'anchor':a,'d':float(a@n)}
    return lines,groups


def solve_shifts(lines, groups, centers, dimensions, axes, pivot, origin, correction):
    shifts = {}
    for row,e in dimensions.items():
        # Compare the parallel translation at the mean along-row station;
        # retain the V3 line angle and all local normal deviations of its members.
        l = lines[row]
        pts = np.array([centers[g][:2] for g in groups[row]])
        midpoint = np.mean(pts,axis=0)
        pn = midpoint + (l['d']-midpoint@l['normal'])*l['normal']
        q = (pn-origin)@axes.T + pivot
        idx = 0 if e['cad_axis']=='X' else 1
        target = q.copy()
        target[idx] = e['cad_coordinate_m'] + correction[idx]
        q_enu = (target-pivot) @ axes + origin
        raw = q.copy()
        raw[idx] = e['cad_coordinate_m']
        raw_world = (raw-pivot)@axes+origin
        shift = float((q_enu-pn)@l['normal'])
        shifts[row] = shift
        e.update({'v3_row_station_coordinate_m':float(q[idx]),
                  'registered_drawing_coordinate_m':float(target[idx]),
                  'uncorrected_absolute_outward_delta_cm':float((raw_world-pn)@l['normal']*100),
                  'outward_delta_cm':shift*100, 'outward_normal_enu_xy':l['normal'].tolist(),
                  'anchor_enu_xy_m':l['anchor'].tolist(),'final_line_distance_to_enu_origin_m':l['d']+shift,
                  'reference_station_enu_xy_m':pn.tolist(),'n_ordinary_dougong':len(pts)})
        print(f"{ROW_NAMES[row]}  CAD {e['cad_coordinate_m']:+.4f} m，V3 {q[idx]:+.4f} m，净法向 {shift*100:+.2f} cm")
    return {**shifts,'west/gable':0.,'east/gable':0.}


def assign(vertices, inventory, base_report, centers, lines, shifts):
    moves, intersections = {}, {}
    for g,r in inventory.items():
        key = r['facade']+'/'+r['zone']
        if g in CORNERS:
            adjacent = CORNERS[g]
            normals = np.array([lines[k]['normal'] for k in adjacent])
            target = np.linalg.solve(normals,[lines[k]['d']+shifts[k] for k in adjacent])
            delta = target-centers[g][:2]
            cross = abs(float(normals[0]@normals[1]))
            intersections[g] = {'adjacent':list(adjacent),'intersection_enu_xy_m':target.tolist(),
                                'delta_enu_mm':(1000*delta).tolist(),
                                'ordinary_row_tangent_delta_mm':float(
                                    1000*delta@np.array([-normals[0,1],normals[0,0]])),
                                'adjacent_line_angle_from_90_deg':math.degrees(math.asin(cross))}
        else:
            delta = shifts[key]*lines[key]['normal']
        moves[g] = np.r_[delta,0.]
    for g,r in base_report['instances'].items():
        if r['kind']=='col' and r['zone'] in COL_ZONES:
            key = COL_ZONES[r['zone']]
            moves[g] = np.r_[shifts[key]*lines[key]['normal'],0.]
    assert set(moves)<=set(vertices) and len(moves)==81
    return moves,intersections


def translated(mesh, moves):
    return {g:(m['v']+moves[g],m['f']) if g in moves else (m['v'],m['f']) for g,m in mesh.items()}


def contacts(v3, new, oldp, newp, v3r):
    pairs = v3r['cylinder_surface_fit']['bearing_columns']
    records = {}
    for g,cg in pairs.items():
        err = []
        for mesh,p in ((v3,oldp),(new,newp)):
            v = mesh[cg]['v']
            top = v[v[:,2]>=v[:,2].max()-.00003]
            err.append(float(np.linalg.norm(center_xy(top)-p[g][:2])*100.))
        records[g] = {'column':cg,'v3_adjusted_xy_cm':err}
    a = np.asarray([r['v3_adjusted_xy_cm'] for r in records.values()])
    assert np.max(np.abs(a[:,0]-a[:,1]))<.15
    return {'pairs':records,'median_xy_cm':np.median(a,axis=0).tolist(),'max_xy_cm':a.max(0).tolist()}


def dt_pairs(a,b,views,detail):
    # Compare the same visible 3D samples on both poses in each held-out window.
    measurements = []
    for v in views:
        x0,y0,z0 = camera_crop(a(v),v)
        x1,y1,z1 = camera_crop(b(v),v)
        keep = valid_samples(x0,y0,z0,v)&valid_samples(x1,y1,z1,v)
        if detail:
            keep &= v['hlr_vis'] > .5
        if np.count_nonzero(keep) < (6 if detail else 4):
            continue
        if detail:
            bins = v['ori_bins'][keep]
            d = [dt_samples(v['raw_dt'],x[keep],y[keep],bins) for x,y in ((x0,y0),(x1,y1))]
        else:
            d = [ba.bilinear_sample(v['raw_dt'][2],x[keep],y[keep]) for x,y in ((x0,y0),(x1,y1))]
        measurements.append([float(np.median(q)) for q in d])
    return measurements


def heldout(old, moves, cols, dgs, base):
    records = {}
    for g,d in base['instances'].items():
        benchmark = d['val_dt_3b_px']
        rec = {'kind':d['kind'],'v3_published_dt_px':benchmark}
        if g not in moves:
            rec.update({'v3_adjusted_common_samples_dt_px':[benchmark,benchmark],'reason':'same geometry'})
        else:
            if d['kind']=='dg':
                q = dgs[g]
                pivot,scale,rot = ba.read_context_pose(q,old[g])
                edges = q['c_pts'].copy()
                edges[:,:2] = edges[:,:2]@rot
                edges = edges * scale + pivot
                results = dt_pairs(lambda v:edges,lambda v:edges+moves[g],q['val_pk'],True)
            else:
                q = cols[g]
                xy = np.array(d['center_3b_xy_m'])
                z0,z1 = q['v_3a'][:,2].min(),q['v_3a'][:,2].max()
                radius = d['diam_final_cm']/200.
                def tangents(v,side):
                    return ba.col_tangent_pts_3d(xy,radius,z0,z1,v['im'],shape='round',n_z=16)[side]
                results = []
                for side in (0,1):
                    results.extend(dt_pairs(lambda v:tangents(v,side),
                                         lambda v:tangents(v,side)+moves[g],q['val_pk'],False))
            rec.update({'v3_adjusted_common_samples_dt_px':
                       np.median(results,axis=0).round(4).tolist() if results else [None,None],
                        'valid_comparison_terms':len(results)})
        records[g] = rec
    stats = {}
    for k in ('all','col','dg','op'):
        values = [r['v3_adjusted_common_samples_dt_px'] for r in records.values()
                  if (k=='all' or r['kind']==k) and r['v3_adjusted_common_samples_dt_px'][0] is not None]
        stats[k] = {'paired_components':len(values),'v3_adjusted_median_px':np.median(values,axis=0).round(3).tolist()}
    return {'summary':stats,'eight_v3_regression_cases':{g:records[g] for g in ba.CONTEXT_REGRESSION_VIEWS},
            'user_focus':{g:records[g] for g in FOCUS},'instances':records,
            'method_zh':'复用 V3 的 192 px 裁框、四方向 Lineart DT 和 HLR。移动件在两种位置均有效的同一组采样点上比较，未动件沿用 V3 分数。V3 已发布中位单独保留。'}


def render(inventory, baseline, adjusted, cameras, base_report, moves, lines):
    labels = {c:ct.template_face_labels(c) for c in TYPE_NAMES}
    (HERE/'cases').mkdir(exist_ok=True)
    def make(g, photo, box=None):
        r = inventory[g]
        k = r['facade']+'/'+r['zone']
        f,l = labels[r['type']]
        np.testing.assert_array_equal(f,baseline[g]['f'])
        delta = float(moves[g][:2] @ lines[k]['normal'] * 100)
        caption = f"沿用 V3 标高与几何    {ROW_NAMES[k]}进深 {delta:+.1f} cm"
        if g in CORNERS:
            caption += '    两道檐线交点'
        return card(g,(baseline[g],adjusted[g]),(l,l),cameras,photo,box,caption,
                    ('原片','原版 V3','V3 + 图纸进深修正'))

    views={}
    for g,r in inventory.items():
        photo = r['previous_photo']
        im,box = make(g,photo,r['photo_comparison_crop'])
        im.save(HERE/'cases'/f'{g}.png',compress_level=4)
        views[g] = {'photo':photo,'crop_xyxy_px':box}
    from PIL import Image
    def cards(ids):
        for g in ids:
            with Image.open(HERE/'cases'/f'{g}.png') as im:
                yield im.copy()

    page(cards(SIX),HERE/'six_type_overview.png','六类斗栱 · V3 图纸进深修正',1060)
    page(cards(FOCUS),HERE/'key_cases.png','用户重点复核 · 原片／V3／进深修正',780,2)
    dual = []
    reference = base_report['corner_hinge']['dualview_review']
    for g,pair in ba.DUALVIEW_DEPTH_PHOTOS.items():
        by_image = {v['photo']:v['box_xyxy_px'] for v in reference[g]['views']}
        for photo in pair:
            im,box = make(g,photo,by_image.get(photo))
            dual.append((im,g,photo,box))
    page((im for im,*_ in dual),HERE/'08_dualview_outer_contours.png',
         '六件双视角 · 原片／原版 V3／图纸进深修正',810,2)

    html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
          '<title>V3 图纸进深修正</title><style>body{margin:0;background:#eef4f9;color:#183047;font:16px system-ui,sans-serif}main{max-width:1300px;margin:auto;padding:20px}details{margin:12px 0;padding:12px;background:white;border:1px solid #cad9e4;border-radius:8px}summary{font-weight:650;cursor:pointer}img{display:block;width:100%;height:auto;margin-top:12px}a{color:#006986}</style><main>',
          '<h1>V3 图纸进深修正</h1><p>左为原片，中为原版 V3，右为图纸进深修正。六角按相邻檐线交点装配。遮挡件用同尺度端视。</p>',
          '<p><a href="key_cases.png">重点件</a> · <a href="six_type_overview.png">六类总览</a> · <a href="08_dualview_outer_contours.png">六件双视角</a> · <a href="drawing_dimension_evidence.png">图纸尺寸依据</a> · '
          f'<a href="{REPORT}">逐排计算与验收</a> · <a href="{CTX}">含上下文 OBJ</a> · <a href="{BODY}">本体 OBJ</a></p>',
          '<p>重点件 '+ ' · '.join(f'<a href="cases/{g}.png">{g}</a>' for g in FOCUS)+'</p>']
    for cid,n in TYPE_NAMES.items():
        keys=[g for g in inventory if g[:5]==cid]
        html.append(f'<details><summary>{cid} {n} · {len(keys)} 件</summary>')
        html.extend(f'<a href="cases/{g}.png"><img src="cases/{g}.png" alt="{g}" loading="lazy"></a>' for g in keys)
        html.append('</details>')
    (HERE/'index.html').write_text('\n'.join(html+['</main></html>']), encoding='utf-8')
    return {'cases':views,'dualview':[{'instance':g,'photo':n,'crop_xyxy_px':b} for _,g,n,b in dual]}


def check_export(old, new, moved, centers_before, centers_after, lines, row_groups, intersections):
    change, rounding, normals, closure = 0,0.,0.,{}
    for g in old:
        a,b = old[g],new[g]
        np.testing.assert_array_equal(a['f'],b['f'])
        np.testing.assert_array_equal(a['v'][:,2],b['v'][:,2])
        if g not in moved:
            np.testing.assert_array_equal(a['v'],b['v'])
        else:
            change += 1
            residual = float(np.abs(b['v']-a['v']-moved[g]).max())
            rounding = max(rounding,residual)
    assert change==81 and rounding<.0000051
    for k,keys in row_groups.items():
        n = lines[k]['normal']
        t = np.array([-n[1],n[0]])
        for g in keys:
            delta = centers_after[g]-centers_before[g]
            normals = max(normals,abs(float(delta[:2]@t)))
    for g,r in intersections.items():
        closure[g] = round(1000*float(np.linalg.norm(centers_after[g][:2]-r['intersection_enu_xy_m'])),5)
    assert normals < .000012 and max(closure.values())<.015
    return {'groups':len(old),'translated_groups':change,'unchanged_groups':len(old)-change,
            'max_rigid_translation_rounding_mm':round(1000*rounding,5),
            'max_ordinary_tangent_drift_mm':round(1000*normals,5),
            'any_vertex_z_changed':False,'corner_closure_mm':closure}


def main(cache):
    with Path(cache).open('rb') as f:
        c,dgs,_,_,split,digest,roof,cameras = pickle.load(f)
    prior = read_json(V3/'stage3_ba_facade_report.json')
    doc = read_json(DRAW/'cad_elevation_dougong_xyz.json')
    axes, pivot, origin = axis_transform(doc)
    inventory = {r['instance']:r for r in doc['instances']}
    base = ba.load_obj_by_group(V3/CTX)
    base_body = ba.load_obj_by_group(V3/BODY)
    centers = seat_centers(base,inventory)
    lines,groups = fit_eave_lines(centers,inventory,axes)
    dimensions = printed_dimensions(doc)
    correction,reg = registration(doc,{k:base[k] for k in c},axes,pivot,origin)
    shifts = solve_shifts(lines,groups,centers,dimensions,axes,pivot,origin,correction)
    moves,intersections = assign(base,inventory,prior,centers,lines,shifts)

    checks = {}
    for tag,mesh,suffix in ((CTX,base,''),(BODY,base_body,'_body')):
        assert len(mesh)==131
        ba.write_grouped_obj(str(HERE/tag),translated(mesh,moves))
        new = ba.load_obj_by_group(HERE/tag)
        before = centers if tag==CTX else seat_centers(mesh,inventory,suffix)
        after = seat_centers(new,inventory,suffix)
        checks[tag] = check_export(mesh,new,moves,before,after,lines,groups,intersections)
        if tag==CTX:
            adjusted, adjusted_centers = new,after

    contact = contacts(base,adjusted,centers,adjusted_centers,prior)
    assert roof==0 and actual_split_checksum(split)==digest==prior['bridge_view_stats']['split_sha256']
    assert sum(k=='tr_pk' for g,k,*_ in split)==1023 and sum(k=='val_pk' for g,k,*_ in split)==416
    scores = heldout(base,moves,c,dgs,prior)
    report = {'method_zh':'以 V3 导出为底稿，纯平移修正五排法向。所有顶点 Z 和各组网格不变。角科落在两条平移后的 V3 相邻檐线交点。两处抱厦角科存在由侧排法向引起的东立面切向变化。',
              'registration':reg,'rows':dimensions,
              'simultaneous_column_rows':COL_ZONES,
              'v3_bridge':{'split_sha256':digest,'train':1023,'holdout':416,'roof_elevation_leaks':roof,'reoptimized':False},
              'corner_intersections':intersections,'column_top_contact':contact,
              'heldout_dt':scores,'geometry_verification':checks,
              'instances':{g:{'enu_translation_mm':(v*1000).round(5).tolist(),
                              **({'initial_seat_enu_m':centers[g].tolist(),
                                  'adjusted_seat_enu_m':adjusted_centers[g].tolist()} if g in inventory else {})}
                           for g,v in moves.items()}}
    p=HERE/REPORT
    p.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('DT',scores['summary'])
    print('contact',contact['median_xy_cm'],contact['max_xy_cm'])
    print('maximum closure',checks[CTX]['corner_closure_mm'])
    review=render(inventory,base,adjusted,cameras,prior,moves,lines)
    report['photo_review']=review
    p.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')


def actual_split_checksum(split):
    return hashlib.sha256(json.dumps(split,separators=(',',':')).encode()).hexdigest()


if __name__=='__main__':
    main(sys.argv[1])
