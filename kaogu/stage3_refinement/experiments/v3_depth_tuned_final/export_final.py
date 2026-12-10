"""Export the locked-depth eaves and validate the original V3 split."""
from collections import Counter
from html.parser import HTMLParser
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from tune_common import (HERE, ba, ct, V3, PREVIOUS, BODY, CTX, NORTH, SOUTH, EAST,
    FRONT_N, FRONT_S, ROW_NAMES, CORNERS, COL_ZONES, VISUAL_HOLDOUT, load_baseline,
    locked_shifts, assign, center_xy, frame_token, photo_crop, source_poses,
    template_poses, camera_crop, valid_samples, dt_samples, page, card, seat_centers)
from render_review import TYPE_NAMES

REPORT='v3_depth_tuned_report.json'
FOCUS=('SJ-31_north_11','SJ-31_north_15','SJ-31_north_18',
       'SJ-31_south_10','SJ-31_south_13','SJ-31_south_14','SJ-35_south_27',
       'SJ-35_south_29','SJ-33_south_12','SJ-34_north_20')
SIX=('SJ-30_east_12','SJ-31_north_11','SJ-32_east_26','SJ-33_south_12','SJ-34_north_20','SJ-35_south_29')
MANUAL_REFERENCE=('SJ-35_north_28','SJ-32_east_26')


def read_json(path):
    return json.loads(path.read_text())


def move_column(verts,shift):
    v=verts.copy()
    v[:,:2]+=shift[:2]
    span=np.ptp(v[:,2])
    # Preserve the foot Z, the original shaft radii, and a vertical axis.
    v[:,2]+=shift[2]*(v[:,2]-v[:,2].min())/span
    return v


def finalize_motion(old,inv,ref,prev,centers,lines,shifts,cal,fit):
    moves, intersections=assign(old,inv,ref,centers,lines,shifts)
    ordinary=0
    for row,d in fit.items():
        for g,pose in d['changes'].items():
            assert g not in CORNERS
            vec=np.asarray(pose['enu_addition_m'])
            assert abs(vec[:2]@lines[row]['normal'])<1e-9
            moves[g]+=vec
            ordinary+=1
    # The same Z adjustment as the south view controls, independent of depth.
    for g,r in inv.items():
        if r['facade']=='south' and r['zone']=='front':
            moves[g][2]+=cal['v3_relative_south_row_z_cm']/100.
    # East camera-reviewed corners retain the V3 height. A return wall only
    # moves the adjacent corner by the offset needed at the intersection.
    pairs=ref['cylinder_surface_fit']['bearing_columns']
    for g,c in pairs.items():
        moves[c]=moves[g].copy()
    for g,p in inv.items():
        key=p['facade']+'/'+p['zone']
        que=CORNERS.get(g,(key,))
        for row in que:
            assert abs(moves[g][:2]@lines[row]['normal']-shifts[row])<1e-8
    assert ordinary==21 and len(pairs)==16
    return moves,intersections


def export_obj(tag,moves,inv):
    baseline=ba.load_obj_by_group(V3/tag)
    parts={}
    for g,p in baseline.items():
        motion=moves.get(g)
        if motion is None or np.linalg.norm(motion)<=1e-8:
            v=p['v']
        elif g in inv:
            v=p['v']+motion
        else:
            v=move_column(p['v'],motion)
        parts[g]=(v,p['f'])
    ba.write_grouped_obj(str(HERE/tag),parts)
    after=ba.load_obj_by_group(HERE/tag)
    assert set(after)==set(baseline) and len(after)==131
    untouched=0
    for g,p in after.items():
        np.testing.assert_array_equal(p['f'],baseline[g]['f'])
        np.testing.assert_allclose(p['v'],parts[g][0],atol=0.0000051,rtol=0)
        if np.array_equal(p['v'],baseline[g]['v']):
            untouched+=1
    return after,untouched


def same_samples(view,points,detail):
    components=[camera_crop(q,view) for q in points]
    keep=np.logical_and.reduce([valid_samples(x,y,z,view) for x,y,z in components])
    if detail:
        keep&=view['hlr_vis']>.5
    if keep.sum()<(6 if detail else 4):
        return None
    n=view['ori_bins'][keep] if detail else None
    return [float(np.median(dt_samples(view['raw_dt'],x[keep],y[keep],n) if detail else
                   ba.bilinear_sample(view['raw_dt'][2],x[keep],y[keep]))) for x,y,_ in components]


def heldout_scores(cols,dgs,ref,old,prev,moves):
    points=source_poses(old,dgs)
    out={}
    mask_view=lambda v:frame_token(v['im']['name']) not in VISUAL_HOLDOUT
    for g,d in ref['instances'].items():
        a=np.asarray(prev['instances'].get(g,{}).get('enu_translation_mm',[0,0,0]))/1000
        b=moves.get(g,np.zeros(3))
        kind=d['kind']
        terms=[]
        item=dgs.get(g,cols.get(g))
        if kind=='op' or (not np.any(a) and not np.any(b)):
            s=d['val_dt_3b_px']
            out[g]={'kind':kind,'scores_px':[s]*3,'method':'unchanged'}
            continue
        if kind=='dg':
            pt,_=template_poses(item,points[g])
            for v in item['val_pk']:
                if not mask_view(v): continue
                y=same_samples(v,(pt,pt+a,pt+b),True)
                if y is not None: terms.append(y)
        else:
            center=np.asarray(d['center_3b_xy_m'])
            z0,z1=item['v_3a'][:,2].min(),item['v_3a'][:,2].max()
            radius=d['diam_final_cm']/200
            for v in item['val_pk']:
                if not mask_view(v): continue
                curves=[ba.col_tangent_pts_3d(center+m[:2],radius,z0,z1+m[2],v['im'],shape='round',n_z=16)
                         for m in (np.zeros(3),a,b)]
                for x in zip(*curves):
                    y=same_samples(v,x,False)
                    if y is not None: terms.append(y)
        out[g]={'kind':kind,'scores_px':np.median(terms,axis=0).round(4).tolist() if terms else [None]*3,
                'common_camera_terms':len(terms)}
    groups={}
    for k in ('all','dg','col','op'):
        a=[r['scores_px'] for r in out.values() if (k=='all' or r['kind']==k) and r['scores_px'][0] is not None]
        groups[k]={'paired_components':len(a),'v3_previous_final_median_px':np.median(a,axis=0).round(3).tolist()}
    return {'components':out,'summary':groups,'focus':{g:out[g] for g in FOCUS},
            'order':['V3','V3 图纸进深修正','本轮进深精调'],
            'method_zh':'使用原 V3 留出裁框和同组可见采样，三个姿态在共同有效点上计分。定深控制片和指定复核片不计入。'}


def check_geometry(old,new,oldp,newp,moves,ref,inv,lines,shifts):
    depth=[]
    closure={}
    for g,q in newp.items():
        r=inv[g]
        row=r['facade']+'/'+r['zone']
        if g in CORNERS:
            close=np.array([q[:2]@lines[key]['normal']-lines[key]['d']-shifts[key] for key in CORNERS[g]])
            closure[g]=1000*float(np.linalg.norm(close))
        else:
            depth.append(1000*abs((q-oldp[g])[:2]@lines[row]['normal']-shifts[row]))
    assert max(closure.values())<.02 and max(depth)<.02
    pairs={}
    for g,c in ref['cylinder_surface_fit']['bearing_columns'].items():
        vals=[]
        for mesh,piv in ((old,oldp),(new,newp)):
            v=mesh[c]['v']
            top=v[v[:,2]>=v[:,2].max()-.000025]
            xy=center_xy(top)
            vals.append((100*float(np.linalg.norm(piv[g][:2]-xy)),
                         100*float(piv[g][2]-top[:,2].max())))
        pairs[g]={'column':c,'v3_to_final_xy_cm':[u[0] for u in vals],'v3_to_final_seat_minus_column_z_cm':[u[1] for u in vals]}
    te=np.array([r['v3_to_final_xy_cm'] for r in pairs.values()])
    assert np.max(np.abs(te[:,1]-te[:,0]))<.002
    seat_radius={}
    for g,p in inv.items():
        diameter={'SJ-30':310,'SJ-32':310,'SJ-33':230,'SJ-35':230}.get(p['type'])
        if diameter is None:
            continue
        f,ls=ct.template_face_labels(p['type'])
        ids=np.unique(f[ls==1])
        l=new[g]['v'][ids]
        mm=2000*float(np.linalg.norm(l[:,:2]-center_xy(l),axis=1).max())
        assert abs(mm-diameter)<.04
        seat_radius[g]={'nominal_mm':diameter,'verified_mm':round(mm,4)}
    return {'max_ordinary_lock_error_mm':max(depth),'six_corner_closure_mm':closure,
            'column_top_contact':{'n':len(pairs),'pairs':pairs,
                                  'v3_final_median_xy_cm':np.median(te,axis=0).tolist(),
                                  'v3_final_max_xy_cm':te.max(0).tolist()},
            'dg_column_head_diameters':seat_radius}


def render_all(inv,old,new,cams,prev,report):
    labels={c:ct.template_face_labels(c) for c in TYPE_NAMES}
    (HERE/'cases').mkdir(exist_ok=True)
    def make(g,name,box):
        k=inv[g]['facade']+'/'+inv[g]['zone']
        data=report['instances'][g]
        row=report['rows'][k]
        f,l=labels[g[:5]]
        np.testing.assert_array_equal(new[g]['f'],f)
        caption=f"{ROW_NAMES[k]}进深 {row['normal_delta_cm']:.1f} cm    高度 {data['delta_z_cm']:+.1f} cm"
        if g not in CORNERS:
            caption+=f"    沿檐 {data['along_row_delta_cm']:+.1f} cm"
        else:
            caption+='    两线交点'
        return card(g,(old[g],new[g]),(l,l),cams,name,box,caption,('原片','原版 V3','本轮进深精调'))
    cases={}
    for g in inv:
        v=prev['photo_review']['cases'][g]
        im,b=make(g,v['photo'],v['crop_xyxy_px'])
        im.save(HERE/'cases'/f'{g}.png',compress_level=4)
        cases[g]={'photo':v['photo'],'crop_xyxy_px':b}
    def cases_images(ids):
        for g in ids:
            with Image.open(HERE/'cases'/f'{g}.png') as im:
                yield im.copy()
    page(cases_images(SIX),HERE/'six_type_overview.png','六类斗栱 · 本轮进深精调',1060)
    page(cases_images(FOCUS),HERE/'key_cases.png','重点原片 · V3 与本轮进深精调',780,2)
    dual=[]
    for entry in prev['photo_review']['dualview']:
        g,v,b=entry['instance'],entry['photo'],entry['crop_xyxy_px']
        im,box=make(g,v,b)
        dual.append(im)
    page(dual,HERE/'08_dualview_outer_contours.png','六件双视角 · 原片／原版 V3／本轮',810,2)
    # 0467, 0505, 0473, and 0481 were held aside for choosing the depth.
    controls=[]
    for fk,entry in report['front_south_calibration']['crops'].items():
        q=next(name for name in cams if frame_token(name)==fk)
        controls.append(make(entry['instance'],q,entry['box_xyxy_px'])[0])
    page(controls,HERE/'front_south_controls.png','前殿南 · 定深原片最终叠图',890,2)
    return cases


def make_index(inv):
    head='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V3 分排进深精调</title><style>body{margin:0;background:#eef4f9;color:#183047;font:16px system-ui,sans-serif}main{max-width:1300px;margin:auto;padding:20px}details{margin:12px 0;padding:12px;background:white;border:1px solid #cad9e4;border-radius:8px}summary{font-weight:650;cursor:pointer}img{display:block;width:100%;height:auto;margin-top:12px}a{color:#006986}</style><main>
<h1>V3 分排进深精调</h1><p>左为原片，中为原版 V3，右为本轮。遮挡件用同尺度模型端视。</p>
<p><a href="front_south_depth_sweep.png">前殿南扫深度</a> · <a href="front_south_controls.png">前殿南最终叠图</a> · <a href="wall_detail_anchors.png">墙排取点</a> · <a href="key_cases.png">重点件</a> · <a href="six_type_overview.png">六类总览</a> · <a href="08_dualview_outer_contours.png">六件双视角</a> · <a href="v3_depth_tuned_report.json">验收报告</a> · <a href="stage3_ba_facade_with_ctx.obj">含上下文 OBJ</a> · <a href="stage3_ba_facade_refined.obj">本体 OBJ</a></p>'''
    html=[head]
    html.append('<p>重点件 '+ ' · '.join(f'<a href="cases/{g}.png">{g}</a>' for g in FOCUS)+'</p>')
    for cid,n in TYPE_NAMES.items():
        ids=[g for g in inv if g[:5]==cid]
        html.append(f'<details><summary>{cid} {n} · {len(ids)} 件</summary>')
        html.extend(f'<a href="cases/{g}.png"><img src="cases/{g}.png" alt="{g}" loading="lazy"></a>' for g in ids)
        html.append('</details>')
    (HERE/'index.html').write_text('\n'.join([*html,'</main></html>']))


def main(cache):
    cols,dgs,_,split,sha,roof,cams,inv,old,ref,prev,pivots,lines,_=load_baseline(cache)
    cal=read_json(HERE/'south_sweep_result.json')
    fit=read_json(HERE/'row_fits_final.json')
    shifts=locked_shifts(prev,cal['v3_relative_chosen_cm']/100.)
    assert all(x<=0 for x in shifts.values()) and cal['v3_relative_chosen_cm']<0
    mask={(g,n) for g,k,n,_ in split if k=='val_pk'}
    train={(g,n) for g,k,n,_ in split if k=='tr_pk'}
    used={(g,n) for r in fit.values() for g,q in r['changes'].items() for n in q['training_photo_names']}
    assert not (used&mask) and used<=train
    assert not any(frame_token(n) in VISUAL_HOLDOUT for _,n in used)
    assert Counter(k for g,k,*_ in split)=={'tr_pk':1023,'val_pk':416} and roof==0
    assert hashlib.sha256(json.dumps(split,separators=(',',':')).encode()).hexdigest()==sha
    moves,target=finalize_motion(old,inv,ref,prev,pivots,lines,shifts,cal,fit)
    new,copies=export_obj(CTX,moves,inv)
    body,copies_body=export_obj(BODY,moves,inv)
    newp=seat_centers(new,inv)
    reloaded_body_seats=seat_centers(body,inv,'_body')
    for g,p in newp.items():
        np.testing.assert_allclose(p,pivots[g]+moves[g],atol=.000013,rtol=0)
        np.testing.assert_allclose(p,reloaded_body_seats[g],atol=.000013,rtol=0)
    geometry=check_geometry(old,new,pivots,newp,moves,ref,inv,lines,shifts)
    metrics=heldout_scores(cols,dgs,ref,old,prev,moves)
    rows={}
    for k in ROW_NAMES:
        ords=[g for g,r in inv.items() if g not in CORNERS and r['facade']+'/'+r['zone']==k]
        xy=lines[k]['normal']
        t=np.array([xy[1],-xy[0]])
        if t[0]<0:t*=-1
        values=[100*abs(float(moves[g][:2]@t)) for g in ords]
        rows[k]={'normal_delta_cm':100*shifts[k],
                 'ordinary_dougong_row_height_delta_cm':100*float(np.median([moves[g][2] for g in ords])),
                 'ordinary_abs_tangent_median_max_cm':[float(np.median(values)),max(values)]}
    inventory={}
    for g,r in inv.items():
        k=r['facade']+'/'+r['zone']
        n=lines[k]['normal']
        t=np.array([n[1],-n[0]])
        if t[0]<0:t*=-1
        inventory[g]={'enu_delta_cm':(moves[g]*100).round(5).tolist(),'delta_z_cm':float(moves[g][2]*100),
                     'along_row_delta_cm':float(moves[g][:2]@t*100)}
    report={'rows':rows,'instances':inventory,'front_south_calibration':cal,'training_refinements':fit,
            'held_out_DT':metrics,'checks':geometry,'corner_intersections':target,
            'bridge':{'split_sha256':sha,'train_reference':1023,'holdout_reference':416,'roof_leaks':roof,
                      'used_training_bracket_views':len(used),'control_frames_removed_from_training_and_heldout_DT':sorted(VISUAL_HOLDOUT),
                      'manual_wall_marks_all_target_training':True},
            'obj':{'with_context_groups':len(new),'body_groups':len(body),
                   'groups_exactly_equal_to_V3':[copies,copies_body]},
            'scope_zh':'抱厦东全排延用 V3；两角水平位置由相邻两道线决定。抱厦两角保持 V3 标高。前殿北普通斗栱用抱厦同一训练轮廓方法并同步柱，北角保留 V3 标高。前殿南按两角多视角标高共同下调，但沿檐沿用 V3。'}
    (HERE/REPORT).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('Depth and refinement',json.dumps(rows,ensure_ascii=False),flush=True)
    print('DT',metrics['summary'],flush=True)
    print('Contact',geometry['column_top_contact']['v3_final_median_xy_cm'],
          geometry['column_top_contact']['v3_final_max_xy_cm'],'closure',geometry['six_corner_closure_mm'],flush=True)
    report['photo_reviews']=render_all(inv,old,new,cams,prev,report)
    make_index(inv)
    (HERE/REPORT).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('Exported 131-group body/context and 63 photographic review cards.',flush=True)


if __name__=='__main__':
    main(sys.argv[1])
