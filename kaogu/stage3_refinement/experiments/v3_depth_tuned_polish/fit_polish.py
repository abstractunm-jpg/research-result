"""Refine identified physical slots without changing the five row depth offsets."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares

from polish_support import (OUT, BASE, MANUAL, EAST, FRONT_N, BODY, CTX, ba,
    FEATURES, reviewed, read_json, model_features, image_uv, frame_token, corner_markers)


def tangent_for(n,row):
    t=np.array([-n[1],n[0],0.])
    i=1 if row==EAST else 0
    return t if t[i]>0 else -t


def calib_regular(data,mesh):
    _,_,_,_,_,_,cams,inv,_,ref,prev,centers,lines,groups=data
    windows=read_json(OUT/'photo_pick_windows.json')
    marked={**read_json(OUT/'east_photo_marks.json'),**read_json(OUT/'north_photo_marks.json')}
    by_g=defaultdict(list)
    for key,pts in marked.items():
        g=key.split('/')[0]
        rec=windows[key]
        by_g[g].append((rec['photo'],rec['crop'],pts))
    expected={g for g in groups[EAST] if g[:5]=='SJ-31'}|set(groups[FRONT_N])
    assert expected==set(by_g) and len(expected)==31
    tmpl={k:ba.load_grouped_dougong_template(ba.DEFAULT_MODELS_DIR,k) for k in FEATURES}
    results={}
    for g in sorted(expected):
        k='east/baoxia' if g.startswith('SJ-31') else FRONT_N
        t=tangent_for(lines[k]['normal'],k)
        up=g in {'SJ-31_east_17','SJ-31_east_19'}
        _,points=model_features(g,mesh[g],tmpl)
        observations=by_g[g]
        # A marked tip is compared only to its counterpart in the component's
        # assigned bay. Use a weak 25 cm prior away from that bay, and leave
        # the earlier height unchanged for the pieces without a height request.
        def dxyz(p):
            return t*p[0]+[0,0,p[1] if up else 0.]
        def reprojections(p):
            residual=[]
            for name,box,marks in observations:
                p3=np.asarray([points[f] for f in marks])+dxyz(p)
                delta=image_uv(p3,cams[name],box,(260,260))-np.asarray(list(marks.values()))
                residual.extend(delta.ravel())
            return np.asarray(residual)
        def objective(p):
            prior=np.asarray(p)/([.25,.07] if up else [.25])
            return np.r_[reprojections(p),prior]
        bound=.58 if g in ('SJ-31_east_16','SJ-34_north_16') else .48
        seed=[0.,.04] if up else [0.]
        lo=[-bound,.02] if up else [-bound]
        hi=[bound,.16] if up else [bound]
        fit=least_squares(objective,seed,bounds=(lo,hi),loss='soft_l1',f_scale=7.,x_scale=.12)
        end=dxyz(fit.x)
        assert abs(end[:2]@lines[k]['normal'])<1.e-9
        b0=np.linalg.norm(reprojections(np.zeros(len(seed))).reshape(-1,2),axis=1)
        b1=np.linalg.norm(reprojections(fit.x).reshape(-1,2),axis=1)
        status='front tip partially occluded' if g=='SJ-31_east_22' else 'visible tip in assigned physical slot'
        results[g]={'delta_enu_m':end.tolist(),'d_tangent_plus_east_or_north_cm':float(100*end@t),
                   'dz_cm':float(100*end[2]),'observations':[{'photo':n,'crop_xyxy_px':b,'marks':m} for n,b,m in observations],
                   'manual_tip_mean_position_difference_chip_px':[float(np.mean(v)) for v in (b0,b1)],
                   'evidence_status':status}
        print(g,'T,Z',(100*end@t,100*end[2]),'raw mark errors',np.round([b0.mean(),b1.mean()],2).tolist())
    return results


def fit_south(data,mesh):
    cols,dgs,_,_,_,_,cams,inv,old,ref,prev,centers,lines,groups=data
    original=read_json(BASE/'south_corner_triangulation.json')
    seed=read_json(BASE/'v3_depth_tuned_report.json')
    expected_picks={'SJ-35_south_27':{'0461':(225,125),'0467':(199,124),'0476':(164,126)},
                    'SJ-35_south_29':{'0481':(225,126),'0487':(211,96),'0505':(146,113)}}
    original_turns={}
    for g,r in original.items():
        key=r['landmark']
        world=corner_markers(g,old[g],centers[g],cols,ref)[key]
        d0=np.asarray(seed['instances'][g]['enu_delta_cm'])/100.
        pivot=world+d0
        marks=expected_picks[g]
        assert {k:tuple(v['marked_uv_px']) for k,v in r['frames'].items()}==marks
        cams_records=r['frames']
        def residual(shift):
            return np.concatenate([image_uv((pivot+shift)[None,:],cams[m['image_name']],m['box_xyxy_px'],m['crop_wh_px'])[0]
                                   -marks[i] for i,m in cams_records.items()])
        fit=least_squares(residual,np.zeros(3),loss='soft_l1',f_scale=2.5,x_scale=.08)
        motion=fit.x
        old_err=np.linalg.norm(residual(np.zeros(3)).reshape(-1,2),axis=1)
        new_err=np.linalg.norm(residual(motion).reshape(-1,2),axis=1)
        assert np.mean(new_err)<np.mean(old_err)
        original_turns[g]={'method':'multiview film end center; associated column shift aligned with added context',
            'delta_enu_m':motion.tolist(),'matching_feature':key,'observations':cams_records,
            'purlin_axis_image_difference_px_before_after':[old_err.tolist(),new_err.tolist()]}
        print(g,'XYZ cm',(100*motion).round(3).tolist(),'mean endcap px',[round(float(q.mean()),2) for q in (old_err,new_err)])
    return original_turns


def main(cache):
    data,mesh,prev=reviewed(cache)
    regular=calib_regular(data,mesh)
    south=fit_south(data,mesh)
    results={'ordinary':regular,'south_corner':south}
    (OUT/'polish_photo_fit.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    main(sys.argv[1])
