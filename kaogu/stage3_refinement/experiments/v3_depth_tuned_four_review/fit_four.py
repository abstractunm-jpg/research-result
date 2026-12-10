"""Fit paired body tips, lower beam traces and the north column axes."""
import json
import sys

import numpy as np
from scipy.optimize import least_squares

from four_support import (ba,OUT,TARGETS,EAST,FRONT_N,read_json,inputs,physical_keys,image_uv,center_xy,recover_pose)

COL={'SJ-33_north_08':'col_front_north_04','SJ-33_north_09':'col_front_north_03'}


def line(v):
    p=np.array(v,float)
    mean=p.mean(axis=0)
    _,_,right=np.linalg.svd(p-mean,full_matrices=False)
    n=np.array([-right[0,1],right[0,0]])
    return mean,n


def signed_distance(p, observed_line):
    a,n=observed_line
    return (p-a)@n


def measure_axis(g,model,recs,observed,cams,n,t):
    verts=model[COL[g]]['v']
    z0,z1=verts[:,2].min(),verts[:,2].max()
    xy=center_xy(verts[verts[:,2]>=z1-.00002])
    views={k:line([r for r in points if r[1]>=310]) for k,points in observed.items() if k.startswith(g+'/')}
    pp=np.c_[np.repeat(xy[None,:],2,axis=0),[z1-.21,z1-.64]]
    def err(q):
        vec=np.r_[q[0]*n+q[1]*t,0.]
        errors=[]
        for key,ax in views.items():
            rec=recs[key]
            uv=image_uv(pp+vec,cams[rec['photo']],rec['raw_crop_xyxy_px'],rec['crop_wh_px'])
            errors.extend(signed_distance(uv,ax))
        return np.array(errors)
    free=least_squares(err,[0.,0.],bounds=(-.35,.35),loss='soft_l1',f_scale=3.).x
    locked=least_squares(lambda q:err([0.,q[0]]),[0.],bounds=(-.35,.35),loss='soft_l1',f_scale=3.).x
    return {'xy_m':xy.tolist(),'depth_tangent_m':free.tolist(),'locked_tangent_m':float(locked[0]),
            'mean_errors_base_locked_free_px':[float(np.mean(np.abs(err(x)))) for x in ([0,0],[0,locked[0]],free)],
            'column_world_test_points_m':pp.tolist()}


def main(cache):
    data,meshes,rep=inputs(cache)
    _,_,_,_,_,_,cams,inv,v3,ref,prev,centers,lines,groups=data
    recs=read_json(OUT/'photo_windows.json')
    marks=read_json(OUT/'feature_marks.json')
    red=read_json(OUT/'measured_column_axes.json')
    templates={c:ba.load_grouped_dougong_template(ba.DEFAULT_MODELS_DIR,c) for c in ('SJ-31','SJ-33')}
    out={}
    for g in TARGETS:
        row=EAST if g.startswith('SJ-31') else FRONT_N
        n=lines[row]['normal']
        t=np.array([-n[1],n[0]])
        if t[1 if row==EAST else 0]<0:t*=-1
        points=physical_keys(g,meshes[g],templates)
        axis=measure_axis(g,meshes,recs,red,cams,n,t) if g in COL else None
        tmp=templates[g[:5]]
        seat=recover_pose({'gid':g,'v_loc':tmp['v'],'f':tmp['f']},meshes[g])[0]
        selected={k:r for k,r in recs.items() if k.startswith(g+'/')}
        def delta(x):return np.r_[n*x[0]+t*x[1],x[2]]
        def residual(x,prior=True,centered=False):
            pos=delta(x)
            res=[]
            for k,r in selected.items():
                mark=marks[k]
                im=cams[r['photo']]
                uv=image_uv(np.array(list(points.values()))+pos,im,r['raw_crop_xyxy_px'],r['crop_wh_px'])
                uv=dict(zip(points,uv))
                for name,a in mark.items():
                    if name=='beam':
                        ax=line(a)
                        res.extend(signed_distance(np.array([uv['T1'],uv['T2']]),ax)/7.)
                    else:
                        res.extend((uv[name]-a)/5.)
                if k in red:
                    rowline=line([r for r in red[k] if r[1]>=310])
                    c=np.array(axis['column_world_test_points_m'])
                    if centered:
                        c[:,:2]=seat[:2]
                    c[:,:2]+=pos[:2]
                    cv=image_uv(c,im,r['raw_crop_xyxy_px'],r['crop_wh_px'])
                    res.extend(signed_distance(cv,rowline)/2.5)
            if prior:
                res.extend(np.asarray(x)/[.16,.18,.17])
            return np.array(res)
        rigid=least_squares(residual,np.zeros(3),bounds=([-.20,-.22,-.22],[.20,.22,.22]),
                            loss='soft_l1',f_scale=1.5,x_scale=.06).x
        locked=least_squares(lambda q:residual([0,*q]),np.zeros(2),bounds=(-.22,.22),
                             loss='soft_l1',f_scale=1.5,x_scale=.06).x
        locks=np.r_[0.,locked]
        fitted=least_squares(lambda q:residual(q,centered=True),rigid,
            bounds=([-.20,-.22,-.22],[.20,.22,.22]),loss='soft_l1',f_scale=1.5,x_scale=.06).x if axis else locks
        print(g,'free and locked cm',np.round(rigid*100,2),np.round(locks*100,2))
        print('  red line',axis)
        print('  normalized RMS 0/locked/free',[(residual(q,False)**2).mean()**.5 for q in (np.zeros(3),locks,rigid)])
        out[g]={'depth_outward_and_tangent_cm_free':(100*rigid).tolist(),
                'depth_tangent_z_cm_locked':(100*locks).tolist(),
                'delta_locked_enu_m':delta(locks).tolist(),'delta_free_enu_m':delta(rigid).tolist(),
                'applied_depth_tangent_z_cm':(100*fitted).tolist(),'applied_delta_enu_m':delta(fitted).tolist(),
                'result_feature_rms_base_after':[
                    float((residual(np.zeros(3),False)**2).mean()**.5),
                    float((residual(fitted,False,centered=axis is not None)**2).mean()**.5)],
                'seat_enu_m':seat.tolist(),
                'normal_xy':n.tolist(),'tangent_xy':t.tolist(),'column_axis_fit':axis}
    (OUT/'fit_candidates.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main(sys.argv[1])
