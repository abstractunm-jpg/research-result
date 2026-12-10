"""Use the same physical purlin cap across different camera positions."""
import json
import sys

import numpy as np
from scipy.optimize import least_squares

from tune_common import HERE, FRONT_S, load_baseline, frame_token, image_uv, photo_crop
from south_sweep import markers, target_records


def main(cache):
    cols,dgs,_,_,_,_,cams,inv,old,ref,prev,centers,lines,_=load_baseline(cache)
    primary={k:(n,b) for _,k,n,b in target_records(prev,cams)}
    n=lines[FRONT_S]['normal']
    along=np.array([n[1],-n[0]])
    if along[0]<0: along*=-1
    reports={}
    input_marks=json.loads((HERE/'south_corner_marks.json').read_text())
    for g,r in input_marks.items():
        features=markers(g,old[g],centers[g],cols,ref)
        start=features[r['landmark']]
        choices={}
        for k,xy in r['marks'].items():
            if k in ('0467','0505'):
                name,box=primary[k]
            else:
                vp=next(v for s in ('tr_pk','val_pk') for v in dgs[g][s] if frame_token(v['im']['name'])==k)
                name,box=vp['im']['name'],vp['box']
            im,box,rgb=photo_crop(name,cams,[old[g]],box)
            choices[k]=(im,box,(rgb.shape[1],rgb.shape[0]),np.array(xy))
        def residual(w, keys):
            return np.concatenate([image_uv(w[None,:],im,b,sz)[0]-xy
                                   for im,b,sz,xy in (choices[k] for k in keys)])
        def fit(keys):
            return least_squares(residual,start,args=(keys,),loss='soft_l1',f_scale=2.5,x_scale=.1).x
        new=fit(choices)
        delta=new-start
        loose=[]
        for k in choices:
            trytwo=fit([q for q in choices if q!=k])-start
            loose.append(float(trytwo[:2]@n*100.))
        reports[g]= {'landmark':r['landmark'],'v3_enu_m':start.tolist(),'triangulated_enu_m':new.tolist(),
                'normal_delta_cm':float(delta[:2]@n*100.),'tangent_delta_cm':float(delta[:2]@along*100.),
                'height_delta_cm':float(delta[2]*100.),
                'with_each_one_view_removed_normal_delta_cm':loose,
                'corrected_reprojection_error_px_by_frame':
                   {k:float(np.linalg.norm(residual(new,[k]))) for k in choices},
                'frames':{k:{'image_name':v[0]['name'],'box_xyxy_px':v[1],'crop_wh_px':v[2],
                             'marked_uv_px':v[3].tolist()} for k,v in choices.items()}}
    print(json.dumps(reports,ensure_ascii=False,indent=2))
    (HERE/'south_corner_triangulation.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main(sys.argv[1])
