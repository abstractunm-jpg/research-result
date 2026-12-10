"""Export four photo-based corrections and validate them against the unchanged baseline."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

from four_support import (OUT,POLISH,TARGETS,CTX,BODY,ba,ct,read_json,inputs,
                          image_uv,center_xy,overlay_points,physical_keys,font,page)
from fit_four import COL,line,signed_distance
from export_polish import (dt_on_common_support,input_pose,south_corner_shaft)
from tune_common import VISUAL_HOLDOUT,frame_token

REPORT='four_piece_alignment_report.json'
MAIN={TARGETS[0]:'0171',TARGETS[1]:'0170',TARGETS[2]:'0315',TARGETS[3]:'0320'}
SECOND={TARGETS[0]:'0170',TARGETS[1]:'0171',TARGETS[2]:'0679',TARGETS[3]:'0673'}
# A foreground trunk in 0170 is traced in the original crop. The same
# image-space mask is applied to both overlays; the mesh is unaffected.
TREE={'SJ-31_east_17/0170':[(322,0),(331,0),(331,415),(154,415),(183,349),
                           (205,290),(227,237),(251,179),(281,91)]}


def applied_column_offsets(baseline,fit):
    output={}
    for g,c in COL.items():
        w=baseline[c]['v']
        plane=w[:,2].max()
        upper=w[w[:,2]>=plane-.00003]
        target=np.array(fit[g]['seat_enu_m'])+fit[g]['applied_delta_enu_m']
        output[c]=np.r_[target[:2]-center_xy(upper),target[2]-plane]
    return output


def write_models(fit,col_shift):
    finals={}
    checks={}
    for fname in (CTX,BODY):
        start=ba.load_obj_by_group(POLISH/fname)
        result={}
        for g,m in start.items():
            if g in fit:
                xyz=np.array(fit[g]['applied_delta_enu_m'])
                result[g]=(m['v']+xyz,m['f'])
            elif g in col_shift:
                result[g]=south_corner_shaft(m['v'],col_shift[g])
            else:
                result[g]=(m['v'],m['f'])
        ba.write_grouped_obj(str(OUT/fname),result)
        reread=ba.load_obj_by_group(OUT/fname)
        assert len(reread)==131 and set(reread)==set(start)
        preserved=0
        for g,m in reread.items():
            np.testing.assert_array_equal(m['f'],result[g][1])
            np.testing.assert_allclose(m['v'],result[g][0],atol=.0000051,rtol=0)
            if g not in (*fit,*col_shift):
                np.testing.assert_array_equal(m['v'],start[g]['v'])
                np.testing.assert_array_equal(m['f'],start[g]['f'])
                preserved+=1
        assert preserved==125
        finals[fname]=reread
        checks[fname]={'group_count':131,'groups_equal_to_reviewed_baseline':preserved}
    return finals,checks


def column_checks(start,final,fit,windows,red,cams):
    out={}
    for g,c in COL.items():
        pose=np.array(fit[g]['seat_enu_m'])+fit[g]['applied_delta_enu_m']
        err=[]
        for label,mesh in (('before',start),('after',final)):
            vert=mesh[c]['v']
            z=vert[:,2].max()
            top=vert[vert[:,2]>=z-.00002]
            axis=center_xy(top)
            test=fit[g]['column_axis_fit']['column_world_test_points_m']
            coords=np.c_[np.repeat(axis[None,:],2,axis=0),np.asarray(test)[:,2]]
            values=[]
            for k,r in windows.items():
                if k.startswith(g+'/'):
                    measured=line([r for r in red[k] if r[1]>=310])
                    uv=image_uv(coords,cams[r['photo']],r['raw_crop_xyxy_px'],r['crop_wh_px'])
                    values+=np.abs(signed_distance(uv,measured)).tolist()
            err.append(float(np.mean(values)))
            if label=='after':
                xy_error=float(1000*np.linalg.norm(axis-pose[:2]))
                z_error=float(1000*abs(z-pose[2]))
                diameter=float(2000*np.linalg.norm(top[:,:2]-axis,axis=1).max())
                assert max(xy_error,z_error,abs(diameter-230.))<.025
        out[g]={'column':c,'photo_axis_mean_abs_chip_px_before_and_after':err,
            'column_head_contact_xy_mm':xy_error,'column_head_contact_z_mm':z_error,
            'column_head_diameter_mm':diameter}
    return out


def within_slot(data,start,final,fit):
    _,_,_,_,_,_,cams,inv,v3,ref,prev,centers,lines,groups=data
    out={}
    for g in TARGETS:
        row=inv[g]['facade']+'/'+inv[g]['zone']
        t=np.r_[fit[g]['tangent_xy'],0.]
        axidx=1 if row=='east/baoxia' else 0
        eligible=[v for v in inv if inv[v]['facade']+'/'+inv[v]['zone']==row]
        ordered=sorted(eligible,key=lambda v:inv[v]['cad_xyz_m'][axidx])
        i=ordered.index(g)
        local=ordered[i-1:i+2]
        old_est=np.array([start[v]['v'].mean(axis=0) for v in local])
        corrected=np.array([final[v]['v'].mean(axis=0) for v in local])
        before=np.diff(old_est@t)
        after=np.diff(corrected@t)
        assert np.min(after)>.25,(g,after)
        out[g]={'cad_neighbours':local,'approximate_xy_mesh_center_separation_before_after_cm':
                    [(100*before).tolist(),(100*after).tolist()]}
    return out


def judge_unused(data,before,after,controls):
    cols,dgs,_,split,sha,roof,cams,inv,old,ref,prev,ce,lines,groups=data
    assert Counter(k for _,k,*_ in split)=={'tr_pk':1023,'val_pk':416}
    assert hashlib.sha256(json.dumps(split,separators=(',',':')).encode()).hexdigest()==sha
    mean={g:after[g]['v'].mean(axis=0) for g in inv}
    for g,k,name,_ in split:
        if g in mean:
            direction=cams[name]['C']-mean[g]
            el=np.degrees(np.arcsin(direction[2]/np.linalg.norm(direction)))
            assert el<=-1.+1.e-6,(g,name,el)
    dt={}
    for g in TARGETS:
        d=dgs[g]
        x,y=(input_pose(d,v[g]) for v in (before,after))
        scores={}
        for v in d['val_pk']:
            name=v['im']['name']
            if (g,name) not in controls and frame_token(name) not in VISUAL_HOLDOUT:
                result=dt_on_common_support(x,y,v,True)
                if result is not None:
                    scores[frame_token(name)]=result
        dt[g]={'frames_px':scores,'before_after_median_px':
                np.median(list(scores.values()),axis=0).round(4).tolist() if scores else None}
    return {'split_sha256':sha,'roof_angle_leak':0,'target_holdout_excluding_photo_marks':dt}


def open_original(rec):
    src=cv2.imread(str(Path(ba.DEFAULT_IMG_DIR)/rec['photo']))
    x0,y0,x1,y1=rec['raw_crop_xyxy_px']
    size=tuple(rec['crop_wh_px'])
    return cv2.cvtColor(cv2.resize(src[y0:y1,x0:x1],size,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)


def reviews(data,before,after,fit,windows,marks,red):
    _,_,_,_,_,_,cams,inv,old,ref,prev,ce,lines,groups=data
    panels={}
    point_panels={}
    templates={c:ba.load_grouped_dougong_template(ba.DEFAULT_MODELS_DIR,c) for c in ('SJ-31','SJ-33')}
    for g in TARGETS:
        points=physical_keys(g,before[g],templates)
        for token in (MAIN[g],SECOND[g]):
            k=g+'/'+token
            r=windows[k]
            rgb=open_original(r)
            im=cams[r['photo']]
            crop=r['raw_crop_xyxy_px']
            sz=tuple(r['crop_wh_px'])
            f,l=ct.template_face_labels(g[:5])
            rays=ct.view_samples(im['cam'],crop,sz,ct.SAMPLES)
            images=[rgb]
            for geom in (before,after):
                m=geom[g]
                mask=ct.visible_labels(m,l,im,crop,sz,rays,ct.SAMPLES)
                contour=ct.draw_visible_contours(rgb,mask)
                if k in TREE:
                    trunk=np.zeros(rgb.shape[:2],dtype=np.uint8)
                    cv2.fillPoly(trunk,[np.asarray(TREE[k],dtype=np.int32)],1)
                    contour[trunk!=0]=rgb[trunk!=0]
                images.append(contour)
            plate=Image.new('RGB',(1293,544),'#102132')
            d=ImageDraw.Draw(plate)
            d.text((14,5),g+' · '+token+'_V',font=font(27,True),fill='#f4f8fb')
            d0,t,z=fit[g]['applied_depth_tangent_z_cm']
            d.text((14,43),f"相对上一版    进深 {d0:+.1f} cm    沿檐 {t:+.1f} cm    高度 {z:+.1f} cm",
                   font=font(18),fill='#b5cbda')
            for j,(label,pic) in enumerate(zip(('原片','上一版','本次复修'),images)):
                x=13+424*j
                d.text((x,71),label,font=font(20,True),fill='#e2f4ff' if j<2 else '#81f2dc')
                w,h=sz
                plate.paste(Image.fromarray(pic),(x+(415-w)//2,97+(415-h)//2))
            msg='三栏同裁框'
            if k in TREE:msg+=' · 前景树干对两版按相同范围遮挡'
            d.text((14,515),msg,font=font(15),fill='#a9bdce')
            plate.save(OUT/'cases'/f'{g}_{token}.png',compress_level=4)
            panels[k]=plate
    page([panels[g+'/'+MAIN[g]] for g in TARGETS],OUT/'four_piece_comparison.png',
         '四件复修 · 原片／上一版／本次复修',970,2)
    page([panels[g+'/'+f] for g in TARGETS for f in (MAIN[g],SECOND[g])],OUT/'four_piece_dualview.png',
         '同一构件两视角 · 原片／上一版／本次复修',870,2)


def run(cache):
    data,baseline,prior=inputs(cache)
    fit=read_json(OUT/'fit_candidates.json')
    marks=read_json(OUT/'feature_marks.json')
    red=read_json(OUT/'measured_column_axes.json')
    windows=read_json(OUT/'photo_windows.json')
    (OUT/'cases').mkdir(exist_ok=True)
    columns=applied_column_offsets(baseline,fit)
    models,geometry=write_models(fit,columns)
    revised=models[CTX]
    checks=column_checks(baseline,revised,fit,windows,red,data[6])
    slots=within_slot(data,baseline,revised,fit)
    controls={(k.split('/')[0],w['photo']) for k,w in windows.items() if marks[k] or k in red}
    validation=judge_unused(data,baseline,revised,controls)
    reviews(data,baseline,revised,fit,windows,marks,red)
    out={'edited_instances':list(TARGETS),'synced_columns':list(columns),'geometry':geometry,
         'main_frames':MAIN,'second_frames':SECOND,
         'method_zh':'抱厦东两件用出头、昂嘴和下枋一起调整，局部锁住进深。前殿北两件用相反侧的红柱轴和同一出头调整，按照片作单件进深修正。原来前殿北整排内收 10.38 cm，修正后的两件仍在原 V3 檐线内侧。',
         'offsets':fit,'column_top_checks':checks,'slot_checks':slots,'same_split_check':validation}
    (OUT/REPORT).write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    print('APPLIED', {g:np.round(f['applied_depth_tangent_z_cm'],2).tolist() for g,f in fit.items()})
    print('COLUMNS',checks)
    print('VALIDATION',validation)


if __name__=='__main__':
    run(sys.argv[1])
