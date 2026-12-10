"""Move the four reviewed assemblies up and right in their chosen photo views."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'v3_depth_tuned_four_review'
sys.path.insert(0,str(SOURCE))
from four_support import (ba,ct,CTX,BODY,TARGETS,load_baseline,read_json,image_uv,
                          physical_keys,font,page,center_xy)
from export_four import COL,MAIN,SECOND,TREE,open_original

TARGET_UV=np.array([4.,-6.])
REPORT='up_right_report.json'


def adjust(groups,fit,cameras,windows):
    templates={c:ba.load_grouped_dougong_template(ba.DEFAULT_MODELS_DIR,c) for c in ('SJ-31','SJ-33')}
    results={}
    for g in TARGETS:
        spec=fit[g]
        tangent=np.r_[spec['tangent_xy'],0.]
        points=physical_keys(g,groups[g],templates)
        u=points['U']
        def project(pts,token):
            w=windows[f'{g}/{token}']
            return image_uv(pts,cameras[w['photo']],w['raw_crop_xyxy_px'],w['crop_wh_px'])
        def enu(p):
            return p[0]*tangent+[0.,0.,p[1]]
        main=MAIN[g]
        coord=project(u[None,:],main)[0]
        opt=least_squares(lambda p:project((u+enu(p))[None,:],main)[0]-coord-TARGET_UV,
                          [.04,.06],bounds=([-.17,.0001],[.17,.18]),xtol=1e-12,gtol=1e-12)
        assert np.linalg.norm(opt.fun)<1e-5,(g,opt.x,opt.fun)
        shift=enu(opt.x)
        assert shift[2]>0 and abs(shift[:2]@spec['normal_xy'])<1e-9
        check={}
        P=np.array(list(points.values()))
        for token in (main,SECOND[g]):
            a,b=project(P,token),project(P+shift,token)
            ds=b-a
            assert np.all(ds[:,0]>0) and np.all(ds[:,1]<0),(g,token,ds)
            check[token]={'tip_uv_before_px':a[0].tolist(),'tip_uv_after_px':b[0].tolist(),
                          'tip_delta_to_right_down_px':ds[0].tolist(),
                          'all_sample_min_positive_right_up_px':[float(ds[:,0].min()),float(-ds[:,1].max())]}
        results[g]={'shift_enu_m':shift.tolist(),'along_eave_cm':float(opt.x[0]*100),
                    'up_cm':float(opt.x[1]*100),'depth_cm':float(100*shift[:2]@spec['normal_xy']),
                    'projection':check,'main_frame':main}
    return results


def export_models(results):
    columns={col:np.array(results[g]['shift_enu_m']) for g,col in COL.items()}
    checks={}
    final={}
    for tag in (CTX,BODY):
        start=ba.load_obj_by_group(SOURCE/tag)
        target={}
        for name,part in start.items():
            v=part['v']
            if name in results:
                v=v+results[name]['shift_enu_m']
            elif name in columns:
                s=columns[name]
                v=v.copy()
                v[:,:2]+=s[:2]
                z=v[:,2]-v[:,2].min()
                v[:,2]+=s[2]*z/z.max()
            target[name]=(v,part['f'])
        ba.write_grouped_obj(str(HERE/tag),target)
        loaded=ba.load_obj_by_group(HERE/tag)
        assert set(loaded)==set(start) and len(loaded)==131
        edited=set(results)|set(columns)
        for name,part in loaded.items():
            np.testing.assert_array_equal(part['f'],start[name]['f'])
            np.testing.assert_allclose(part['v'],target[name][0],atol=.0000051,rtol=0)
            if name not in edited:
                np.testing.assert_array_equal(part['v'],start[name]['v'])
        contacts={}
        for g,c in COL.items():
            old=start[c]['v']
            v=loaded[c]['v']
            hi=v[:,2].max()
            crown=v[v[:,2]>=hi-.00002]
            cxy=center_xy(crown)
            dia=2000*float(np.linalg.norm(crown[:,:2]-cxy,axis=1).max())
            p=loaded[g]['v']-start[g]['v']
            updated_axis_shift=cxy-center_xy(old[old[:,2]>=old[:,2].max()-.00002])
            e=1000*float(np.linalg.norm(updated_axis_shift-p.mean(axis=0)[:2]))
            dz=1000*float(abs(hi-old[:,2].max()-p[:,2].mean()))
            assert v[:,2].min()==old[:,2].min() and max(e,dz,abs(dia-230.))<.03
            contacts[g]={'shaft_group':c,'crown_diameter_mm':dia,'head_center_motion_difference_mm':e,
                         'head_z_motion_difference_mm':dz}
        checks[tag]={'components':len(loaded),'unchanged_groups':len(start)-len(edited),'columns':contacts}
        final[tag]=loaded
    return final,checks


def render_review(cams,before,after,windows,results):
    (HERE/'cases').mkdir(exist_ok=True)
    cards={}
    for g in TARGETS:
        for token in (MAIN[g],SECOND[g]):
            k=f'{g}/{token}'
            r=windows[k]
            rgb=open_original(r)
            crop=r['raw_crop_xyxy_px']
            size=tuple(r['crop_wh_px'])
            photo=cams[r['photo']]
            _,labels=ct.template_face_labels(g[:5])
            rays=ct.view_samples(photo['cam'],crop,size,ct.SAMPLES)
            layers=[rgb]
            for groups in (before,after):
                visible=ct.visible_labels(groups[g],labels,photo,crop,size,rays,ct.SAMPLES)
                contour=ct.draw_visible_contours(rgb,visible)
                if k in TREE:
                    mask=np.zeros(rgb.shape[:2],dtype='uint8')
                    cv2.fillPoly(mask,[np.asarray(TREE[k],dtype=int).astype('int32')],1)
                    contour[mask!=0]=rgb[mask!=0]
                layers.append(contour)
            card=Image.new('RGB',(1293,544),'#102132')
            d=ImageDraw.Draw(card)
            d.text((14,5),g+' · '+token+'_V',font=font(27,True),fill='#f4f8fb')
            x,y=results[g]['projection'][token]['tip_delta_to_right_down_px']
            d.text((14,43),f"模型抬高 {results[g]['up_cm']:.1f} cm    檐端投影向右 {x:.1f} px、向上 {-y:.1f} px",
                   font=font(18),fill='#b5cbda')
            w,h=size
            for i,(n,layer) in enumerate(zip(('原片','上一版','抬高向右'),layers)):
                p=13+424*i
                d.text((p,71),n,font=font(21,True),fill='#82e9de' if i==2 else '#e7f5fd')
                card.paste(Image.fromarray(layer),(p+(415-w)//2,97+(415-h)//2))
            d.text((13,514),'三栏同裁框'+(' · 同样遮挡树干' if k in TREE else ''),
                   font=font(14),fill='#b4c9d9')
            cards[k]=card
            card.save(HERE/'cases'/f'{g}_{token}.png',compress_level=4)
    page([cards[f'{g}/{MAIN[g]}'] for g in TARGETS],HERE/'four_up_right.png','四件斗栱 · 抬高向右',1000,2)
    page([cards[f'{g}/{token}'] for g in TARGETS for token in (MAIN[g],SECOND[g])],
         HERE/'four_up_right_dualview.png','两视角复核 · 抬高向右',900,2)


def run(cache):
    data=load_baseline(cache)
    _,_,_,split,sha,_,cameras,inventory,*_=data
    base=ba.load_obj_by_group(SOURCE/CTX)
    windows=read_json(SOURCE/'photo_windows.json')
    fit=read_json(SOURCE/'fit_candidates.json')
    results=adjust(base,fit,cameras,windows)
    models,checks=export_models(results)
    after=models[CTX]
    for g in TARGETS:
        r=inventory[g]
        idx=1 if r['facade']=='east' else 0
        ordered=sorted((gg for gg,rr in inventory.items() if
                    (rr['facade'],rr['zone'])==(r['facade'],r['zone'])),
                    key=lambda gg:inventory[gg]['cad_xyz_m'][idx])
        i=ordered.index(g)
        neighbours=ordered[i-1:i+2]
        t=np.r_[fit[g]['tangent_xy'],0.]
        gaps=np.diff([after[n]['v'].mean(axis=0)@t for n in neighbours])
        assert min(gaps)>.25,(g,gaps)
        results[g]['adjacent_slot_spacing_cm']=(gaps*100).tolist()
    for g,group,name,_ in split:
        if g in results:
            v=cameras[name]['C']-after[g]['v'].mean(0)
            assert np.degrees(np.arcsin(v[2]/np.linalg.norm(v)))<=-1.+1e-6
    render_review(cameras,base,after,windows,results)
    report={'baseline':str(SOURCE),'main_camera_directed_target_right_up_px':[4,6],
            'results':results,'verified_models':checks,'original_photo_split_sha256':sha,
            'interpretation_zh':'按四张主视图的右上方向移动刚体，沿檐位移配合升高。沿用上一版四件深度，两根支承柱同步。'}
    (HERE/REPORT).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    for g,r in results.items():
        print(g,'up cm',round(r['up_cm'],2),'t cm',round(r['along_eave_cm'],2),
              'chip movement',r['projection'][MAIN[g]]['tip_delta_to_right_down_px'])
    print('Both 131-group OBJ exports and both camera directions verified.')


if __name__=='__main__':
    run(sys.argv[1])
