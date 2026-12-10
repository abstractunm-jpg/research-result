"""Inspect four reported eave assemblies with calibrated multi-view photo crops."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

OUT=Path(__file__).resolve().parent
POLISH=OUT.parent/'v3_depth_tuned_polish'
sys.path.insert(0,str(POLISH))
from polish_support import (ba,ct,CTX,BODY,V3,load_baseline,image_uv,frame_token,
                            font,photo_crop,page,EAST,FRONT_N)
from export_polish import recover_pose,visible_parts
from verify_outputs import center_xy

TARGETS=('SJ-31_east_17','SJ-31_east_19','SJ-33_north_08','SJ-33_north_09')
SOURCES={TARGETS[0]:('0171','0168','0170'), TARGETS[1]:('0171','0168','0170'),
         TARGETS[2]:('0315','0679','0316','0678'), TARGETS[3]:('0320','0673','0319','0671')}
COLORS={'U':'#48efff','L':'#ffce72','S':'#96fe9a','T1':'#e88dea','T2':'#e88dea',
        'B1':'#fff782','B2':'#fff782','C1':'#ff7a94','C2':'#ff7a94','K':'#ffbaec'}


def read_json(p):
    return json.loads(p.read_text())


def inputs(cache):
    all_data=load_baseline(cache)
    geom=ba.load_obj_by_group(POLISH/CTX)
    rep=read_json(POLISH/'v3_depth_tuned_polish_report.json')
    return all_data,geom,rep


def physical_keys(g,obj,templates,columns=None):
    k=g[:5]
    t=templates[k]
    center,scale,R=recover_pose({'gid':g,'v_loc':t['v'],'f':t['f']},obj)
    if k=='SJ-31':
        local={'U':[0,.4525,.3944],'L':[0,.419,.101],'S':[0,.1075,.075],
               'T1':[-.26,.155,0],'T2':[.26,.155,0],
               'B1':[-.26,.155,-.09],'B2':[.26,.155,-.09]}
    else:
        local={'U':[0,.308,.2725],'S':[0,.1075,.095],
               'T1':[-.30,.135,0],'T2':[.30,.135,0],
               'B1':[-.30,.135,-.09],'B2':[.30,.135,-.09],
               'C1':[0,0,-.19],'C2':[0,0,-.40],'K':[0,0,-.09]}
    xyz=np.asarray(list(local.values()))
    xyz[:,:2]=xyz[:,:2]@R
    xyz=xyz*scale+center
    return dict(zip(local,xyz))


def find_photo(g,token,cams,ref,dgs):
    n=[v['im']['name'] for group in ('tr_pk','val_pk') for v in dgs[g][group]
       if frame_token(v['im']['name'])==token]
    if len(n)==1:
        return cams[n[0]]
    ref_n=ref['photo_review'][g]['photo']
    capture=int(ref_n.split('_')[1])
    return cams[min((n for n in cams if frame_token(n)==token),key=lambda n:abs(int(n.split('_')[1])-capture))]


def overlay_points(crop,uv,draw_grid=False):
    im=Image.fromarray(crop.copy())
    dr=ImageDraw.Draw(im)
    w,h=im.size
    if draw_grid:
        # Light dotted grid keeps the physical edges legible.
        for x in range(25,w,25):
            for y in range(0,h,6):dr.point((x,y),fill='#d0c8c7')
            dr.text((x+1,0),str(x),font=font(10),fill='white',stroke_fill='#192630',stroke_width=1)
        for y in range(25,h,25):
            for x in range(0,w,6):dr.point((x,y),fill='#d0c8c7')
            dr.text((0,y+1),str(y),font=font(10),fill='white',stroke_fill='#192630',stroke_width=1)
    for k,(x,y) in uv.items():
        c=COLORS[k]
        dr.ellipse((x-4,y-4,x+4,y+4),outline=c,width=2)
        dr.text((x+5,y-6),k,fill=c,font=font(12,True),stroke_fill='#172128',stroke_width=1)
    return im


def make_probe(cache,tmp):
    data,models,ref=inputs(cache)
    cols,dgs,_,_,_,_,cams,_,_,v3,_,centers,lines,groups=data
    templates={k:ba.load_grouped_dougong_template(ba.DEFAULT_MODELS_DIR,k) for k in ('SJ-31','SJ-33')}
    windows={}
    for g,seq in SOURCES.items():
        body=models[g]
        points=physical_keys(g,body,templates)
        panels=[]
        for token in seq:
            im=find_photo(g,token,cams,ref,dgs)
            _,box,crop=photo_crop(im['name'],cams,[body],None)
            sz=crop.shape[1],crop.shape[0]
            f,l=ct.template_face_labels(g[:5])
            rays=ct.view_samples(im['cam'],box,sz,ct.SAMPLES)
            mask=ct.visible_labels(body,l,im,box,sz,rays,ct.SAMPLES)
            over=ct.draw_visible_contours(crop,mask)
            uv=dict(zip(points,image_uv(np.array(list(points.values())),im,box,sz)))
            left,right=overlay_points(crop,{},True),overlay_points(over,uv)
            panel=Image.new('RGB',(2*sz[0]+10,sz[1]+29),'#122438')
            d=ImageDraw.Draw(panel)
            d.text((5,3),g+' · '+token,font=font(16,True),fill='white')
            panel.paste(left,(0,28));panel.paste(right,(sz[0]+10,28))
            panel.save(tmp/f'{g}-{token}.png')
            windows[g+'/'+token]={'photo':im['name'],'raw_crop_xyxy_px':box,'crop_wh_px':sz,
                  'pred_chip_points':{k:np.round(v,3).tolist() for k,v in uv.items()}}
    (OUT/'photo_windows.json').write_text(json.dumps(windows,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    make_probe(sys.argv[1],Path(sys.argv[2]))
