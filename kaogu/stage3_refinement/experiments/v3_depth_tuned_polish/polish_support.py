"""Read the reviewed pose, source image frames, and shared projection routines."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

OUT=Path(__file__).resolve().parent
BASE=OUT.parent/'v3_depth_tuned_final'
MANUAL=OUT.parent/'manual_corner_alignment'
sys.path.insert(0,str(BASE))
from tune_common import (ba, ct, V3, DRAW, BODY, CTX, FRONT_N, FRONT_S, EAST, CORNERS,
    load_baseline, locked_shifts, frame_token, image_uv, font, photo_crop, page)
from south_sweep import markers as corner_markers
from fuse import camera_crop, valid_samples, dt_samples
from render_review import TYPE_NAMES

BASE_REPORT=BASE/'v3_depth_tuned_report.json'
REPORTED=('SJ-31_east_10','SJ-31_east_11','SJ-31_east_14','SJ-31_east_15',
          'SJ-31_east_16','SJ-31_east_17','SJ-31_east_19','SJ-32_east_26',
          'SJ-33_north_08','SJ-33_north_09','SJ-34_north_16','SJ-35_north_28',
          'SJ-35_south_27','SJ-35_south_29')
FEATURES={
 'SJ-31':{'tip':(0.,.4525,.3944),'lower':(0.,.419,.101)},
 'SJ-33':{'tip':(0.,.308,.2725),'seat':(0.,.1075,.095)},
 'SJ-34':{'tip':(0.,.300,.2355),'seat':(0.,.1075,.095)}}

EXTRA_VIEWS={
 'SJ-31_east_16':('0176',),
 'SJ-31_east_17':('0169',),
 'SJ-31_east_19':('0171',),
 'SJ-34_north_16':('0326',),
}


def read_json(p):
    return json.loads(p.read_text())


def reviewed(cache):
    data=load_baseline(cache)
    model=ba.load_obj_by_group(BASE/CTX)
    report=read_json(BASE_REPORT)
    return data,model,report


def model_features(g,group,templates):
    cid=g[:5]
    tmpl=templates[cid]
    p,scale,xy=ba.read_context_pose({'gid':g,'v_loc':tmpl['v'],'f':tmpl['f']},group)
    q=np.asarray(list(FEATURES[cid].values()),dtype=float)
    q[:,:2]=q[:,:2]@xy
    return p,dict(zip(FEATURES[cid],q*scale+p))


def from_uv(raw,box):
    x,y,r,b=box
    return np.array([(raw[0]-x)*260/(r-x),(raw[1]-y)*260/(b-y)])


def load_square(im,points,spacing,view=None):
    uv=np.column_stack(ba.project_pts_pinhole(np.array(list(points.values())),im)[:2])
    tip=uv[0]
    if view is not None:
        box=view
    else:
        h,w=im['cam']['h'],im['cam']['w']
        half=int(max(160,min(spacing*.84,min(h,w)*.23)))
        cy=tip[1]+.11*half
        center=np.array([tip[0],cy])
        lo=np.maximum(0,center-half).astype(int)
        hi=np.minimum([w,h],center+half).astype(int)
        box=tuple(map(int,(*lo,*hi)))
    x,y,w,h=box
    filename=Path(ba.DEFAULT_IMG_DIR)/im['name']
    img=cv2.imread(str(filename))
    if img is None: raise FileNotFoundError(filename)
    side=(260,260)
    if w-x<30 or h-y<30:
        raise ValueError(f"Cannot crop {im['name']} at {box}; projected tip {tip.tolist()}")
    panel=cv2.cvtColor(cv2.resize(img[y:h,x:w],side,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
    return box,panel


def pick_grid_file(cache,tmp):
    (cols,dgs,_,_,_,_,cams,inv,old,ref,prev,centers,lines,groups),mesh,report=reviewed(cache)
    frames={}
    for name in cams:
        frames.setdefault(frame_token(name),[]).append(name)
    tmpls={cid:ba.load_grouped_dougong_template(ba.DEFAULT_MODELS_DIR,cid) for cid in FEATURES}
    records={}
    sheets={}
    for k,order in ((EAST,sorted(g for g in groups[EAST] if g.startswith('SJ-31'))),
                    (FRONT_N,sorted(groups[FRONT_N]))):
        for g in order:
            _,points=model_features(g,mesh[g],tmpls)
            base_name=report['photo_reviews'][g]['photo']
            base_frame=frame_token(base_name)
            ids=(base_frame,)+tuple(v for v in EXTRA_VIEWS.get(g,()) if v!=base_frame)
            for idx,frame in enumerate(ids):
                capture=int(base_name.split('_')[1])
                nearest=min(frames[frame],key=lambda a:abs(int(a.split('_')[1])-capture))
                im=cams[base_name if idx==0 else nearest]
                # Use the image-space width of one bay to leave a neighbour
                # visible. Preserve the same crop in the mark and its audit.
                n=lines[k]['normal']
                t=np.array([n[1],-n[0]])
                tip=points['tip']
                u,v,z=ba.project_pts_pinhole(np.array([tip,tip+.86*np.r_[t,0.]]),im)
                spacing=float(np.hypot(u[1]-u[0],v[1]-v[0]))
                try:
                    box,panel=load_square(im,points,spacing)
                except ValueError as exc:
                    print(g,exc,flush=True)
                    continue
                layout=Image.new('RGB',(274,298),'#102135')
                layout.paste(Image.fromarray(panel),(7,29))
                d=ImageDraw.Draw(layout)
                d.text((7,4),f'{g} · {frame}',font=font(17,True),fill='white')
                for ticks in range(20,260,20):
                    d.line((7+ticks,29,7+ticks,288),fill=(145,149,161),width=1)
                    d.line((7,29+ticks,266,29+ticks),fill=(145,149,161),width=1)
                    d.text((9+ticks,30),str(ticks),font=font(9),fill='white',stroke_fill='#151923',stroke_width=1)
                    d.text((9,30+ticks),str(ticks),font=font(9),fill='white',stroke_fill='#151923',stroke_width=1)
                s=image_uv(np.array(list(points.values())),im,box,(260,260))
                for axis,p in zip(points,s):
                    x,y=p+[7.,29.]
                    col='#56f6ff' if axis=='tip' else '#ffd677'
                    d.ellipse((x-5,y-5,x+5,y+5),outline=col,width=2)
                    d.line((x-8,y,x+8,y),fill=col,width=1)
                    d.line((x,y-8,x,y+8),fill=col,width=1)
                ident=g+'/'+frame
                records[ident]={'photo':im['name'],'crop':box,'features_uv_chip':dict(zip(points,s.round(3).tolist()))}
                sheets.setdefault(k if idx==0 else 'extra',[]).append(layout)
    for k,image_grid in sheets.items():
        for part,i in enumerate(range(0,len(image_grid),8),1):
            imgs=image_grid[i:i+8]
            out=Image.new('RGB',(4*274,((len(imgs)+3)//4)*298),'#102135')
            for j,p in enumerate(imgs):out.paste(p,(j%4*274,j//4*298))
            out.save(tmp/(k.replace('/','_')+f'_{part}.png'))
    (OUT/'photo_pick_windows.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')


def east_alt_files(cache,tmp):
    (cols,dgs,_,_,_,_,cams,inv,old,ref,prev,centers,lines,groups),mesh,report=reviewed(cache)
    p=OUT/'photo_pick_windows.json'
    records=read_json(p)
    tmpls={cid:ba.load_grouped_dougong_template(ba.DEFAULT_MODELS_DIR,cid) for cid in ('SJ-31','SJ-34','SJ-33')}
    names={
       '05':('0175','0176','0177'),
       '06':('0173','0174','0175'),
       '07':('0172',),
       '08':('0172','0173','0174'),
       '09':('0156','0175','0176'),
       '10':('0173',),
       '11':('0173','0155'),
       '13':('0174','0175','0176'),
       '15':('0173','0174','0153'),
       '16':('0178','0179'),
       '17':('0168','0171'),
       '19':('0168','0169'),
       '20':('0177','0178'),
       '22':('0168','0169','0171'),
       '24':('0178','0179'),
    }
    ordered=[]
    for suffix,photos in names.items():
        g='SJ-31_east_'+suffix
        _,points=model_features(g,mesh[g],tmpls)
        n=lines[EAST]['normal']
        t=np.r_[n[1],-n[0],0.]
        for frame in photos:
            all_names=[v['im']['name'] for d in (dgs[g],) for split in ('tr_pk','val_pk') for v in d[split]]
            name=next(s for s in all_names if frame_token(s)==frame)
            im=cams[name]
            u,v,z=ba.project_pts_pinhole(np.array([points['tip'],points['tip']+.86*t]),im)
            spacing=float(np.hypot(u[1]-u[0],v[1]-v[0]))
            box,panel=load_square(im,points,spacing)
            im2=Image.new('RGB',(274,298),'#102135')
            im2.paste(Image.fromarray(panel),(7,29))
            d=ImageDraw.Draw(im2)
            d.text((7,4),f'{g} · {frame}',font=font(17,True),fill='white')
            for x in range(20,260,20):
                d.line((7+x,29,7+x,288),fill='#9195a1',width=1)
                d.line((7,29+x,266,29+x),fill='#9195a1',width=1)
                d.text((9+x,30),str(x),font=font(9),fill='white',stroke_width=1,stroke_fill='#151923')
                d.text((9,30+x),str(x),font=font(9),fill='white',stroke_width=1,stroke_fill='#151923')
            uv=image_uv(np.array(list(points.values())),im,box,(260,260)).round(3)
            for i,(x,y) in enumerate(uv+np.array([7.,29.])):
                col=('#56f6ff','#ffd677')[i]
                d.ellipse((x-5,y-5,x+5,y+5),outline=col,width=2)
                d.line((x-9,y,x+9,y),fill=col,width=1)
            records[g+'/'+frame]={'photo':name,'crop':box,'features_uv_chip':dict(zip(points,uv.tolist()))}
            ordered.append(im2)
    for idx,start in enumerate(range(0,len(ordered),9),1):
        subset=ordered[start:start+9]
        plate=Image.new('RGB',(3*274,((len(subset)+2)//3)*298),'#102135')
        for i,panel in enumerate(subset):plate.paste(panel,((i%3)*274,(i//3)*298))
        plate.save(tmp/f'east_alt_{idx}.png')
    p.write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')


def wide_slot_views(cache,tmp):
    (cols,dgs,_,_,_,_,cams,inv,old,ref,prev,centers,lines,groups),mesh,report=reviewed(cache)
    tmpls={cid:ba.load_grouped_dougong_template(ba.DEFAULT_MODELS_DIR,cid) for cid in FEATURES}
    for gs,anchor,ids in ((groups[EAST],'SJ-31_east_16',('0177','0178','0179')),
                         (groups[EAST],'SJ-31_east_17',('0170','0168','0171')),
                         (groups[FRONT_N],'SJ-34_north_16',('0326','0665'))):
        for frame in ids:
            name=report['photo_reviews'][anchor]['photo']
            cast=int(name.split('_')[1])
            k=min((n for n in cams if frame_token(n)==frame),key=lambda n:abs(int(n.split('_')[1])-cast))
            im=cams[k]
            ordered=[g for g in gs if g[:5] in FEATURES]
            tips=[model_features(g,mesh[g],tmpls)[1]['tip'] for g in ordered]
            u,y,z=ba.project_pts_pinhole(np.array(tips),im)
            xy=dict(zip(ordered,np.c_[u,y]))
            x,y=xy[anchor]
            raw=cv2.imread(str(Path(ba.DEFAULT_IMG_DIR)/k))
            h,w=raw.shape[:2]
            lo=np.maximum([x-1100,y-600],[0,0]).astype(int)
            hi=np.minimum([x+1100,y+1020],[w,h]).astype(int)
            cut=raw[lo[1]:hi[1],lo[0]:hi[0]]
            if not cut.size:continue
            sc=min(1,1250/cut.shape[1])
            pil=Image.fromarray(cv2.cvtColor(cv2.resize(cut,(round(cut.shape[1]*sc),round(cut.shape[0]*sc))),cv2.COLOR_BGR2RGB))
            d=ImageDraw.Draw(pil)
            for g,pt in xy.items():
                x,y=(pt-lo)*sc
                c='#ffdb69' if g==anchor else '#69efff'
                d.ellipse((x-5,y-5,x+5,y+5),outline=c,width=2)
                d.text((x+7,y-13),g.split('_')[-1],font=font(18,True),fill=c,stroke_width=1,stroke_fill='#10101e')
            pil.save(tmp/f'wide-{anchor}-{frame}.png')


if __name__=='__main__':
    cache,tmp=sys.argv[1],Path(sys.argv[2])
    pick_grid_file(cache,tmp)
    east_alt_files(cache,tmp)
    wide_slot_views(cache,tmp)
