"""Project measured south-front landmarks with only the row depth varied."""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

from tune_common import (HERE, SOUTH_PHOTOS, load_baseline, locked_shifts, assign,
    frame_token, photo_crop, font, image_uv, ba, ct, FRONT_S)

SIZE=415
REFERENCE='south_photo_points.json'
COLOR={'P1':'#23eaff','P2':'#fcd352','A':'#ff83d1','B':'#fd6c7f','S':'#b4f266'}


def coordinate_world(local, center, scale, rot):
    points=np.asarray(local).copy()
    points[:,:2] = points[:,:2] @ rot
    return points*scale+center


def markers(g,mesh,center,cols,ref):
    cid=g[:5]
    template=ba.load_grouped_dougong_template(ba.DEFAULT_MODELS_DIR,cid)
    p,scale,rot=ba.read_context_pose({'gid':g,'v_loc':template['v'],'f':template['f']},mesh)
    bearing=ref['cylinder_surface_fit']['bearing_columns'][g]
    xy=ref['instances'][bearing]['center_3b_xy_m']
    z=center[2]
    if cid=='SJ-35':
        local=[[-.34,0,.445],[0,.34,.445]]
        ends=coordinate_world(local,p,scale,rot)
        mark={'P1':ends[0],'P2':ends[1]}
    else:
        mark={}
    mark.update({'A':np.array([*xy,z-.19]),'B':np.array([*xy,z-.40]),'S':center.copy()})
    return mark


def target_records(prev,cams):
    selected={frame_token(name):name for name in cams}
    records=[]
    for g,frames in SOUTH_PHOTOS.items():
        for k in frames:
            name=selected[k]
            case=prev['photo_review']['cases'][g]
            if case['photo']==name:
                box=case['crop_xyxy_px']
            else:
                box=next(r['crop_xyxy_px'] for r in prev['photo_review']['dualview']
                         if r['instance']==g and r['photo']==name)
            records.append((g,k,name,box))
    return records


def contact_evidence(image, points, scale_factor=1., grid=False):
    plate=Image.fromarray(image)
    d=ImageDraw.Draw(plate)
    if grid:
        for x in range(25,plate.width,25):
            d.line((x,0,x,plate.height),fill='#cccee5',width=1)
            d.text((x+2,0),str(x),fill='#f8fbff',font=font(12),stroke_width=1,stroke_fill='#131722')
        for y in range(25,plate.height,25):
            d.line((0,y,plate.width,y),fill='#cccee5',width=1)
            d.text((0,y+1),str(y),fill='#f8fbff',font=font(12),stroke_width=1,stroke_fill='#131722')
    for key,(x,y) in points.items():
        col=COLOR[key]
        d.ellipse((x-4,y-4,x+4,y+4),outline=col,width=2)
        d.line((x-6,y,x+6,y),fill=col,width=1)
        d.line((x,y-6,x,y+6),fill=col,width=1)
        d.text((x+6,y-12),key,font=font(15,True),fill=col,stroke_width=1,stroke_fill='#142031')
    return plate


def report_data(cache):
    cols,_,_,_,_,_,cams,inv,old,ref,prev,centers,lines,_=load_baseline(cache)
    r=[]
    for g,frame,name,box in target_records(prev,cams):
        im,box,crop=photo_crop(name,cams,[old[g]],box)
        m=markers(g,old[g],centers[g],cols,ref)
        r.append(dict(g=g,frame=frame,im=im,box=box,crop=crop,keys=list(m),features=np.array(list(m.values()))))
    return r,old,inv,ref,prev,centers,lines


def add_caption(surface, pos, label):
    ImageDraw.Draw(surface).text(pos,label,font=font(16,True),fill='#d2e7f1')


def probe(cache,tmp):
    records,old,*_=report_data(cache)
    for v in records:
        f,l=ct.template_face_labels(v['g'][:5])
        crop=v['crop']
        sz=(crop.shape[1],crop.shape[0])
        rays=ct.view_samples(v['im']['cam'],v['box'],sz,ct.SAMPLES)
        labels=ct.visible_labels(old[v['g']],l,v['im'],v['box'],sz,rays,ct.SAMPLES)
        over=ct.draw_visible_contours(crop,labels)
        markers=dict(zip(v['keys'],image_uv(v['features'],v['im'],v['box'],sz)))
        c=Image.new('RGB',(2*sz[0]+8,sz[1]+28),'#13202c')
        add_caption(c,(5,2),f"{v['g']}  {v['frame']}")
        c.paste(contact_evidence(crop,{},grid=True),(0,27))
        c.paste(contact_evidence(over,markers,grid=False),(sz[0]+8,27))
        c.save(tmp/f"south-{v['frame']}.png")
        print(v['frame'], 'dimensions',sz,'V3 markers', {k:p.round(2).tolist() for k,p in markers.items()})


def sweep(cache,point_path):
    records,old,inv,ref,prev,centers,lines=report_data(cache)
    marked=json.loads(point_path.read_text())
    cm=list(range(-10,1))
    offsets={}
    for i in cm:
        offsets[i],_=assign(old,inv,ref,centers,lines,locked_shifts(prev,i/100.))
    marks={v['frame']:{} for v in records}
    scores={}
    for i in cm:
        all_views=[]
        for v in records:
            crop=v['crop']
            size=(crop.shape[1],crop.shape[0])
            uv=image_uv(v['features']+offsets[i][v['g']],v['im'],v['box'],size)
            pp=dict(zip(v['keys'],uv))
            marks[v['frame']][i]=pp
            observed=marked[v['frame']]
            err=[]
            for name, point in observed.items():
                if name=='column_axis':
                    a,b=np.array(point)
                    ab=b-a
                    ortho=np.array([-ab[1],ab[0]])/np.linalg.norm(ab)
                    err.extend([float(abs((pp[k]-a)@ortho)) for k in ('A','B')])
                else:
                    err.append(float(np.linalg.norm(pp[name]-point)))
            all_views.append(float(np.mean(err)))
        scores[i]=all_views
    print('South view order', [v['frame'] for v in records])
    for i in cm:
        print(f"{i:+d} cm {np.round(scores[i],2).tolist()} mean={np.mean(scores[i]):.3f}")
    return records,old,offsets,scores,marks,marked


def render_sweep(cache,point_path,selection):
    records,old,offsets,scores,marks,marked=sweep(cache,point_path)
    steps=sorted(set([-10,-8,-6,-4,-2,0,selection]))
    cell=260
    row_height=276
    plate=Image.new('RGB',(cell*(len(steps)+1)+28,165+len(records)*row_height),'#122236')
    d=ImageDraw.Draw(plate)
    d.text((14,10),'前殿南排 · 原片定进深',font=font(34,True),fill='#ecf6fd')
    d.text((14,56),f'以 V3 高度扫进深。两角科端心用多视角单独求法向，采用东南角支持的 {selection:d} cm 向内值。',font=font(19),fill='#c0d7e8')
    d.text((14,88),'原片色点为檩端心，粉线为红柱中线。列底是原坐标直接投影差，含沿檐与高度误差。',font=font(17),fill='#c0d7e8')
    for j,lab in enumerate(['原片']+[f'{i:d} cm' for i in steps]):
        d.text((14+j*cell,119),lab,font=font(23,True),fill='#71f2d2' if j and steps[j-1]==selection else '#d0e3f2')
    for k,v in enumerate(records):
        crop=v['crop']
        size=(crop.shape[1],crop.shape[0])
        f,l=ct.template_face_labels(v['g'][:5])
        rays=ct.view_samples(v['im']['cam'],v['box'],size,ct.SAMPLES)
        y=151+k*row_height
        for j,i in enumerate([None]+steps):
            if i is None:
                raw=contact_evidence(crop,{k:p for k,p in marked[v['frame']].items() if k!='column_axis'})
                if 'column_axis' in marked[v['frame']]:
                    ImageDraw.Draw(raw).line(tuple(tuple(q) for q in marked[v['frame']]['column_axis']),fill='#ff83d1',width=2)
            else:
                shifted={'v':old[v['g']]['v']+offsets[i][v['g']],'f':f}
                depth_mask=ct.visible_labels(shifted,l,v['im'],v['box'],size,rays,ct.SAMPLES)
                raw=contact_evidence(ct.draw_visible_contours(crop,depth_mask),
                                     {q:p for q,p in marks[v['frame']][i].items() if q in marked[v['frame']]})
            raw.thumbnail((cell-9,221))
            x=14+j*cell
            plate.paste(raw,(x,y+(220-raw.height)//2))
            if i is None:
                add_caption(plate,(x,y+225),f"{v['frame']}_V · {v['g']}")
            else:
                add_caption(plate,(x,y+225),f"特征差 {scores[i][k]:.1f} px")
    plate.save(HERE/'front_south_depth_sweep.png',compress_level=5)
    triangulation=json.loads((HERE/'south_corner_triangulation.json').read_text())
    dz=float(np.mean([r['height_delta_cm'] for r in triangulation.values()]))
    out={'v3_relative_chosen_cm':selection,'v3_relative_south_row_z_cm':round(dz,1),
         'corner_triangulation':triangulation,'range_cm':cm_json(scores),
         'equal_view_mean_px':{i:float(np.mean(x)) for i,x in scores.items()},
         'photo_frames_in_order':[v['frame'] for v in records],
         'crops':{v['frame']:{'instance':v['g'],'box_xyxy_px':v['box'],
                 'render_wh_px':[v['crop'].shape[1],v['crop'].shape[0]]} for v in records},
         'manual_landmarks':marked,
         'evidence_definition_zh':'首轮整图特征差混入两个方向。复核对西南、东南角同一檩端各用三视角重建，再投影到 V3 法向、沿檐与 Z。西南法向观测需要朝外，按用户约束采用东南角支持的 −1 cm 整排内缩，Z 用两角同向标高修正的均值。控制片从独立验证计分排除。'}
    (HERE/'south_sweep_result.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')


def cm_json(scores):
    return {k:[round(p,4) for p in v] for k,v in scores.items()}


if __name__=='__main__':
    from pathlib import Path
    mode,cache,*args=sys.argv[1:]
    if mode=='probe':
        probe(cache,Path(args[0]))
    elif mode=='score':
        sweep(cache,Path(args[0]))
    else:
        render_sweep(cache,Path(args[0]),int(args[1]))
