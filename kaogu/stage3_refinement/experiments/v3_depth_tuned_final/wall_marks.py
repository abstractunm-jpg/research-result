"""Read visible wall bracket tips on the existing training images."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

from tune_common import (HERE, ba, ct, SOUTH, NORTH, load_baseline, locked_shifts,
                          photo_crop, image_uv, font, assign, frame_token)
from south_sweep import contact_evidence

WALL_SELECT={
 'SJ-31_north_11':('0311','0312'), 'SJ-31_north_15':('0696','0694'), 'SJ-31_north_18':('0695','0697'),
 'SJ-31_south_10':('0494','0493'), 'SJ-31_south_13':('0498','0500'), 'SJ-31_south_14':('0502','0494')}
PARTS={'P1':[0.,.4525,.3944], 'P2':[0.,.419,.101], 'S':[0.,.1075,.025]}


def construct(cache):
    _,dgs,_,_,_,_,cams,inv,old,ref,prev,centers,lines,_=load_baseline(cache)
    initial,_=assign(old,inv,ref,centers,lines,locked_shifts(prev,0.))
    records={}
    for g,ids in WALL_SELECT.items():
        tmpl=ba.load_grouped_dougong_template(ba.DEFAULT_MODELS_DIR,g[:5])
        p,scale,rot=ba.read_context_pose({'gid':g,'v_loc':tmpl['v'],'f':tmpl['f']},old[g])
        local=np.array(list(PARTS.values()))
        local[:,:2]=local[:,:2]@rot
        world=local*scale+p+initial[g]
        mesh={'v':old[g]['v']+initial[g],'f':old[g]['f']}
        for k in ids:
            vp=next(v for v in dgs[g]['tr_pk'] if frame_token(v['im']['name'])==k)
            assert k not in {frame_token(v['im']['name']) for v in dgs[g]['val_pk']}
            im,box,crop=photo_crop(vp['im']['name'],cams,[mesh],None)
            records[f'{g}/{k}']={'im':im,'box':box,'crop':crop,'mesh':mesh,'points':world,
                                'normal':lines[inv[g]['facade']+'/'+inv[g]['zone']]['normal']}
    return records


def preview(cache,tmp):
    records=construct(cache)
    for k,r in records.items():
        im,box,crop=r['im'],r['box'],r['crop']
        size=(crop.shape[1],crop.shape[0])
        f,l=ct.template_face_labels('SJ-31')
        mask=ct.visible_labels(r['mesh'],l,im,box,size,ct.view_samples(im['cam'],box,size,ct.SAMPLES),ct.SAMPLES)
        p=dict(zip(PARTS,image_uv(r['points'],im,box,size)))
        screen=Image.new('RGB',(2*size[0]+8,size[1]+30),'#122338')
        ImageDraw.Draw(screen).text((10,4),k,font=font(16),fill='#e6f3fa')
        screen.paste(contact_evidence(crop,{},grid=True),(0,30))
        screen.paste(contact_evidence(ct.draw_visible_contours(crop,mask),p),(size[0]+8,30))
        screen.save(tmp/('marks-'+k.replace('/','-')+'.png'))
        print(k,'size',size,'base',{j:np.round(b,1).tolist() for j,b in p.items()})


if __name__=='__main__':
    preview(sys.argv[1],Path(sys.argv[2]))
