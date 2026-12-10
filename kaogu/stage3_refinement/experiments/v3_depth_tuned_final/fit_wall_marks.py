"""Refine the two wall rows using physical tips and painted-beam evidence."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares
from PIL import Image, ImageDraw

from tune_common import HERE, NORTH, SOUTH, image_uv, ct, page, font
from wall_marks import construct, PARTS
from south_sweep import contact_evidence


def main(cache,rough):
    sources=construct(cache)
    marked=json.loads((HERE/'wall_photo_points.json').read_text())
    summary=json.loads(rough.read_text())
    evidence=[]
    for row in (NORTH,SOUTH):
        s=summary[row]
        names=list(s['changes'])
        t=np.array(s['tangent_unit_enu_xy'])
        marks={k:v for k,v in marked.items() if k.split('/')[0] in names}
        index={g:i+1 for i,g in enumerate(names)}
        seed=np.array([s['z_m']]+[s['changes'][g]['dt_m'] for g in names])
        def move(x,g):
            return np.r_[t*x[index[g]],x[0]]
        def residual(x):
            res=list((x-seed)/np.r_[.15,np.full(len(names),.18)])
            for key,pick in marks.items():
                g=key.split('/')[0]
                q=sources[key]
                im,box,crop=q['im'],q['box'],q['crop']
                w=move(x,g)
                uv=image_uv(q['points']+w,im,box,(crop.shape[1],crop.shape[0]))
                points=dict(zip(PARTS,uv))
                for name,target in pick.items():
                    if name=='beam_line':
                        a,b=np.asarray(target)
                        t=b-a
                        n=np.array([-t[1],t[0]])/np.linalg.norm(t)
                        # The beam line stabilizes the shared height while the
                        # two tips identify the bracket along the repeated bay.
                        res.append(float((points['S']-a)@n)/14)
                    else:
                        res.extend((points[name]-target)/10)
            return np.array(res)
        opt=least_squares(residual,seed,bounds=([-0.20]+[-.30]*len(names),[.20]+[.30]*len(names)),
                          loss='soft_l1',f_scale=1.35,x_scale=.08)
        s['manual_row_height_m']=float(opt.x[0])
        s['manual_feature_cost_seed_final']=[float(np.sum(residual(p)**2)) for p in (np.zeros_like(seed),opt.x)]
        for g in names:
            d=s['changes'][g]
            d.update(dt_m=float(opt.x[index[g]]),dz_m=float(opt.x[0]),
                     enu_addition_m=move(opt.x,g).tolist())
        s['z_m']=float(opt.x[0])
        print(row,'height cm',round(100*s['z_m'],2),
              'tangent cm',{g:round(100*s['changes'][g]['dt_m'],2) for g in names},
              'mark cost',s['manual_feature_cost_seed_final'],flush=True)
        for key,pick in marks.items():
            g=key.split('/')[0]
            q=sources[key]
            im,box,crop=q['im'],q['box'],q['crop']
            size=(crop.shape[1],crop.shape[0])
            panels=[]
            original=contact_evidence(crop,{k:p for k,p in pick.items() if k!='beam_line'})
            if 'beam_line' in pick:
                ImageDraw.Draw(original).line([tuple(v) for v in pick['beam_line']],fill='#c1ff65',width=2)
            panels.append(original)
            _,tags=ct.template_face_labels(g[:5])
            rays=ct.view_samples(im['cam'],box,size,ct.SAMPLES)
            for shift in (np.zeros(3),move(opt.x,g)):
                mesh=q['mesh']
                moved={'v':mesh['v']+shift,'f':mesh['f']}
                labels=ct.visible_labels(moved,tags,im,box,size,rays,ct.SAMPLES)
                rendered=ct.draw_visible_contours(crop,labels)
                points=dict(zip(PARTS,image_uv(q['points']+shift,im,box,size)))
                panels.append(contact_evidence(rendered,{p:v for p,v in points.items()
                                                        if p in pick or (p=='S' and 'beam_line' in pick)}))
            sheet=Image.new('RGB',(1287,539),'#122338')
            draw=ImageDraw.Draw(sheet)
            draw.text((14,5),key,font=font(24,True),fill='#eef6fa')
            for j,(label,layer) in enumerate(zip(('原片取点','固定进深初值','墙排精调'),panels)):
                x=14+j*424
                draw.text((x,62),label,font=font(19,True),fill='#a8ebdd')
                sheet.paste(layer,(x+(415-layer.width)//2,101+(415-layer.height)//2))
            evidence.append(sheet)
    (HERE/'row_fits_final.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    page(evidence,HERE/'wall_detail_anchors.png','两面砖墙 · 训练原片取点与精调',735,2)


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]))
