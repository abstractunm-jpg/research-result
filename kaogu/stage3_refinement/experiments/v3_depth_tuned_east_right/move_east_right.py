"""Move SJ-31 east 17 and 19 a little along the eave in the reviewed views."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import brentq

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / 'v3_depth_tuned_four_up_right'
CALIBRATION = OUT.parent / 'v3_depth_tuned_four_review'
sys.path.insert(0, str(CALIBRATION))
from four_support import ba, ct, CTX, BODY, font, image_uv, load_baseline, page, physical_keys, read_json
from export_four import TREE, open_original

GOAL = 3.
VIEWS = {'SJ-31_east_17': ('0171', '0170'), 'SJ-31_east_19': ('0170', '0171')}


def write_models(motions):
    result={}
    for name in (BODY,CTX):
        original=ba.load_obj_by_group(BASE/name)
        to_write={g:(m['v']+motions[g] if g in motions else m['v'],m['f']) for g,m in original.items()}
        ba.write_grouped_obj(str(OUT/name),to_write)
        result[name]=ba.load_obj_by_group(OUT/name)
        assert len(original)==131 and set(result[name])==set(original)
        for g,m in result[name].items():
            np.testing.assert_array_equal(m['f'],original[g]['f'])
            np.testing.assert_array_equal(m['v'][:,2],original[g]['v'][:,2])
            if g in motions:
                np.testing.assert_allclose(m['v'],to_write[g][0],atol=.0000051,rtol=0)
            else:
                np.testing.assert_array_equal(m['v'],original[g]['v'])
    return result[CTX]


def comparison(g, token, rec, image, before, after, delta, centimeters):
    rgb=open_original(rec)
    size=tuple(rec['crop_wh_px'])
    crop=rec['raw_crop_xyxy_px']
    _,tags=ct.template_face_labels('SJ-31')
    rays=ct.view_samples(image['cam'],crop,size,ct.SAMPLES)
    tree=TREE.get(f'{g}/{token}')
    mask=np.zeros(rgb.shape[:2],dtype=np.uint8)
    if tree:
        cv2.fillPoly(mask,[np.array(tree,dtype=np.int32)],1)
    layers=[rgb]
    for part in (before,after):
        shown=ct.visible_labels(part,tags,image,crop,size,rays,ct.SAMPLES)
        contour=ct.draw_visible_contours(rgb,shown)
        contour[mask>0]=rgb[mask>0]
        layers.append(contour)
    plate=Image.new('RGB',(1293,544),'#102132')
    d=ImageDraw.Draw(plate)
    d.text((14,5),f'{g} · {token}_V',font=font(27,True),fill='#f4f8fb')
    d.text((14,43),f'沿檐向北 {centimeters:.1f} cm    出头投影向右 {delta[0]:.1f} px',
           font=font(18),fill='#b5cbda')
    w,h=size
    for j,(label,pixels) in enumerate(zip(('原片','上一版','再向右'),layers)):
        x=13+424*j
        d.text((x,71),label,font=font(21,True),fill='#82e9de' if j==2 else '#e7f5fd')
        plate.paste(Image.fromarray(pixels),(x+(415-w)//2,97+(415-h)//2))
    d.text((13,514),'三栏同裁框'+(' · 同样遮挡树干' if tree else ''),
           font=font(14),fill='#b4c9d9')
    return plate


def run(cache):
    data=load_baseline(cache)
    split,cameras,inventory=data[3],data[6],data[7]
    models=ba.load_obj_by_group(BASE/CTX)
    cal=read_json(CALIBRATION/'fit_candidates.json')
    windows=read_json(CALIBRATION/'photo_windows.json')
    library={'SJ-31':ba.load_grouped_dougong_template(ba.DEFAULT_MODELS_DIR,'SJ-31')}
    poses={g:physical_keys(g,models[g],library)['U'] for g in VIEWS}

    def predict(g,token,pos):
        r=windows[f'{g}/{token}']
        return image_uv(pos[None,:],cameras[r['photo']],r['raw_crop_xyxy_px'],r['crop_wh_px'])[0]

    motions={}
    for g,(primary,_) in VIEWS.items():
        tangent=np.r_[cal[g]['tangent_xy'],0.]
        base=poses[g]
        u0=predict(g,primary,base)[0]
        step=brentq(lambda t:predict(g,primary,base+t*tangent)[0]-u0-GOAL,0.,.06)
        motions[g]=tangent*step
        assert abs(motions[g][:2]@cal[g]['normal_xy'])<1e-9 and motions[g][2]==0
    updated=write_models(motions)
    results={}
    (OUT/'cases').mkdir(exist_ok=True)
    panels=[]
    for g,tokens in VIEWS.items():
        tip=physical_keys(g,updated[g],library)['U']
        distance=float(np.linalg.norm(motions[g])*100)
        before,after=models[g],updated[g]
        n=np.r_[cal[g]['normal_xy'],0.]
        assert abs((tip-poses[g])@n)<.00001
        ordered=sorted((name for name,r in inventory.items()
                        if (r['facade'],r['zone'])==('east','baoxia')),
                       key=lambda name:inventory[name]['cad_xyz_m'][1])
        i=ordered.index(g)
        pair=ordered[i-1:i+2]
        tangent=np.r_[cal[g]['tangent_xy'],0.]
        gaps=np.diff([updated[k]['v'].mean(0)@tangent for k in pair])
        assert float(gaps.min())>.25
        offsets={}
        for token in tokens:
            r=windows[f'{g}/{token}']
            p=predict(g,token,poses[g])
            q=predict(g,token,tip)
            d=q-p
            assert d[0]>2.,(g,token,d)
            if token==tokens[0]:
                assert abs(d[0]-GOAL)<.005
            offsets[token]=d.tolist()
            panel=comparison(g,token,r,cameras[r['photo']],before,after,d,distance)
            panel.save(OUT/'cases'/f'{g}_{token}.png',compress_level=4)
            panels.append(panel)
        results[g]={'along_eave_north_cm':distance,'depth_cm':0.0,'height_cm':0.0,
                    'primary_frame':tokens[0],'view_tip_motion_right_down_px':offsets,
                    'adjacent_slot_spacing_cm':(gaps*100).tolist()}

    for g,_,name,_ in split:
        if g in results:
            vector=cameras[name]['C']-updated[g]['v'].mean(0)
            assert np.degrees(np.arcsin(vector[2]/np.linalg.norm(vector)))<=-1.+1e-6
    page(panels,OUT/'east_17_19_right.png','抱厦东 17／19 · 再向右一点',930,2)
    for im in OUT.rglob('*.png'):
        with Image.open(im) as picture:
            picture.verify()
    report={'base':str(BASE),'request_interpreted_as':'画面向右的小幅沿檐平移，沿用本轮底稿标高和进深',
            'step_right_chip_px':GOAL,'results':results,'groups_per_OBJ':131,
            'unchanged_groups_per_OBJ':129,'all_vertex_heights_identical_to_base':True,
            'review_panels':4,'roof_angle_leaks':0}
    (OUT/'east_right_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    run(sys.argv[1])
