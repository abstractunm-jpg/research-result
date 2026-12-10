"""Render common-crop reviews of the drawing and constrained photo fits."""
import json
from pathlib import Path
import pickle
import sys
from html import escape

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import contours as ct
from fuse import ba, HERE, DRAWING, V3, CONTEXT, REPORT

RES = 415
GAP = 9
PAD = 12
WIDTH = 3*RES + 2*GAP + 2*PAD
HEIGHT = RES + 124
TYPE_NAMES = dict(zip(('SJ-30','SJ-31','SJ-32','SJ-33','SJ-34','SJ-35'),
                      ('抱厦柱头科','抱厦平身科','抱厦角科','前殿柱头科','前殿平身科','前殿角科')))
SIX = ['SJ-30_east_18','SJ-31_east_06','SJ-32_east_26','SJ-33_south_12','SJ-34_south_19','SJ-35_north_28']
REVIEW = ['SJ-31_south_10','SJ-31_south_13','SJ-33_north_08','SJ-33_north_09',
          'SJ-34_north_14','SJ-34_north_16','SJ-35_north_28','SJ-32_east_26']


def font(size, bold=False):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+
                              ('Bold' if bold else 'Regular')+'.ttc',size)


def photo_crop(name, cameras, meshes, hint=None):
    im = cameras[name]
    raw = cv2.imread(str(Path(ba.DEFAULT_IMG_DIR)/name))
    if raw is None:
        raise FileNotFoundError(name)
    if hint is None:
        uv = np.hstack([ba.project_pts_pinhole(m['v'],im)[:2] for m in meshes])
        lo,hi = uv.min(1),uv.max(1)
        margin = max(20., .13*float(np.max(hi-lo)))
        ap = np.r_[lo-margin,hi+margin]
        box = (max(0,int(ap[0])),max(0,int(ap[1])),min(raw.shape[1],int(ap[2])),min(raw.shape[0],int(ap[3])))
    else:
        box = tuple(hint)
    x,y,a,b = box
    crop = cv2.cvtColor(raw[y:b,x:a],cv2.COLOR_BGR2RGB)
    ratio = RES/max(crop.shape[:2])
    size = (round(crop.shape[1]*ratio), round(crop.shape[0]*ratio))
    return im,box,cv2.resize(crop,size,interpolation=cv2.INTER_AREA if ratio<=1 else cv2.INTER_LINEAR)


def end_view(mesh, labels, bounds):
    tile = np.full((RES,RES,3),(16,28,41),np.uint8)
    v = mesh['v']
    center, scale = bounds
    xy = (v[:,1:]-center)*[scale,-scale]+RES*.5
    f = mesh['f']
    for i in np.argsort(v[f,0].mean(axis=1)):
        cv2.fillConvexPoly(tile,np.int32(np.rint(xy[f[i]])),ct.COLORS[labels[i]])
    return tile


def card(g, meshes, labels, cameras, photo, box, caption, headers=None):
    if headers is None:
        headers = ('原片','纯图纸落位','图纸进深融合 BA')
    canvas = Image.new('RGB',(WIDTH,HEIGHT),'#102030')
    draw = ImageDraw.Draw(canvas)
    title = g + (f' · {TYPE_NAMES[g[:5]]}' if g[:5] in TYPE_NAMES else '')
    draw.text((PAD,5),title,fill='#f4f8fb',font=font(27,True))
    draw.text((PAD,42),caption,fill='#a8bbcf',font=font(17))
    if photo:
        im,box,crop = photo_crop(photo,cameras,meshes,box)
        size = (crop.shape[1],crop.shape[0])
        rays = ct.view_samples(im['cam'],box,size,ct.SAMPLES)
        panes = [crop]
        for m,f in zip(meshes,labels):
            view = ct.visible_labels(m,f,im,box,size,rays,ct.SAMPLES)
            panes.append(ct.draw_visible_contours(crop,view))
        footer = photo[-10:-4]+' · 三栏同相机同裁框'
    else:
        allv = np.vstack([m['v'] for m in meshes])[:,1:]
        bounds = (allv.mean(0),(RES-50)/np.ptp(allv,axis=0).max())
        panes = [None,*[end_view(m,f,bounds) for m,f in zip(meshes,labels)]]
        footer = '该件无合格原片 · 中右同尺度东向端视'
    for j,(name,p) in enumerate(zip(headers,panes)):
        x = PAD+j*(RES+GAP)
        draw.text((x,70),name,fill='#8eefdf' if j==2 else '#edf4fa',font=font(19,True))
        if p is not None:
            h,w = p.shape[:2]
            draw.rectangle((x,97,x+RES-1,97+RES-1),fill='#080e16')
            canvas.paste(Image.fromarray(p),(x+(RES-w)//2,97+(RES-h)//2))
        else:
            draw.text((x+18,97+RES//2),'无合格原片',fill='#a8bbcf',font=font(21,True))
    draw.text((PAD,HEIGHT-24),footer,fill='#a8bbcf',font=font(15))
    return canvas,box


def page(cards, filename, title, cell_width=930, columns=1):
    cards = list(cards)
    cell_h = round(HEIGHT*cell_width/WIDTH)
    rows = (len(cards)+columns-1)//columns
    canvas = Image.new('RGB',(columns*(cell_width+12)+12,62+rows*(cell_h+12)),'#dce6ef')
    d = ImageDraw.Draw(canvas)
    d.text((12,8),title,font=font(32,True),fill='#10273c')
    for i,c in enumerate(cards):
        x,y = 12+(i%columns)*(cell_width+12),58+(i//columns)*(cell_h+12)
        canvas.paste(c.resize((cell_width,cell_h),Image.Resampling.LANCZOS),(x,y))
    canvas.save(HERE/filename,compress_level=4)


def build_index(drawing, review, report):
    html = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
       '<title>图纸进深融合 BA · 斗栱对照</title><style>body{background:#eef4f9;color:#183047;margin:0;font-family:system-ui,sans-serif}main{max-width:1300px;padding:20px;margin:auto}details{margin:12px 0;padding:12px;background:white;border:1px solid #cad9e4;border-radius:8px}summary{font-weight:650;cursor:pointer}img{display:block;width:100%;height:auto;margin-top:12px}a{color:#006986}</style><main>',
       '<h1>斗栱图纸进深融合对照</h1><p>左为原片，中为纯图纸位置，右为锁进深后的照片精修。遮挡件用同尺度端视。</p>',
       '<p><a href="six_type_overview.png">六类总览</a> · <a href="00_key_cases_3step.png">重点件</a> · <a href="08_dualview_outer_contours.png">六件双视角</a> · <a href="stage3_ba_facade_report.json">验证报告</a> · <a href="stage3_ba_facade_with_ctx.obj">含上下文 OBJ</a> · <a href="stage3_ba_facade_refined.obj">本体 OBJ</a></p>',
       '<p>重点件 '+ ' · '.join(f'<a href="cases/{g}.png">{g}</a>' for g in REVIEW)+'</p>']
    for t,n in TYPE_NAMES.items():
        subset = [g for g,r in drawing.items() if r['type']==t]
        html.append(f'<details><summary>{escape(t)} {escape(n)} · {len(subset)} 件</summary>')
        for g in subset:
            img = f'cases/{g}.png'
            html.append(f'<a href="{img}"><img src="{img}" alt="{g}" width="{WIDTH}" height="{HEIGHT}" loading="lazy"></a>')
        html.append('</details>')
    html.append('</main></html>')
    (HERE/'index.html').write_text('\n'.join(html),encoding='utf-8')


def main(cache):
    with Path(cache).open('rb') as f:
        cols,dgs,ops,_,_,_,_,cameras = pickle.load(f)
    src = json.loads((DRAWING/'cad_elevation_dougong_xyz.json').read_text())
    drawing = {r['instance']:r for r in src['instances']}
    rep = json.loads((HERE/REPORT).read_text())
    refs = json.loads((V3/REPORT).read_text())
    initial = ba.load_obj_by_group(DRAWING/'facade_dougong_drawing_with_ctx.obj')
    final = ba.load_obj_by_group(HERE/CONTEXT)
    old = ba.load_obj_by_group(V3/CONTEXT)
    tags = {t:ct.template_face_labels(t) for t in TYPE_NAMES}
    (HERE/'cases').mkdir(exist_ok=True)

    def dg_card(g, photo, crop):
        f,l = tags[g[:5]]
        np.testing.assert_array_equal(initial[g]['f'],f)
        np.testing.assert_array_equal(final[g]['f'],f)
        q = rep['instances'][g]
        caption = (f"图纸坐斗底 {q['cad_seed_enu_m'][2]+.780:+.3f} m    "
                   f"进深 0.0 cm    沿檐 {q['tangent_delta_mm']/10:+.1f} cm    "
                   f"高度 {q['delta_enu_mm'][2]/10:+.1f} cm")
        return card(g,(initial[g],final[g]),(l,l),cameras,photo,crop,caption)

    used = {tuple(r) for r in rep['split']['used_dougong_training_records']}
    views = {}
    for g,r in drawing.items():
        name = r['previous_photo']
        sheet,box = dg_card(g,name,r['photo_comparison_crop'])
        sheet.save(HERE/'cases'/f'{g}.png',compress_level=4)
        views[g] = {'photo':name,'crop_xyxy_px':box,'used_in_target_fusion':bool((g,name) in used)}
    def from_cases(ids):
        for g in ids:
            with Image.open(HERE/'cases'/f'{g}.png') as ims:
                yield ims.copy()

    page(from_cases(REVIEW),'00_key_cases_3step.png','重点件 · 纯图纸落位与融合对照',780,2)
    groups = [(g for g in drawing if g[:5] in ('SJ-30','SJ-31','SJ-32')),
              (g for g in drawing if g[:5] in ('SJ-33','SJ-34','SJ-35'))]
    for ids,filename,title in zip(groups,('04_dougong_part1.png','05_dougong_part2.png'),
                    ('抱厦斗栱 · 28 件','前殿斗栱 · 35 件')):
        page(from_cases(ids),filename,title,615,2)
    page(from_cases(SIX),'06_dougong_context_5panel_zoom.png','六类斗栱 · 细部对照',1060)
    page(from_cases(SIX),'six_type_overview.png','六类斗栱 · 图纸落位与融合',1060)

    def other_card(g, photo=None, box=None):
        item = cols.get(g,ops.get(g))
        if photo is None:
            available = item['val_pk'] or item['tr_pk']
            if available:
                photo,box = available[0]['im']['name'],available[0]['box']
        left,right = old[g],final[g]
        mark = 1 if g in cols else 3
        labels = [np.full(len(m['f']),mark,dtype=np.uint8) for m in (left,right)]
        result = rep['instances'][g]
        cap = '配套承重柱 · 按坐斗中心与图纸柱头径装配' if 'bearing' in result else '沿用 V3 几何'
        return card(g,(left,right),labels,cameras,photo,box,cap,('原片','V3','融合版'))

    for ids,filename,title in (
        ([g for g in cols if cols[g]['shape']=='square'],'01_columns_square.png','方柱 · V3 与融合'),
        ([g for g in cols if cols[g]['shape']=='round'],'02_columns_round.png','圆柱 · V3 与融合'),
        (list(ops),'03_doors_windows_canopy.png','门窗、栏杆与披水 · V3 与融合')):
        page((other_card(g)[0] for g in ids),filename,title,615,2)

    fixed = []
    for g,v in refs['fixed_photo_review'].items():
        if g in drawing:
            sheet,box = dg_card(g,v['photo'],v['box_xyxy_px'])
        else:
            sheet,box = other_card(g,v['photo'],v['box_xyxy_px'])
        fixed.append(sheet)
    page(fixed,'07_user8_regression_check.png','八例复核 · V3 原留出裁框',1020)

    dual = []
    for g,pair in ba.DUALVIEW_DEPTH_PHOTOS.items():
        for name in pair:
            sheet,box = dg_card(g,name,None)
            dual.append((sheet,g,name,box))
    page((c for c,_,_,_ in dual),'08_dualview_outer_contours.png',
         '原片 · 纯图纸落位 · 图纸进深融合 BA',810,2)
    build_index(drawing,views,rep)
    rep['photo_review'] = {'cases':views,'dualviews':[{'instance':g,'photo':n,'crop_xyxy_px':b,
                         'used_in_target_fusion':(g,n) in used} for _,g,n,b in dual]}
    (HERE/REPORT).write_text(json.dumps(rep,indent=2,ensure_ascii=False)+'\n')
    print('Rendered 63 individual reviews, eight audit sheets and six paired views.',flush=True)


if __name__=='__main__':
    main(sys.argv[1])
