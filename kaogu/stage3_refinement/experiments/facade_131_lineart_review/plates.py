"""Render large, sparse four-column photo and lineart comparisons."""
from html import escape

import cv2
import numpy as np
from PIL import Image, ImageDraw

from common import OUT, ba, chip, font, geometry_lines, original, photo_lineart, project, silhouette, view, z_buffer
from openings import WALL_APERTURES, exterior_face, occlusion, packets, perimeter_points, line_distance

SIDE = 360
GAP = 10
WIDTH = 4*SIDE + 5*GAP
ROW = SIDE+112
BG = '#102233'
HEADINGS = ('原片','线稿 ＋ 底稿','线稿 ＋ 精修','原片 ＋ 最终轮廓')
PALETTE = ((38,106,153),(15,143,120),(94,250,209))
GROUPS = {'openings':'门窗、栏杆与披水','dougong':'斗栱','square':'方柱','round':'圆柱'}
TYPES = {'SJ-21':'抱厦栏杆','SJ-23':'前殿窗','SJ-24':'前殿门','SJ-25':'后殿单扇门',
         'SJ-26':'后殿圆窗','SJ-28':'后殿门','SJ-39':'披水','SJ-30':'抱厦柱头科',
         'SJ-31':'抱厦平身科','SJ-32':'抱厦角科','SJ-33':'前殿柱头科','SJ-34':'前殿平身科','SJ-35':'前殿角科'}


def project_box(im, before, after):
    pts = np.vstack((before['v'],after['v']))
    u,v,z = ba.project_pts_pinhole(pts,im)
    if z.min() <= .5:
        return None
    lo,hi = np.array([u.min(),v.min()]),np.array([u.max(),v.max()])
    span = hi-lo
    center = (lo+hi)/2
    half = .5*np.maximum(span,.60*span.max())+.13*span.max()
    bounds = np.r_[np.maximum(center-half,0),np.minimum(center+half,[im['cam']['w'],im['cam']['h']])].astype(int)
    return bounds if np.all(bounds[2:]-bounds[:2]>30) else None


def warp(base, base_box, record, interpolation):
    w,h = record['size']
    x0,y0,x1,y1 = base_box
    xs = ((record['box'][0]-x0)+(np.arange(w)+.5)/record['scale'][0])*base.shape[1]/(x1-x0)-.5
    ys = ((record['box'][1]-y0)+(np.arange(h)+.5)/record['scale'][1])*base.shape[0]/(y1-y0)-.5
    x,y = np.meshgrid(xs.astype(np.float32), ys.astype(np.float32))
    return cv2.remap(base,x,y,interpolation,borderMode=cv2.BORDER_CONSTANT,borderValue=0)


def accepted_packets(g, item, before, final, category, normal):
    if g == 'SJ-32_east_21':
        return []
    options = []
    c = final['v'].mean(axis=0)
    for p in packets(item):
        im = p['im']
        q = im['C']-c
        if category=='dougong' and q[2]/np.linalg.norm(q)>np.sin(np.radians(-1)):
            continue
        box = project_box(im,before,final)
        if box is None:
            continue
        occ = float(np.mean(p['vis'])) if p['vis'] is not None else .86
        if occ < .43:
            continue
        head_on = abs(q[:2]@normal)/max(1.e-6,np.linalg.norm(q[:2]))
        if category=='openings' and head_on<.22:
            continue
        quality = p['sc']*(.5+.5*occ)
        if category=='openings':
            quality *= .52+.48*head_on
        options.append((p,box,quality,any(p is other for other in item['val_pk'])))
    return sorted(options,key=lambda x:x[2],reverse=True)


def key_lines(mesh, record, depth, outer, category, col):
    if col in ('SJ-26','SJ-27'):
        return outer.copy()
    scale = max(np.ptp(mesh['v'],axis=0))
    segments = geometry_lines(mesh,max(.08,scale*.09))
    xy,z = project(segments,record)
    px_length = np.linalg.norm(xy[:,1]-xy[:,0],axis=1)
    spans = cv2.distanceTransform((~outer).astype(np.uint8),cv2.DIST_L2,3)
    relaxed = cv2.erode(depth,np.ones((3,3),np.uint8))
    line = outer.copy()
    inside = cv2.dilate(outer.astype(np.uint8),np.ones((13,13),np.uint8))
    kept = 0
    n = 2 if category in ('square','round') else 4
    for i in np.argsort(px_length)[::-1][:100]:
        if kept>=n or px_length[i]<23 or (z[i]<.5).any():
            break
        alpha = np.linspace(0,1,int(px_length[i])+2)[:,None]
        points = segments[i,0]*(1-alpha)+segments[i,1]*alpha
        pos, dep = project(points,record)
        x,y = np.rint(pos).astype(int).T
        h,w = line.shape
        x,y = x.clip(0,w-1),y.clip(0,h-1)
        sx,sy = np.rint((pos+.5)*2-.5).astype(int).T
        sx,sy = sx.clip(0,2*w-1),sy.clip(0,2*h-1)
        keep = (1/(dep-.004)>=relaxed[sy,sx]) & (inside[y,x]==0) & (spans[y,x]>5)
        spans_idx = np.split(np.flatnonzero(keep),np.flatnonzero(np.diff(np.flatnonzero(keep))>1)+1)
        run = max(spans_idx,key=len)
        if len(run)<17:
            continue
        tmp = np.zeros(line.shape,np.uint8)
        cv2.polylines(tmp,[np.int32(np.rint(pos[run]))],False,1,1,cv2.LINE_8)
        line |= tmp.astype(bool)
        inside |= cv2.dilate(tmp,np.ones((19,19),np.uint8))
        kept += 1
    return line


def paint(background, mask, color):
    result = background.copy()
    result[mask] = color
    return result


def photo_row(g, p, box, before, final, category, columns):
    rec = view(p['im'],box,SIDE)
    photo = chip(original(p['im']['name']),rec)
    base = view(p['im'],p['box'],512,rays=False)
    line, source = photo_lineart(g,base,p)
    fine = warp(line,p['box'],rec,cv2.INTER_LINEAR)
    if p['vis'] is None:
        permitted = np.ones(fine.shape,bool)
    else:
        permitted = warp(p['vis'].astype(np.float32),p['box'],rec,cv2.INTER_NEAREST)>.5
    if category=='openings':
        permitted &= occlusion(rec,final,columns,{**p,'vis':None})
    depths = [z_buffer(mesh,rec) for mesh in (before,final)]
    outer = [silhouette(depth,rec['size']) for depth in depths]
    outlines = []
    for mesh, contours,depth in zip((before,final),outer,depths):
        outlines.append(key_lines(mesh,rec,depth,contours,category,g[:5]) & permitted)
    local = cv2.dilate((outer[0]|outer[1]).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(35,35)))>0
    muted = np.uint8(np.clip(247-(72+103*local)*fine,0,255))
    muted = np.repeat(muted[:,:,None],3,axis=2)
    dt = ba._lineart_to_4ori_raw_dt(fine,local & permitted,dt_cap=24.)
    scores, counts = [], []
    for mesh,depth in zip((before,final),depths):
        xyz,bins,_ = perimeter_points(mesh,rec,permitted,depth)
        score = line_distance((rec,xyz,bins,dt,permitted),np.zeros(3)) if len(xyz)>=12 else None
        scores.append(None if score is None else round(score,3))
        counts.append(len(xyz))
    pane = [photo,paint(muted,outlines[0],PALETTE[0]),paint(muted,outlines[1],PALETTE[1]),
            paint(photo,outer[1] & permitted,PALETTE[2])]
    return pane,{'photo':p['im']['name'],'box_xyxy_px':box.tolist(),'panel_wh_px':list(rec['size']),
                 'lineart_source':source,'audit_perimeter_distance_px':scores,'visible_outline_samples':counts,'visible_photo':True}


def end_panes(before,final,normal):
    n = np.asarray(normal[:2]); tangent = np.array([-n[1],n[0]])
    def xy(v):
        return np.c_[v[:,:2]@tangent,-v[:,2]]
    joined = xy(np.vstack([before['v'],final['v']]))
    scale = (SIDE-66)/np.ptp(joined,axis=0).max()
    center = .5*(joined.min(axis=0)+joined.max(axis=0))
    silhouettes = []
    for mesh in (before,final):
        pix = np.int32(np.rint((xy(mesh['v'])-center)*scale+SIDE/2))
        bg = np.zeros((SIDE,SIDE),np.uint8)
        for f in mesh['f']:
            cv2.fillConvexPoly(bg,pix[f],1)
        contours,_ = cv2.findContours(bg,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        silhouettes.append(cv2.drawContours(np.zeros_like(bg),contours,-1,1,1).astype(bool))
    clean = np.full((SIDE,SIDE,3),246,np.uint8)
    return [None,paint(clean,silhouettes[0],PALETTE[0]),paint(clean,silhouettes[1],PALETTE[1]),None]


def draw_row(g, category, shift, baseline, panes, audit):
    card = Image.new('RGB',(WIDTH,ROW),BG)
    dr = ImageDraw.Draw(card)
    dr.text((GAP,5),g+' · '+TYPES.get(g[:5],GROUPS[category]),font=font(24,True),fill='#edf6fc')
    delta = '　'.join(f'{k} {v:+.2f}' for k,v in zip(('进深','沿墙／沿檐','高度'),shift))
    dr.text((570,9),delta+' cm',font=font(16),fill='#b5d3e3')
    if 'photo' in audit:
        vals = audit['audit_perimeter_distance_px']
        text = '　 ·　'.join((audit['photo'][-10:-4],baseline,'线稿边距 '+(' → '.join(f'{i:.2f}' for i in vals)+' px' if None not in vals else '有效外边不足')))
    else:
        text = '原片受遮挡　·　底稿与新版为同尺度端视'
    dr.text((GAP,41),text,font=font(16),fill='#bdd2e0')
    headers = HEADINGS if 'photo' in audit else ('原片','底稿端视','新版端视','原片叠图')
    for i,(label,pix) in enumerate(zip(headers,panes)):
        x = GAP+i*(SIDE+GAP)
        dr.text((x,70),label,font=font(17,True),fill='#83ead9' if i>1 else '#eff6fa')
        dr.rectangle((x,98,x+SIDE-1,98+SIDE-1),fill='#0a1623')
        if pix is None:
            dr.text((x+86,256),'无合格无遮挡视角',font=font(19),fill='#b6cfdd')
        else:
            height,width = pix.shape[:2]
            card.paste(Image.fromarray(pix),(x+(SIDE-width)//2,98+(SIDE-height)//2))
    return card


def render_case(g, category, item, before, final, normal, shift, columns):
    if g[:5] in WALL_APERTURES:
        before,final = exterior_face(before,normal),exterior_face(final,normal)
    opts = accepted_packets(g,item,before,final,category,normal)
    baseline = '底稿为上轮验收版' if category=='openings' else '底稿为原版 V3'
    if not opts:
        panes = end_panes(before,final,normal)
        audit = [{'visible_photo':False,'reason':'没有合格无遮挡原片','same_scale_end_view':True}]
        cards = [draw_row(g,category,shift,baseline,panes,audit[0])]
        thumbs = panes[1:3]
    else:
        def render(option):
            packet, box, _, _ = option
            return photo_row(g,packet,box,before,final,category,columns)

        first = opts[0]
        main = render(first)
        if category=='openings' and min(main[1]['visible_outline_samples'])<25:
            for candidate in opts[1:4]:
                trial = render(candidate)
                if min(trial[1]['visible_outline_samples'])>min(main[1]['visible_outline_samples']):
                    first,main = candidate,trial
                if min(main[1]['visible_outline_samples'])>=25:
                    break
        chosen = [main]
        if category=='openings' and len(opts)>1:
            def second(q):
                sep = abs((q[0]['az']-first[0]['az']+180)%360-180)
                return (q[3], min(sep,30)/30+.25*q[2]/first[2])
            alternatives = sorted((q for q in opts if q is not first),key=second,reverse=True)
            secondary = render(alternatives[0])
            if min(secondary[1]['visible_outline_samples'])<25:
                for candidate in alternatives[1:4]:
                    trial = render(candidate)
                    if min(trial[1]['visible_outline_samples'])>min(secondary[1]['visible_outline_samples']):
                        secondary = trial
                    if min(secondary[1]['visible_outline_samples'])>=25:
                        break
            chosen.append(secondary)
        cards,audit = [],[]
        for i,(panes,rec) in enumerate(chosen):
            if not i:
                thumbs = (panes[0],panes[3])
            cards.append(draw_row(g,category,shift,baseline,panes,rec))
            audit.append(rec)
    image = Image.new('RGB',(WIDTH,len(cards)*ROW+(len(cards)-1)*7),'#d2e0eb')
    for i,card in enumerate(cards):
        image.paste(card,(0,i*(ROW+7)))
    image.save(OUT/'cases'/f'{g}.png',compress_level=4)
    return audit,thumbs


def saved_thumbs(g, first_view):
    with Image.open(OUT/'cases'/f'{g}.png') as image:
        if first_view['visible_photo']:
            w,h = first_view['panel_wh_px']
            indexes = (0,3)
        else:
            w=h=SIDE
            indexes = (1,2)
        y = 98+(SIDE-h)//2
        cuts = []
        for i in indexes:
            x = GAP+i*(SIDE+GAP)+(SIDE-w)//2
            cuts.append(np.array(image.crop((x,y,x+w,y+h)).convert('RGB')))
    return cuts


def overview(entries, title, filename):
    width,height = 296,174
    columns = 4
    sheet = Image.new('RGB',(columns*(width+8)+8,57+(height+8)*((len(entries)+columns-1)//columns)),'#dce8f0')
    draw = ImageDraw.Draw(sheet)
    draw.text((9,6),title+' · 原片与最终轮廓',font=font(29,True),fill='#112a42')
    for i,(g,panes) in enumerate(entries):
        x,y = 8+(i%columns)*(width+8),52+(i//columns)*(height+8)
        draw.rectangle((x,y,x+width-1,y+height-1),fill=BG)
        draw.text((x+8,y+3),g,font=font(17,True),fill='#f0f6fb')
        for j,p in enumerate(panes):
            src = Image.fromarray(p)
            src.thumbnail((142,140),Image.Resampling.LANCZOS)
            sheet.paste(src,(x+4+j*146+(142-src.width)//2,y+31+(140-src.height)//2))
    sheet.save(OUT/filename,compress_level=4)


def index(groups, reports, medians):
    summary = '　·　'.join(f'{name} {len(groups[key])} 件' for key,name in GROUPS.items())
    head = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>礼拜殿 · 131 件立面线稿总检</title><style>
    *{{box-sizing:border-box}}body{{margin:0;background:#edf3f7;color:#102a42;font:16px system-ui,sans-serif}}main{{max-width:1530px;padding:22px;margin:auto}}h1{{margin:0 0 8px;font-size:32px}}a{{color:#075a75}}nav{{display:flex;gap:16px;flex-wrap:wrap;margin:18px 0}}details{{background:#fff;border:1px solid #cad9e4;border-radius:7px;margin:10px 0;padding:10px 14px}}summary{{font-weight:650;cursor:pointer}}img{{display:block;width:100%;height:auto;margin:9px 0}}article{{border-top:1px solid #dce5ea;margin-top:9px;padding-top:6px}}small{{color:#496274}}html{{scroll-padding-top:12px}}
    </style></head><body><main><h1>礼拜殿 · 131 件立面线稿总检</h1><p>{summary}</p>
    <p>门窗类复核视角的同裁框线稿边距中位数 {medians[0]:.2f} → {medians[1]:.2f} px（208 px 长边）。打开单件图可查看全尺寸四栏和逐视角数值。</p>
    <nav>{''.join(f'<a href="#{k}">{name}</a>' for k,name in GROUPS.items())}</nav>
    <nav><a href="overview_openings_18.png">门窗类总览</a><a href="overview_columns_50.png">柱子总览</a><a href="overview_dougong_63_types.png">斗栱总览</a><a href="stage3_ba_facade_with_ctx.obj">含上下文 OBJ</a><a href="stage3_ba_facade_refined.obj">本体 OBJ</a><a href="facade_131_lineart_report.json">逐件报告</a></nav>'''
    result = [head]
    for key,name in GROUPS.items():
        opened = ' open' if key=='openings' else ''
        result.append(f'<details id="{key}"{opened}><summary>{name} · {len(groups[key])} 件</summary>')
        for g in groups[key]:
            src, ident = f'cases/{g}.png',escape(g)
            tag = '　<small>同尺度端视</small>' if not reports[g][0]['visible_photo'] else ''
            result.append(f'<article id="{ident}"><a href="{src}">{ident}</a>{tag}<a href="{src}"><img loading="lazy" src="{src}" alt="{ident} 四列线稿对照"></a></article>')
        result.append('</details>')
    result.append('</main><script>document.querySelectorAll("nav a[href^=\"#\"]").forEach(a=>a.onclick=()=>{document.querySelector(a.hash).open=true})</script></body></html>')
    (OUT/'index.html').write_text('\n'.join(result),encoding='utf-8')
