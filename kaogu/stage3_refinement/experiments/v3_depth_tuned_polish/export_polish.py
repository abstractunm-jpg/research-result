"""Export the ten requested corrections and make the audit plates."""
from collections import Counter
from functools import lru_cache
from html.parser import HTMLParser
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from polish_support import (OUT,BASE,MANUAL,CTX,BODY,EAST,FRONT_N,FRONT_S,CORNERS,REPORTED,
    ba,ct,frame_token,reviewed,read_json,page,photo_crop,camera_crop,valid_samples,dt_samples,TYPE_NAMES)
from fit_polish import tangent_for
from tune_common import VISUAL_HOLDOUT, card
from verify_outputs import ReviewLinks, center_xy, seat_mask
from adjust_depth import axis_transform

FIT='polish_photo_fit.json'
REPORT='v3_depth_tuned_polish_report.json'
MANUAL_DGS=('SJ-32_east_26','SJ-35_north_28')
MANUAL_COL='col_front_north_06'
SOUTH_COLS={'col_front_south_01','col_front_south_06'}
NORTH_COL_DGS=('SJ-33_north_08','SJ-33_north_09','SJ-33_north_10','SJ-33_north_12')
SOUTH_DGS=('SJ-35_south_27','SJ-35_south_29')
FOCUS_FRAMES={'SJ-31_east_16':'0177','SJ-31_east_17':'0171','SJ-31_east_19':'0170',
              'SJ-34_north_16':'0326','SJ-32_east_26':'0499','SJ-35_north_28':'0309',
              'SJ-35_south_27':'0467','SJ-35_south_29':'0505'}
FOCUS_SECOND={'SJ-31_east_17':'0170','SJ-31_east_19':'0171',
              'SJ-35_north_28':'0688','SJ-35_south_27':'0476','SJ-35_south_29':'0487'}


@lru_cache
def template_names(cid):
    names=[]
    for line in (Path(ba.DEFAULT_MODELS_DIR)/cid/(cid+'.obj')).read_text().splitlines():
        if line.startswith('g '):
            name=line.split()[1]
        elif line.startswith('f '):
            names.extend([name]*(len(line.split())-3))
    return np.asarray(names)


def recover_pose(d, group):
    """Recover the rigid members even when the copied vase was fitted separately."""
    f=d['f']
    if len(group['f'])!=len(f):
        assert d['gid']=='SJ-35_north_28'
        f=f[template_names('SJ-35')!='ctx_column_stub']
    if d['gid']=='SJ-32_east_26':
        kept=f[template_names('SJ-32')!='corner_vase']
        old_ids=np.unique(f)
        ids,compact=np.unique(kept,return_inverse=True)
        group={'v':group['v'][np.searchsorted(old_ids,ids)],'f':compact.reshape(-1,3)}
        f=kept
    return ba.read_context_pose({**d,'f':f},group)


def pivot_of(g,group,templates):
    """Recover the seat origin from each actual emitted mesh."""
    d=templates[g[:5]]
    p,_,_=recover_pose({'gid':g,'v_loc':d['v'],'f':d['f']},group)
    return p


def patch_plan(data,base,fit,templates):
    _,_,_,_,_,_,_,inv,old,ref,_,_,lines,groups=data
    moves={g:np.asarray(rec['delta_enu_m']) for sub in fit.values() for g,rec in sub.items()}
    pairs=ref['cylinder_surface_fit']['bearing_columns']
    columns={}
    anchors={}
    for g in (*NORTH_COL_DGS,*SOUTH_DGS):
        key=FRONT_N if g in NORTH_COL_DGS else FRONT_S
        support=pairs[g]
        p=pivot_of(g,base[g],templates)+moves[g]
        v=base[support]['v']
        z=v[:,2].max()
        top=center_xy(v[v[:,2]>=z-.00002])
        q=p[:2]-top
        if key==FRONT_N:
            t=tangent_for(lines[key]['normal'],key)[:2]
            q=(q@t)*t
            dz=0.
        else:
            # Use the same seat contact convention as the restored northeast
            # corner, including in the body-only OBJ.
            dz=p[2]-z
        columns[support]=np.r_[q,dz]
        anchors[g]={'column':support,'column_move_enu_m':columns[support].tolist()}
    return moves,columns,anchors


def shift_column(mesh,delta):
    result=mesh.copy()
    result[:,:2]+=delta[:2]
    bottom=mesh[:,2].min()
    top=mesh[:,2].max()
    result[:,2]+=delta[2]*(mesh[:,2]-bottom)/(top-bottom)
    return result


def south_corner_shaft(mesh,delta):
    moved=shift_column(mesh,delta)
    z0,z1=moved[:,2].min(),moved[:,2].max()
    foot=moved[moved[:,2]==z0]
    center=center_xy(foot)
    rel=foot[:,:2]-center
    radius=np.linalg.norm(rel,axis=1)
    circle=rel[radius>.13]
    circle=circle[np.argsort(np.arctan2(circle[:,1],circle[:,0]))]
    head=circle*.115/np.linalg.norm(circle,axis=1)[:,None]
    rings=((z0,circle),(z1-.75,circle),(z1-.455,head),(z1,head))
    vertices=np.vstack([np.c_[center+outline,np.full(len(outline),z)] for z,outline in rings])
    faces=[]
    n=len(circle)
    for i in range(3):
        for j in range(n):
            p,k=i*n,(j+1)%n
            faces.extend(((p+j,p+k,p+n+j),(p+k,p+n+k,p+n+j)))
    for j in range(1,n-1):
        faces.extend(((0,j+1,j),(3*n,3*n+j,3*n+j+1)))
    return vertices,np.asarray(faces)


def export_obj(name,moves,columns):
    base=ba.load_obj_by_group(BASE/name)
    newest=ba.load_obj_by_group(MANUAL/name)
    changed={}
    for g,old in base.items():
        if g in (*MANUAL_DGS,MANUAL_COL):
            changed[g]=(newest[g]['v'],newest[g]['f'])
        elif g in moves:
            changed[g]=(old['v']+moves[g],old['f'])
        elif g in SOUTH_COLS:
            changed[g]=south_corner_shaft(old['v'],columns[g])
        elif g in columns:
            changed[g]=(shift_column(old['v'],columns[g]),old['f'])
        else:
            changed[g]=(old['v'],old['f'])
    ba.write_grouped_obj(str(OUT/name),changed)
    final=ba.load_obj_by_group(OUT/name)
    assert len(final)==131 and set(final)==set(base)==set(newest)
    nochange=0
    for g,f in final.items():
        np.testing.assert_array_equal(f['f'],changed[g][1])
        np.testing.assert_allclose(f['v'],changed[g][0],atol=.0000051,rtol=0)
        if g in (*MANUAL_DGS,MANUAL_COL):
            np.testing.assert_array_equal(f['v'],newest[g]['v'])
        if np.array_equal(f['f'],base[g]['f']) and np.array_equal(f['v'],base[g]['v']):
            nochange+=1
    return final,nochange


def visible_parts(g,m,side_column=None):
    f,tags=ct.template_face_labels(g[:5])
    if len(m['f'])==len(f):
        np.testing.assert_array_equal(m['f'],f)
        return m,tags
    assert g=='SJ-35_north_28' and side_column is not None
    sel=tags!=1
    _,idx=np.unique(f[sel],return_inverse=True)
    np.testing.assert_array_equal(m['f'],idx.reshape(-1,3))
    z=side_column['v'][:,2]
    rings=np.unique(np.round(z,5))
    use=z>=rings[-2]-.00001
    faces=side_column['f'][use[side_column['f']].all(axis=1)]
    keep,ix=np.unique(faces,return_inverse=True)
    connected={'v':np.vstack([m['v'],side_column['v'][keep]]),
               'f':np.vstack([m['f'],ix.reshape(-1,3)+len(m['v'])])}
    return connected,np.r_[tags[sel],np.ones(len(faces),dtype=np.uint8)]


def input_pose(d,mesh):
    pivot,scale,rot=recover_pose(d,mesh)
    crease=d['c_pts'].copy()
    crease[:,:2]=crease[:,:2]@rot
    return crease*scale+pivot


def dt_on_common_support(a,b,v,detail):
    q,r=((camera_crop(x,v)) for x in (a,b))
    good=valid_samples(*q,v)&valid_samples(*r,v)
    if detail:
        good&=v['hlr_vis']>.5
    if good.sum()<(6 if detail else 4):
        return None
    if detail:
        bins=v['ori_bins'][good]
        return [float(np.median(dt_samples(v['raw_dt'],x[good],y[good],bins))) for x,y,z in (q,r)]
    return [float(np.median(ba.bilinear_sample(v['raw_dt'][2],x[good],y[good]))) for x,y,z in (q,r)]


def metrics(data,base,final,cols_changed,fit):
    cols,dgs,ops,split,sha,roof,cams,inv,old,ref,prev,centers,lines,groups=data
    assert Counter(k for g,k,*_ in split)=={'tr_pk':1023,'val_pk':416} and roof==0
    assert hashlib.sha256(json.dumps(split,separators=(',',':')).encode()).hexdigest()==sha
    points={(g,r['photo']) for g,d in fit['ordinary'].items() for r in d['observations']}
    blocked_cols={(ref['cylinder_surface_fit']['bearing_columns'][g],n) for g,n in points
                  if g in ref['cylinder_surface_fit']['bearing_columns']}
    reports={}
    for g,q in ref['instances'].items():
        obj=q['kind']
        if obj=='op':
            earlier=q['val_dt_3b_px']
            reports[g]={'dt_px':[earlier,earlier],'kind':obj,'common_terms':q['n_val']}
            continue
        d=dgs[g] if obj=='dg' else cols[g]
        old_v=base[g]['v']; new_v=final[g]['v']
        scores=[]
        for v in d['val_pk']:
            n=v['im']['name']
            if frame_token(n) in VISUAL_HOLDOUT or (g,n) in points|blocked_cols:
                continue
            if obj=='dg':
                a,b=[input_pose(d,m[g]) for m in (base,final)]
                pairs=[(a,b)]
            else:
                r=q['diam_final_cm']/200.
                shapes=[]
                for geom in (old_v,new_v):
                    z=geom[:,2]
                    xy=center_xy(geom[z>=z.max()-.00003])
                    shape=q['shape']
                    shapes.append(ba.col_tangent_pts_3d(xy,r,z.min(),z.max(),v['im'],shape=shape,n_z=16))
                pairs=list(zip(*shapes))
            for a,b in pairs:
                y=dt_on_common_support(a,b,v,obj=='dg')
                if y is not None:
                    scores.append(y)
        reports[g]={'dt_px':np.median(scores,axis=0).round(4).tolist() if scores else [None,None],
                    'kind':obj,'common_terms':len(scores)}
    agg={}
    for key in ('all','dg','col','op'):
        values=[r['dt_px'] for r in reports.values() if (key=='all' or r['kind']==key) and r['dt_px'][0] is not None]
        agg[key]={'n':len(values),'before_after_median_px':np.median(values,axis=0).round(3).tolist()}
    return {'paired':agg,'components':reports,'focus':{g:reports[g] for g in REPORTED},
            'source_split':{'sha256':sha,'train':1023,'heldout':416},
            'excluded_direct_picks':sorted(points|blocked_cols),
            'method':'V3 原始裁框和原照片分组。逐构件排除本轮用来取点的原片、旧手工控制片及柱的关联裁片；在前后共同可见采样上复核。'}


def geometry(data,before,after,templates,moves,anchors):
    _,_,_,_,_,_,cams,inv,old,ref,prev,centers,lines,groups=data
    p0={g:pivot_of(g,before[g],templates) for g in inv}
    p1={g:pivot_of(g,after[g],templates) for g in inv}
    rows={}
    for g,r in inv.items():
        row=r['facade']+'/'+r['zone']
        n=lines[row]['normal']
        t=tangent_for(n,row)
        w=p1[g]-p0[g]
        rows[g]={'relative_depth_tangent_z_cm':[
             float(100*w[:2]@n),float(100*w@t),float(100*w[2])],
             'delta_enu_cm':(100*w).round(5).tolist()}
    assert max(abs(rows[g]['relative_depth_tangent_z_cm'][0]) for g in moves if g not in SOUTH_DGS)<.002
    slots={}
    for row,axisidx in ((EAST,1),(FRONT_N,0)):
        n=lines[row]['normal']
        t=tangent_for(n,row)
        ids=sorted([g for g,r in inv.items() if r['facade']+'/'+r['zone']==row],
                   key=lambda g:inv[g]['cad_xyz_m'][axisidx])
        after_t=[float(p1[g]@t) for g in ids]
        after_gap=np.diff(after_t)
        assert min(after_gap)>.23,(row,[(a,b,round(float(gap),3)) for a,b,gap in zip(ids[:-1],ids[1:],after_gap) if gap<.25])
        before_t=[float(p0[g]@t) for g in ids]
        slots[row]={'cad_order':ids,'before_after_each_spacing_cm':
                         [np.round(100*np.diff(before_t),4).tolist(),np.round(100*after_gap,4).tolist()]}
    contact={}
    for g,c in ref['cylinder_surface_fit']['bearing_columns'].items():
        err=[]
        for model,poses in ((before,p0),(after,p1)):
            v=model[c]['v']; top=v[:,2].max()
            head=v[v[:,2]>=top-.00005]
            cap=center_xy(head)-poses[g][:2]
            err.append((100*float(np.linalg.norm(cap)),100*float(poses[g][2]-top)))
        contact[g]={'column':c,'before_after_xy_cm':[a[0] for a in err],
                    'before_after_seat_z_minus_column_z_cm':[a[1] for a in err]}
    assert max(contact[g]['before_after_xy_cm'][1] for g in SOUTH_DGS)<.002
    assert max(abs(contact[g]['before_after_seat_z_minus_column_z_cm'][1]) for g in SOUTH_DGS)<.002
    # Diameter is measured from the photographed stub or the exact manually
    # restored shaft head when the duplicate stub was removed.
    dia={}
    for g,r in inv.items():
        cid=r['type']
        expected={'SJ-30':310,'SJ-32':310,'SJ-33':230,'SJ-35':230}.get(cid)
        if expected is None: continue
        if g in ('SJ-35_north_28',*SOUTH_DGS):
            support=ref['cylinder_surface_fit']['bearing_columns'][g]
            v=after[support]['v']
            vv=v[v[:,2]>=v[:,2].max()-.00001]
        else:
            f,tags=ct.template_face_labels(cid)
            vv=after[g]['v'][np.unique(f[tags==1])]
        mm=2000*float(np.linalg.norm(vv[:,:2]-center_xy(vv),axis=1).max())
        assert abs(mm-expected)<.05,(g,mm)
        dia[g]={'diameter_mm':mm,'nominal_mm':expected}
    return rows,slots,contact,dia


def pick_photo(g,obs,prior,cams,extra=None):
    prev=prior['photo_reviews'][g]['photo']
    frame=extra if extra else FOCUS_FRAMES.get(g)
    if frame:
        if prev and frame_token(prev)==frame:
            return prev
        names=[name for name in cams if frame_token(name)==frame]
        if prev is None:
            return names[0]
        pivot=int(prev.split('_')[1])
        return min(names,key=lambda n:abs(int(n.split('_')[1])-pivot))
    if g in obs:
        return obs[g]['observations'][0]['photo']
    return prev


def draw_reviews(data,base,final,prior,fit,records):
    _,_,_,_,_,_,cams,inv,old,ref,prev,centers,lines,groups=data
    (OUT/'cases').mkdir(exist_ok=True)
    def panel(g,photo=None,extra=False):
        if photo is None:
            photo=pick_photo(g,fit['ordinary'],prior,cams,FOCUS_SECOND[g] if extra else None)
        before,t0=visible_parts(g,base[g])
        after,t1=visible_parts(g,final[g],final[MANUAL_COL] if g=='SJ-35_north_28' else None)
        d,t,z=records[g]['relative_depth_tangent_z_cm']
        d,t,z=(0 if abs(q)<.05 else q for q in (d,t,z))
        meta=f'相对上一版    进深 {d:+.1f} cm    沿檐 {t:+.1f} cm    高度 {z:+.1f} cm'
        if g in MANUAL_DGS:meta+='    手工校准版'
        return card(g,(before,after),(t0,t1),cams,photo,None,meta,
                    ('原片','上轮进深精修','本轮逐件精修'))
    allviews={}
    for g in inv:
        n=pick_photo(g,fit['ordinary'],prior,cams)
        review,box=panel(g,n)
        review.save(OUT/'cases'/f'{g}.png',compress_level=4)
        allviews[g]={'photo':n,'crop_xyxy_px':box}
    def get_cards():
        for g in REPORTED:
            with Image.open(OUT/'cases'/f'{g}.png') as a:
                yield a.copy()
            if g in FOCUS_SECOND:
                alt,_=panel(g,extra=True)
                yield alt
    page(get_cards(),OUT/'user10_polish_review.png','10 项逐件精修 · 原片／上轮／本轮',790,2)
    # Include the two context views that make the formerly ambiguous slots
    # easiest to count against their neighbours.
    plate=[]
    for g in ('SJ-31_east_16','SJ-34_north_16','SJ-35_south_27','SJ-35_south_29'):
        for alternate in (False,True):
            if alternate and g not in FOCUS_SECOND:continue
            pa,_=panel(g,extra=alternate)
            plate.append(pa)
    page(plate,OUT/'slot_corner_checks.png','槽位与前殿南角科复核',800,2)
    return allviews


def make_index(inv):
    links='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>斗栱 10 项逐件精修</title><style>body{margin:0;background:#eef4f9;color:#183047;font:16px system-ui,sans-serif}main{max-width:1300px;margin:auto;padding:20px}details{margin:12px 0;padding:12px;background:white;border:1px solid #cad9e4;border-radius:8px}summary{font-weight:650;cursor:pointer}img{display:block;width:100%;height:auto;margin-top:12px}a{color:#006986}</style><main>
<h1>斗栱 10 项逐件精修</h1><p>左为原片，中为上轮进深精修，右为本轮逐件精修。遮挡件用同尺度模型端视。</p>
<p><a href="user10_polish_review.png">全部重点件</a> · <a href="slot_corner_checks.png">实物槽位和南角科</a> · <a href="v3_depth_tuned_polish_report.json">验收报告</a> · <a href="stage3_ba_facade_with_ctx.obj">含上下文 OBJ</a> · <a href="stage3_ba_facade_refined.obj">本体 OBJ</a></p>'''
    html=[links]
    html.append('<p>重点构件 '+ ' · '.join(f'<a href="cases/{g}.png">{g}</a>' for g in REPORTED)+'</p>')
    for c,label in TYPE_NAMES.items():
        subset=[g for g,r in inv.items() if r['type']==c]
        html.append(f'<details><summary>{c} {label} · {len(subset)} 件</summary>')
        html.extend(f'<a href="cases/{g}.png"><img src="cases/{g}.png" alt="{g}" loading="lazy"></a>' for g in subset)
        html.append('</details>')
    (OUT/'index.html').write_text('\n'.join([*html,'</main></html>']))


def main(cache):
    data,base,prior=reviewed(cache)
    _,_,_,_,_,_,cams,inv,old,ref,prev,centers,lines,groups=data
    fit=read_json(OUT/FIT)
    templates={c:ba.load_grouped_dougong_template(ba.DEFAULT_MODELS_DIR,c) for c in TYPE_NAMES}
    moves,columns,anchors=patch_plan(data,base,fit,templates)
    after,a=export_obj(CTX,moves,columns)
    _,b=export_obj(BODY,moves,columns)
    rows,slots,contact,diameters=geometry(data,base,after,templates,moves,anchors)
    cal=metrics(data,base,after,columns,fit)
    print('DT evaluation',cal['paired'],flush=True)
    print('Minimum adjacent gap cm', {k:min(q['before_after_each_spacing_cm'][1]) for k,q in slots.items()},flush=True)
    print('Column contacts for north and south corrections',{g:contact[g] for g in anchors},flush=True)
    manual_log=read_json(MANUAL/'manual_corner_alignment_report.json')
    report={'reference':str(BASE),'ordinary_rows_locked_cm':{k:v['normal_delta_cm'] for k,v in prior['rows'].items()},
      'corner_exceptions_zh':'两处已验收角科按手工版逐顶点恢复。前殿南两角为单件实物投影校正，沿檐和深度可相对整排单独偏移；两根南角柱同步居中承托。此版角科不是全局檐线闭合状态。',
      'user_checklist_groups':{
        '1_2_3_9':{'scope':'抱厦东各平身科','instances':[g for g in fit['ordinary'] if g.startswith('SJ-31_east')]},
        '4':{'scope':'0177 的正确实体槽位','instances':['SJ-31_east_16']},
        '5':{'scope':'无树遮挡帧沿檐、局部抬高','instances':['SJ-31_east_17','SJ-31_east_19']},
        '6':{'scope':'逐顶点复用手工角科及原配东北柱头','instances':list(MANUAL_DGS)+[MANUAL_COL]},
        '7_8':{'scope':'前殿北独立槽位与柱顶沿檐居中','instances':list(groups[FRONT_N])},
        '10':{'scope':'前殿南角科三视角檩端及角柱居中','instances':list(SOUTH_DGS)}},
      'instance_geometry':rows,'installed_manual_sources':{g:manual_log[g] for g in MANUAL_DGS},
      'axis_slot_check':slots,'feature_fit':fit,'heldout_dt':cal,'column_top':contact,
      'column_adjustments':anchors,'column_head_diameters':diameters,
      'outputs':{'groups_in_each_OBJ':131,'unchanged_groups_body_context':[b,a]}}
    (OUT/REPORT).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    report['photo_review']=draw_reviews(data,base,after,prior,fit,rows)
    make_index(inv)
    (OUT/REPORT).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('Exported both OBJ versions and all 63 comparisons.',flush=True)


if __name__=='__main__':
    main(sys.argv[1])
