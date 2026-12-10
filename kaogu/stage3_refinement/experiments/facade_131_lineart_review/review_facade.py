"""Build both facade meshes and the 131-instance lineart gallery."""
import argparse
from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from common import BASE, BODY, CTX, DRAW, OUT, RADIUS, V3, axis_transform, ba, load_baseline, read_json, registration, save_json
from openings import fit_opening
from walls import calibrate
from trim import actual_parts, trim_context
from plates import GROUPS, index, overview, render_case, saved_thumbs


def context_body(mesh,g):
    faces,tag = actual_parts(g,mesh)
    return faces[np.array([not k.startswith('ctx_') for k in tag])]


def pack_context(mesh,g,triangles):
    body = context_body(mesh,g)
    np.testing.assert_array_equal(triangles[:len(body)],mesh['v'][body])
    rest = np.round(triangles[len(body):],5)
    cross = np.cross(rest[:,1]-rest[:,0],rest[:,2]-rest[:,0])
    rest = rest[np.linalg.norm(cross,axis=1)>1.e-10]
    added,indices = np.unique(rest.reshape(-1,3),axis=0,return_inverse=True)
    full = np.vstack([mesh['v'],added])
    f = np.vstack([body,indices.reshape(-1,3)+len(mesh['v'])])
    used, compact = np.unique(f,return_inverse=True)
    return full[used],compact.reshape(-1,3)


def export(data, baseline, fits, tms):
    after = {}
    checks = {}
    for name in (BODY,CTX):
        prior = baseline[name]
        out = {}
        for g,m in prior.items():
            if g in fits:
                out[g] = m['v']+fits[g]['delta_enu_m'],m['f']
            elif name==CTX and g in tms:
                out[g] = pack_context(m,g,tms[g])
            else:
                out[g] = m['v'],m['f']
        ba.write_grouped_obj(str(OUT/name),out)
        after[name] = ba.load_obj_by_group(OUT/name)
        assert len(prior)==131 and set(after[name])==set(prior)
        unchanged = Counter()
        for g,m in after[name].items():
            old = prior[g]
            np.testing.assert_array_equal(m['f'],out[g][1])
            np.testing.assert_allclose(m['v'],out[g][0],rtol=0,atol=.0000051)
            assert np.isfinite(m['v']).all()
            if g in data[0] or (g in data[1] and name==BODY):
                np.testing.assert_array_equal(m['v'],old['v'])
                np.testing.assert_array_equal(m['f'],old['f'])
                unchanged['columns' if g in data[0] else 'dougong']+=1
            elif g in data[1]:
                body = context_body(old,g)
                np.testing.assert_array_equal(m['v'][m['f'][:len(body)]],old['v'][body])
                unchanged['dougong']+=1
            else:
                r=fits[g]
                coords = m['v'][:,:2]@r['normal']
                if g.startswith('SJ-39'):
                    measured = coords.min()
                elif g.startswith('SJ-21'):
                    measured = (coords.min()+coords.max())/2
                else:
                    measured = coords.max()
                err = float(measured-r['measured_plane_m'])
                assert abs(err)<.000010, (g,name,err)
                r.setdefault('obj_contact_error_mm',{})[name] = err*1000
        assert unchanged=={'columns':50,'dougong':63}
        checks[name] = dict(groups=len(prior),unchanged_columns=50,unchanged_bracket_bodies=63,
                            all_vertices_finite=True)
    return after, checks


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.items=[]

    def handle_starttag(self,tag,attrs):
        if tag in ('a','img'):
            self.items.append(dict(attrs)['href' if tag=='a' else 'src'])


def validate_gallery(groups):
    expected = {f'cases/{g}.png' for group in groups.values() for g in group}
    actual = {f'cases/{p.name}' for p in (OUT/'cases').glob('*.png')}
    assert expected==actual and len(actual)==131
    parser = Links()
    parser.feed((OUT/'index.html').read_text())
    assert expected.issubset(parser.items)
    for p in parser.items:
        if not p.startswith('#'):
            assert (OUT/p).is_file(), p
    for p in sorted(actual)+['overview_openings_18.png','overview_columns_50.png','overview_dougong_63_types.png']:
        with Image.open(OUT/p) as image:
            image.verify()


def main(cache, scratch):
    cv2.setNumThreads(2)
    data=load_baseline(cache)
    cols,dgs,ops,split,sha,roof,cameras,inventory,_,report,_,_,lines,_=data
    assert (len(cols),len(dgs),len(ops),roof)==(50,63,18,0)
    assert all(im['cam']['k1']==RADIUS for im in cameras.values())
    baseline={name:ba.load_obj_by_group(BASE/name) for name in (BODY,CTX)}
    old_v3=ba.load_obj_by_group(V3/BODY)
    columns={g:baseline[BODY][g] for g in cols}
    doc=read_json(DRAW/'cad_elevation_dougong_xyz.json')
    axes,pivot,origin=axis_transform(doc)
    if (scratch/'fit_front.json').exists():
        fits=read_json(scratch/'fit_front.json')
    else:
        correction,_=registration(doc,baseline[CTX],axes,pivot,origin)
        walls=calibrate(ba,data,baseline[CTX],doc,axes,pivot,origin,correction)
        fits={g:fit_opening(g,ops[g],baseline[CTX][g],columns,w)[1] for g,w in walls.items()}
    assert set(fits)==set(ops)
    trim,trim_report=trim_context(data,baseline[CTX])
    models,checks=export(data,baseline,fits,trim)
    final=models[BODY]
    for g,_,name,_ in split:
        if g in dgs:
            vec=cameras[name]['C']-final[g]['v'].mean(axis=0)
            assert vec[2]/np.linalg.norm(vec)<=np.sin(np.radians(-1.))+1e-6, (g,name)

    groups={'openings':sorted(ops),'dougong':sorted(dgs),
            'square':sorted(g for g,d in cols.items() if d['shape']=='square'),
            'round':sorted(g for g,d in cols.items() if d['shape']=='round')}
    assert list(map(len,groups.values()))==[18,63,23,27]
    (OUT/'cases').mkdir(exist_ok=True)
    both={**cols,**dgs,**ops}
    stations, views, thumbs = {},{}, {name:[] for name in GROUPS}
    progress=scratch/'audit_progress.jsonl'
    if progress.is_file():
        for line in progress.read_text().splitlines():
            try:
                g,v=json.loads(line)
            except ValueError:
                continue
            if (OUT/'cases'/f'{g}.png').is_file():
                views[g]=v
    for category,names in groups.items():
        for i,g in enumerate(names,1):
            if category=='openings':
                prior = baseline[BODY][g]
                f=fits[g]
                shift=[f['delta_depth_cm'],f['in_plane_tangent_cm'],f['delta_height_cm']]
                normal=f['normal']
                reference='validated east-lineart baseline'
            else:
                prior=old_v3[g]
                if category=='dougong':
                    normal=both[g]['out_n']
                else:
                    normal=axes[0] if ('west' in g or 'east' in g or 'baoxia_e' in g) else axes[1]
                    if 'south' in g or 'west' in g:
                        normal=-normal
                tangent=np.array([-normal[1],normal[0]])
                d=final[g]['v'].mean(0)-prior['v'].mean(0)
                d[2]=final[g]['v'][:,2].min()-prior['v'][:,2].min()
                shift=(100*np.r_[d[:2]@normal,d[:2]@tangent,d[2]]).tolist()
                reference='original V3'
            if g in views:
                thumb=saved_thumbs(g,views[g][0])
            else:
                views[g],thumb=render_case(g,category,both[g],prior,final[g],normal,shift,columns)
                with progress.open('a') as log:
                    log.write(json.dumps([g,views[g]],allow_nan=False)+'\n')
            stations[g]={'comparison_baseline':reference,'outward_tangent_z_cm':shift}
            thumbs[category].append((g,thumb))
            print(f'[{category} {i}/{len(names)}] {g}',flush=True)

    overview(thumbs['openings'],'18 件门窗、栏杆与披水','overview_openings_18.png')
    overview(thumbs['square']+thumbs['round'],'50 根立面柱','overview_columns_50.png')
    overview(thumbs['dougong'],'63 件斗栱 · 按类型排列','overview_dougong_63_types.png')
    hold = np.asarray([v for r in fits.values() for v in r['views']['holdout'].values()])
    med = np.median(hold,axis=0).tolist()
    trim_report['source_note']='Only contextual beam faces at shared midpoint and complementary corner planes; mapped overlapping stubs are trimmed to the full column top.'
    result={'baseline':str(BASE),'counts':{GROUPS[k]:len(v) for k,v in groups.items()},
            'camera':{'model':'SIMPLE_RADIAL','k1':RADIUS,'ffd':False,'roof_leaks':0,'view_split_sha256':sha},
            'read_back_obj':checks,'openings':fits,'context_trim':trim_report,
            'audit':{g:{**stations[g],'views':v} for g,v in views.items()},
            'opening_scores':{'labels':['before','calibrated_depth_only','final'],
                              'heldout_median_px_at_long_side_208':med,'heldout_view_count':len(hold),
                              'holdout_used_for_attenuation':True},
            'occluded_end_views':[g for g,v in views.items() if not v[0]['visible_photo']]}
    save_json(OUT/'facade_131_lineart_report.json',result)
    index(groups,views,[med[0],med[2]])
    validate_gallery(groups)
    print('Verified 131 individual PNGs, three overviews, links, and both 131-group OBJs.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cached_views',type=Path)
    p.add_argument('scratch',type=Path)
    a=p.parse_args()
    main(a.cached_views,a.scratch)
