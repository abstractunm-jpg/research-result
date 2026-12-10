"""Independently check meshes, column contacts, locked planes, crop records and image links."""
from collections import defaultdict
import hashlib
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import pickle
import sys

import numpy as np
from PIL import Image

from fuse import ba, HERE, REPORT, CONTEXT, BODY, V3, DRAWING, REVIEW, OBSCURED


class ReviewLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        rec = dict(attrs)
        if tag == 'img':
            self.images.append(rec['src'])
        elif tag == 'a':
            self.links.append(rec['href'])


def seat_mask(cid,suffix):
    names,corner_order = [],[]
    for line in (Path(ba.DEFAULT_MODELS_DIR)/cid/f'{cid}{suffix}.obj').read_text().splitlines():
        if line.startswith('g '):
            group = line.split()[1]
        elif line.startswith('f '):
            vi = [int(q.split('/')[0])-1 for q in line.split()[1:]]
            corner_order.extend((vi[0],vi[i],vi[i+1]) for i in range(1,len(vi)-1))
            names.extend([group]*(len(vi)-2))
    _,idx = np.unique(corner_order,return_inverse=True)
    faces = idx.reshape(-1,3)
    return faces,np.unique(faces[np.asarray(names)=='zuodou'])


def center_xy(points):
    return .5*(points[:,:2].max(0)+points[:,:2].min(0))


def meters_in_drawing(p,coords):
    a = math.radians(coords['yaw_deg'])
    grid = np.array([[math.cos(a),math.sin(a)],[-math.sin(a),math.cos(a)]])
    w = np.asarray(p)-coords['translation']
    w[:2] = w[:2]@grid.T + coords['pivot']
    return w


def check_model(name,suffix,doc,rep):
    mesh = ba.load_obj_by_group(HERE/name)
    old = ba.load_obj_by_group(V3/name)
    assert set(mesh)==set(old)==set(rep['instances'])
    assert len(mesh)==131
    templates = {cid:seat_mask(cid,suffix) for cid in ba.DOUGONG_CIDS}
    positions = {}
    copied = 0
    max_seat = 0.
    for g, part in mesh.items():
        assert np.isfinite(part['v']).all()
        rec = rep['instances'][g]
        if rec['kind']=='dg':
            faces, seat_indices = templates[rec['type']]
            np.testing.assert_array_equal(faces, part['f'])
            seat = part['v'][seat_indices]
            z = seat[:,2].min()
            p = np.r_[center_xy(seat[seat[:,2]<z+.00005]),z]
            positions[g] = p
            max_seat = max(max_seat,np.max(np.abs(p-rec['fusion_enu_m'])))
        elif 'bearing' not in rec:
            np.testing.assert_array_equal(part['f'],old[g]['f'])
            np.testing.assert_array_equal(part['v'],old[g]['v'])
            copied += 1
    assert max_seat < 1.1e-5 and copied==50

    max_head = 0.
    max_center = 0.
    max_z = 0.
    max_shaft = 0.
    for g, r in rep['instances'].items():
        if 'bearing' not in r:
            continue
        v = mesh[g]['v']
        hi,lo = v[:,2].max(),v[:,2].min()
        top = v[v[:,2]>=hi-.00002]
        xy = center_xy(top)
        head_r = np.linalg.norm(top[:,:2]-xy,axis=1).max()
        max_head = max(max_head,abs(2*head_r - r['head_diameter_mm']/1000))
        p = positions[r['bearing']]
        max_center = max(max_center,np.linalg.norm(xy-p[:2]))
        max_z = max(max_z,abs(p[2]-.090-hi))
        max_shaft = max(max_shaft,np.linalg.norm(xy-center_xy(v[v[:,2]<=lo+.00002])))
    assert max(max_head,max_center,max_z,max_shaft)<.00005, (max_head,max_center,max_z,max_shaft)
    xyz = {g:meters_in_drawing(p,doc['cad_to_enu']) for g,p in positions.items()}
    seeds = {r['instance']:r for r in doc['instances']}
    rows = defaultdict(list)
    for g,p in xyz.items():
        r = seeds[g]
        nidx = 0 if r['facade']=='east' else 1
        rows['/'.join((r['facade'],r['zone']))].append(float((p[nidx]-r['cad_xyz_m'][nidx])*1000))
    max_depth = max(abs(d) for row in rows.values() for d in row)
    assert max_depth < .02

    expected = {
        'SJ-32_east_26':(doc['axis_x_m']['12'],doc['axis_y_m']['A']),
        'SJ-32_east_21':(doc['axis_x_m']['12'],doc['axis_y_m']['H']),
        'SJ-35_north_28':(doc['axis_x_m']['9'],doc['front_corridor_y_m']['north']),
        'SJ-35_north_27':(doc['axis_x_m']['5'],doc['front_corridor_y_m']['north']),
        'SJ-35_south_29':(doc['axis_x_m']['9'],doc['front_corridor_y_m']['south']),
        'SJ-35_south_27':(doc['axis_x_m']['5'],doc['front_corridor_y_m']['south']),
    }
    gap = {g:round(float(np.linalg.norm(xyz[g][:2]-p)*1000),5) for g,p in expected.items()}
    assert max(gap.values()) < .02
    return {'groups':len(mesh),'same_as_v3_groups':copied,'repositioned_dougong':len(positions),
            'max_seat_readback_mm':round(1000*max_seat,5),'max_row_normal_from_CAD_mm':round(max_depth,5),
            'max_column_head_diameter_error_mm':round(1000*max_head,5),
            'max_column_foot_head_center_difference_mm':round(1000*max_shaft,5),
            'column_contact_center_max_mm':round(1000*max_center,5),
            'column_contact_vertical_max_mm':round(1000*max_z,5),'corner_intersection_mm':gap}


def photo_measurement(dgs, templates, report, drawing):
    """Compare pure and fused poses on the same held-out visible samples."""
    records = {}
    for g,r in drawing.items():
        score = []
        template = templates[r['type']]
        d = report['instances'][g]
        p0,p1 = np.array(d['cad_seed_enu_m']),np.array(d['fusion_enu_m'])
        edges = ba.apply_dg_rot_xy(template['c_pts'],r['orientation_outward_in_enu'],
                                  r['type'] in ba.CORNER_CIDS)[0]
        for vp in dgs[g]['val_pk']:
            from fuse import camera_crop, valid_samples, dt_samples
            a,b,az = camera_crop(edges+p0,vp)
            c,e,cz = camera_crop(edges+p1,vp)
            keep = valid_samples(a,b,az,vp)&valid_samples(c,e,cz,vp)&(vp['hlr_vis']>.5)
            if np.count_nonzero(keep) < 6:
                continue
            bins = vp['ori_bins'][keep]
            score.append([np.median(dt_samples(vp['raw_dt'],x[keep],y[keep],bins))
                          for x,y in ((a,b),(c,e))])
        if score:
            records[g]=np.median(score,axis=0).round(3).tolist()
    return {'n':len(records),'drawing_fusion_dt_px':np.median(list(records.values()),axis=0).round(3).tolist(),
            'instances':records}


def main(cache, manifests):
    p = HERE/REPORT
    report = json.loads(p.read_text())
    doc = json.loads((DRAWING/'cad_elevation_dougong_xyz.json').read_text())
    models = {n:check_model(n,s,doc,report) for n,s in ((CONTEXT,''),(BODY,'_body'))}
    links = ReviewLinks()
    links.feed((HERE/'index.html').read_text())
    assert len(links.images)==len(set(links.images))==63 and all((HERE/k).is_file() for k in links.links)
    pngs = list(HERE.glob('*.png'))+list((HERE/'cases').glob('*.png'))
    assert len(pngs)==73 and len(report['photo_review']['dualviews'])==12
    for im in pngs:
        with Image.open(im) as a:
            a.verify()

    with Path(cache).open('rb') as stream:
        _,dgs,_,_,split,digest,roof,cameras = pickle.load(stream)
    actual = hashlib.sha256(json.dumps(split,separators=(',',':')).encode()).hexdigest()
    assert actual==digest==report['split']['reference_sha256'] and roof==0
    assert abs(report['camera_k1']+.11473846087797092)<1e-12
    trains = {(g,n) for g,k,n,_ in split if k=='tr_pk'}
    vals = {(g,n) for g,k,n,_ in split if k=='val_pk'}
    used = {tuple(q) for q in report['split']['used_dougong_training_records']}
    assert len(trains)==1023 and len(vals)==416 and used<=trains and not used&vals
    assert not any(n[-10:] in REVIEW or g in OBSCURED for g,n in used)
    drawing = {r['instance']:r for r in doc['instances']}
    compare_rows = defaultdict(list)
    for g,r in drawing.items():
        curr = meters_in_drawing(report['instances'][g]['fusion_enu_m'],doc['cad_to_enu'])
        prev = meters_in_drawing(r['previous_enu_xyz_m'],doc['cad_to_enu'])
        normal = 0 if r['facade']=='east' else 1
        direction = -1 if r['facade']=='south' else 1
        compare_rows['/'.join((r['facade'],r['zone']))].append(direction*(curr[normal]-prev[normal])*1000)
    for key,values in compare_rows.items():
        report['rows'][key]['fusion_minus_previous_outward_mm_min_median_max'] = [
            round(float(s),2) for s in (min(values),np.median(values),max(values))]
    templates = {c:ba.load_grouped_dougong_template(ba.DEFAULT_MODELS_DIR,c) for c in ba.DOUGONG_CIDS}
    report['paired_support_holdout_dougong'] = photo_measurement(dgs,templates,report,drawing)
    path_count = 0
    for f in manifests:
        for line in Path(f).read_text().splitlines():
            expected,name = line.split(maxsplit=1)
            digest = hashlib.file_digest(open(name,'rb'),'sha256').hexdigest() if hasattr(hashlib,'file_digest') else None
            if digest is None:
                h = hashlib.sha256()
                with open(name,'rb') as stream:
                    for chunk in iter(lambda: stream.read(1048576),b''):
                        h.update(chunk)
                digest = h.hexdigest()
            assert digest == expected, name
            path_count += 1
    report['verification'] = {'OBJ':models,'PNG_files':len(pngs),'case_links':len(links.images),
                              'protected_manifest_entries':path_count}
    p.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report['verification'],indent=2),flush=True)


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:])
