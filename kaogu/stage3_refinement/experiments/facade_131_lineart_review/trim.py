"""Trim only the contextual parts of each bracket against its adjacent bays."""
from collections import defaultdict
from functools import lru_cache

import numpy as np

from common import CORNERS, ba, ct


@lru_cache(maxsize=6)
def parts(cid):
    faces, labels = [], []
    group = 'body'
    with (ct.MODELS / cid / f'{cid}.obj').open() as source:
        for line in source:
            if line.startswith('g '):
                group = line.split()[1]
            elif line.startswith('f '):
                v = [int(t.split('/')[0])-1 for t in line.split()[1:]]
                faces.extend((v[0], v[i], v[i+1]) for i in range(1,len(v)-1))
                labels.extend([group]*(len(v)-2))
    _, index = np.unique(faces, return_inverse=True)
    return index.reshape(-1,3), np.asarray(labels)


def actual_parts(g,mesh):
    faces,tag = parts(g[:5])
    if g=='SJ-35_north_28' and len(mesh['f'])!=len(faces):
        keep = tag!='ctx_column_stub'
        _, index = np.unique(faces[keep],return_inverse=True)
        faces,tag = index.reshape(-1,3),tag[keep]
    np.testing.assert_array_equal(faces,mesh['f'])
    return faces,tag


def clip(triangles, axis, limit):
    """Clip the triangle soup against dot(vertex, axis) <= limit."""
    signed = triangles @ axis - limit
    inside = signed <= 1e-10
    pieces = list(triangles[inside.all(axis=1)])
    for face, side, distance in zip(triangles[inside.any(axis=1) & ~inside.all(axis=1)],
                                    inside[inside.any(axis=1) & ~inside.all(axis=1)],
                                    signed[inside.any(axis=1) & ~inside.all(axis=1)]):
        ring = []
        for i in range(3):
            j = (i+1)%3
            if side[i]:
                ring.append(face[i])
            if side[i] != side[j]:
                ratio = distance[i]/(distance[i]-distance[j])
                ring.append(face[i]+ratio*(face[j]-face[i]))
        pieces.extend([ring[0],ring[i],ring[i+1]] for i in range(1,len(ring)-1))
    return np.asarray(pieces).reshape(-1,3,3)


def trim_context(data, context):
    inventory, base_report, lines = data[7],data[9],data[12]
    bearing = dict(base_report['cylinder_surface_fit']['bearing_columns'])
    bearing.update({'SJ-32_east_21':'col_baoxia_e12_06','SJ-32_east_26':'col_baoxia_e12_01'})
    column_envelopes = {g:(m['v'].min(0),m['v'].max(0)) for g,m in context.items() if g in data[0]}
    memberships = {g:CORNERS.get(g,(r['facade']+'/'+r['zone'],)) for g,r in inventory.items()}
    round_rows = defaultdict(list)
    for g, names in memberships.items():
        for name in names:
            round_rows[name].append(g)
    # Derive stations from the actual unchanged zuodou pivots, not the old V3 poses.
    seats = {}
    for g in inventory:
        f,tag = actual_parts(g,context[g])
        pts = context[g]['v'][np.unique(f[tag=='zuodou'])]
        z = pts[:,2].min()
        bottom = pts[pts[:,2]<=z+.00003]
        seats[g] = np.r_[.5*(bottom[:,:2].min(0)+bottom[:,:2].max(0)),z]
    axes, bounds, cuts = {}, defaultdict(dict), []
    for row, names in round_rows.items():
        n = lines[row]['normal']
        t = np.array([-n[1],n[0],0.])
        axes[row] = t
        ordered = sorted((float(seats[g] @ t),g) for g in names)
        for i, (position,g) in enumerate(ordered):
            start = (ordered[i-1][0]+position)/2 if i else -np.inf
            stop = (ordered[i+1][0]+position)/2 if i+1 < len(ordered) else np.inf
            bounds[g][row] = start,stop
            if np.isfinite(stop):
                cuts.append({'row':row,'left':g,'right':ordered[i+1][1],'station_m':stop})
    result, report, limits = {}, {}, {}
    for g, names in memberships.items():
        mesh = context[g]
        f, tag = actual_parts(g,mesh)
        # Keep the original vertex positions and exact body triangle coordinates.
        body_faces = np.array([not k.startswith('ctx_') for k in tag])
        unchanged = mesh['v'][f[body_faces]]
        pieces, changed = [unchanged], {}
        ctgroups = [k for k in dict.fromkeys(tag) if k.startswith('ctx_')]
        owners = {}
        for part in ctgroups:
            if part == 'ctx_column_stub' or part == 'ctx_corner_beam_45':
                continue
            pts = mesh['v'][np.unique(f[tag==part])]
            _, _, vect = np.linalg.svd(pts[:,:2]-pts[:,:2].mean(axis=0),full_matrices=False)
            owners[part] = max(names,key=lambda row:abs(axes[row][:2]@vect[0]))
        for part in ctgroups:
            original = mesh['v'][f[tag==part]]
            planes = []
            if part == 'ctx_column_stub':
                strip = original.reshape(-1,3)
                low, high = strip.min(0),strip.max(0)
                col = bearing.get(g)
                if col is None:
                    other = [(float(np.linalg.norm((a+b-low-high)[:2])),k) for k,(a,b) in column_envelopes.items()
                             if b[2]>low[2] and a[2]<high[2]
                             and np.all(np.minimum(b,high)[:2]-np.maximum(a,low)[:2]>.025)]
                    if other:
                        _,col = min(other)
                if col is not None:
                    top = float(column_envelopes[col][1][2])
                    planes = [(np.array([0,0,-1.]),-top)]
                    changed['column'] = {'name':col,'top_m':top,'original_stub_base_m':float(low[2])}
            elif part in owners or part == 'ctx_corner_beam_45':
                for row in ([owners[part]] if part in owners else names):
                    start,stop = bounds[g][row]
                    planes.extend([(axis,limit) for axis,limit in ((-axes[row],-start),(axes[row],stop)) if np.isfinite(limit)])
                if len(names)==2 and part in owners:
                    partner = part.removesuffix('_perp') if part.endswith('_perp') else part+'_perp'
                    if partner in owners:
                        other = owners[partner]
                        own = owners[part]
                        assert other != own, (g,part,own)
                        own_center = original.reshape(-1,3).mean(axis=0)
                        other_center = mesh['v'][f[tag==partner]].reshape(-1,3).mean(axis=0)
                        eq = np.array([lines[own]['normal'],lines[other]['normal']])
                        crossing = np.linalg.solve(eq, [eq[0]@own_center[:2],eq[1]@other_center[:2]])
                        # A single complementary partition for the two incoming beam runs.
                        inward = np.r_[lines[other]['normal']-lines[own]['normal'],0.]
                        inward /= np.linalg.norm(inward)
                        planes.append((inward,float(crossing@inward[:2])))
            trimmed = original
            for axis, limit in planes:
                trimmed = clip(trimmed, axis, limit)
                assert (trimmed @ axis <= limit+2e-9).all()
            if part in owners and len(trimmed):
                row = owners[part]
                v = trimmed @ axes[row]
                limits.setdefault((row,g),[]).append((float(v.min()),float(v.max())))
            if planes:
                changed[part] = {'triangles_before':len(original),'triangles_after':len(trimmed),
                                 'planes':[{'n':a.tolist(),'d':b} for a,b in planes]}
            pieces.append(trimmed)
        result[g] = np.concatenate(pieces)
        np.testing.assert_array_equal(result[g][:len(unchanged)],unchanged)
        report[g] = changed
    overlap = 0.
    for edge in cuts:
        left = limits.get((edge['row'],edge['left']),[])
        right = limits.get((edge['row'],edge['right']),[])
        if left and right:
            overlap = max(overlap,max(x[1] for x in left)-min(x[0] for x in right))
    assert overlap < 2e-9
    return result, {'midpoints':cuts,'max_axial_overlap_m':max(0.,overlap),'parts':report}
