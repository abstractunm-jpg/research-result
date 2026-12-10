"""Measure opening perimeter alignment and fit only the two wall-plane axes."""
import math

import cv2
import numpy as np
from scipy.optimize import minimize

from common import ba, chip, original, photo_lineart, project, silhouette, view, z_buffer

WALL_APERTURES = {'SJ-23','SJ-24','SJ-25','SJ-26','SJ-27','SJ-28'}


def exterior_face(mesh,normal):
    """Use the face at the outer masonry skin; the wall hides the back of the opening."""
    dn = mesh['v'][:,:2]@normal
    chosen = mesh['f'][dn[mesh['f']].min(axis=1)>=dn.max()-.055]
    assert len(chosen)>5
    used, index = np.unique(chosen,return_inverse=True)
    return {'v':mesh['v'][used],'f':index.reshape(-1,3)}


def packets(d):
    return d['tr_pk'] + d['val_pk']


def occlusion(record, target, columns, packet):
    w,h = record['size']
    visible = np.ones((h,w),bool) if packet['vis'] is None else cv2.resize(packet['vis'], (w,h), interpolation=cv2.INTER_NEAREST) > .5
    mask = np.zeros((h,w),np.uint8)
    uv0, depth0 = project(target['v'],record)
    ext_lo, ext_hi = uv0.min(axis=0), uv0.max(axis=0)
    for mesh in columns.values():
        v = mesh['v']
        box = np.array([v.min(axis=0),v.max(axis=0)])
        if np.linalg.norm(box.mean(axis=0)[:2]-target['v'].mean(axis=0)[:2]) > 6:
            continue
        uv, dep = project(v,record)
        if dep.min() <= .5 or np.median(dep) >= np.median(depth0)-.24:
            continue
        if np.any(uv.min(axis=0)>ext_hi+5) or np.any(uv.max(axis=0)<ext_lo-5):
            continue
        hull = cv2.convexHull(np.rint(uv).astype(np.int32))
        cv2.fillConvexPoly(mask,hull,1)
    return visible & (mask==0)


def perimeter_points(mesh, record, allowed, depth=None):
    """Back-project only exterior outline samples through the Z-buffer."""
    if depth is None:
        depth = z_buffer(mesh,record)
    sk = silhouette(depth,record['size']).astype(np.uint8)
    contours,_ = cv2.findContours(sk,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    height,width = sk.shape
    if not contours:
        return np.zeros((0,3)),np.zeros(0,int),sk
    boundary = max(contours,key=len)[:,0,:]
    front = depth.reshape(height,2,width,2).transpose(0,2,1,3).reshape(height,width,4)
    direction = np.roll(boundary,-3,axis=0)-np.roll(boundary,3,axis=0)
    selected = np.arange(len(boundary))[::max(1,len(boundary)//180)]
    x,y = boundary[selected].T
    best = front[y,x].argmax(axis=1)
    sx, sy = 2*x+best%2, 2*y+best//2
    ray_x, ray_y,_ = record['rays']
    keep = (depth[sy,sx]>0) & allowed[y,x] & (x>3) & (x<width-4) & (y>3) & (y<height-4)
    sx,sy = sx[keep],sy[keep]
    z = 1/depth[sy,sx]
    pc = np.c_[ray_x[sy,sx]*z,ray_y[sy,sx]*z,z]
    world = pc @ record['image']['R'] + record['image']['C']
    angle = np.arctan2(*direction[selected][keep][:,::-1].T)
    return world,np.rint(angle/(math.pi/4)).astype(int)%4,sk


def pose_packet(g, packet, mesh, columns):
    record = view(packet['im'],packet['box'],208)
    mask = occlusion(record,mesh,columns,packet)
    world,bins,sk = perimeter_points(mesh,record,mask)
    if len(world)<18:
        return None
    fine, _ = photo_lineart(g,record,packet)
    guide = cv2.dilate(sk,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,31)))>0
    rgb = chip(original(record['image']['name']),record)
    hsv = cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    # Exclude saturated lantern faces and vegetation. Limit the detector to
    # the local aperture perimeter so the rest of the brick/lattice cannot vote.
    lantern = ((hsv[:,:,0]<10) | (hsv[:,:,0]>171)) & (hsv[:,:,1]>180) & (hsv[:,:,2]>180)
    eligible = guide & mask & ~lantern
    lab = cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype(np.float32)
    gradient = np.linalg.norm(cv2.Sobel(lab,cv2.CV_32F,1,0)+.01,axis=2)
    gradient += np.linalg.norm(cv2.Sobel(lab,cv2.CV_32F,0,1),axis=2)
    edge_power = np.clip((gradient-16)/64,0,1)
    fine = fine * (.45+.55*edge_power)
    fields = ba._lineart_to_4ori_raw_dt(fine,eligible,dt_cap=16.)
    return record,world,bins,fields,mask


def line_distance(case, displacement):
    rec, points, bins, dt, mask = case
    xy, _ = project(points+displacement,rec)
    x,y = xy.T
    measured = np.zeros(len(points))
    for i in np.unique(bins):
        keep = bins==i
        measured[keep] = ba.bilinear_sample(dt[i],x[keep],y[keep])
    inside = ba.bilinear_sample(mask.astype(np.float32),x,y)
    escape = np.maximum.reduce([0*x,1-x,1-y,x-(rec['size'][0]-2),y-(rec['size'][1]-2)])
    return float(np.mean(measured+2*(1-inside)+escape))


def choose_packets(candidates, n):
    picks = []
    ordered = sorted(candidates,key=lambda p:p['sc'],reverse=True)
    for pkt in ordered:
        if all(abs((pkt['az']-prev['az']+180)%360-180)>10 for prev in picks):
            picks.append(pkt)
        if len(picks)==n:
            return picks
    selected = {p['im']['name'] for p in picks}
    return (picks+[p for p in ordered if p['im']['name'] not in selected])[:n]


def fit_opening(g, item, prior, columns, wall):
    n,t = np.asarray(wall['normal']),np.asarray(wall['tangent'])
    depth = wall['delta_depth_cm']/100*np.r_[n,0.]
    basis = np.array([np.r_[t,0.],[0.,0.,1.]])
    anchored = {'v':prior['v']+depth,'f':prior['f']}
    if item['cid'] in WALL_APERTURES:
        anchored = exterior_face(anchored,n)
    train_pk = choose_packets(item['tr_pk'],4)
    held_pk = choose_packets(item['val_pk'],2)
    train = [c for p in train_pk if (c:=pose_packet(g,p,anchored,columns)) is not None]
    held = [c for p in held_pk if (c:=pose_packet(g,p,anchored,columns)) is not None]
    if len(train)<2:
        train = [c for p in item['tr_pk'] if (c:=pose_packet(g,p,anchored,columns)) is not None]
    if len(train)<2:
        raise ValueError(f'{g}: fewer than two eligible Lineart training views')

    def cost(x):
        return np.mean([line_distance(case,x@basis) for case in train])+2.5*np.linalg.norm(x)

    extent = .22 if item['cid'] in ('SJ-21','SJ-39') else .18
    coarse = np.linspace(-extent,extent,9)
    seeds = sorted((cost((x,z)),(x,z)) for x in coarse for z in coarse)[:3]
    candidates = [(cost(np.zeros(2)),np.zeros(2))]
    for loss, seed in seeds:
        opt = minimize(cost,seed,method='Powell',bounds=[(-extent,extent)]*2,
                       options={'xtol':.001,'ftol':.0001})
        candidates.extend([(loss,np.array(seed)),(opt.fun,opt.x)])
    _, move = min(candidates,key=lambda v:v[0])
    if held:
        # Validate direction on unused photos. Attenuate if the locked-plane
        # pose has equal or better support than a full move on both holdouts.
        hold_losses = [(np.mean([line_distance(case,r*move@basis) for case in held]),r) for r in (1.,.75,.5,.25,0.)]
        hold_loss, hold_scale = min(hold_losses)
        if hold_losses[0][0] > hold_loss+.10 and hold_losses[-1][0] < hold_losses[0][0]:
            move *= hold_scale
    planar = move@basis
    assert abs(planar[:2]@n)<1e-10
    shifts = depth+planar
    tables = {}
    for label,cases in [('fit',train),('holdout',held)]:
        tables[label] = {c[0]['image']['name']:[round(line_distance(c,x),4) for x in (-depth,np.zeros(3),planar)] for c in cases}
    report = {**wall, 'in_plane_tangent_cm':float(move[0]*100),'delta_height_cm':float(move[1]*100),
              'delta_enu_m':shifts.tolist(), 'score_long_side_px':208, 'views':tables,
              'sample_method':'Fixed Z-buffer exterior perimeter near the material boundary, four-direction Lineart distance; through-wall rear faces and foreground occluders omitted.'}
    print(g, 'in-wall cm', (move*100).round(2).tolist(), 'views', len(train),len(held), flush=True)
    return shifts,report
