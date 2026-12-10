"""Shared loaders and V3 row transforms for this independent refinement."""
import math
from pathlib import Path
import pickle
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v3_cad_depth_adjusted'))
from adjust_depth import (ba, ct, read_json, V3, DRAW, BODY, CTX,
    EAST, SOUTH, NORTH, FRONT_S, FRONT_N, ROW_NAMES, CORNERS, COL_ZONES,
    axis_transform, seat_centers, fit_eave_lines, assign, center_xy)
from render_review import card, page, font, photo_crop
from fuse import camera_crop, valid_samples, dt_samples

PREVIOUS=HERE.parent/'v3_cad_depth_adjusted'
PREV_REPORT=PREVIOUS/'cad_depth_adjustment_report.json'
SOUTH_PHOTOS={'SJ-35_south_27':('0467',),'SJ-35_south_29':('0505',),
              'SJ-33_south_12':('0473','0481')}
MANUAL_IMAGES=set(sum(SOUTH_PHOTOS.values(),()))
VISUAL_HOLDOUT={'0309','0688','0499','0461','0476','0487'}|MANUAL_IMAGES


def frame_token(name):
    return name[-10:-6]


def load_baseline(cache):
    with Path(cache).open('rb') as f:
        cols,dgs,ops,_,split,sha,roof,cams=pickle.load(f)
    doc=read_json(DRAW/'cad_elevation_dougong_xyz.json')
    inv={r['instance']:r for r in doc['instances']}
    old=ba.load_obj_by_group(V3/CTX)
    ref=read_json(V3/'stage3_ba_facade_report.json')
    prev=read_json(PREV_REPORT)
    centers=seat_centers(old,inv)
    lines,groups=fit_eave_lines(centers,inv,axis_transform(doc)[0])
    return cols,dgs,ops,split,sha,roof,cams,inv,old,ref,prev,centers,lines,groups


def locked_shifts(prev,south):
    assert -.100001<=south<=0.
    rows=prev['rows']
    return {EAST:0.,SOUTH:rows[SOUTH]['outward_delta_cm']/100.,
            NORTH:rows[NORTH]['outward_delta_cm']/100.,FRONT_N:rows[FRONT_N]['outward_delta_cm']/100.,
            FRONT_S:south,'west/gable':0.,'east/gable':0.}


def image_uv(pts,im,box,size):
    u,v,z=ba.project_pts_pinhole(pts,im)
    return np.c_[(u-box[0])*size[0]/(box[2]-box[0]),(v-box[1])*size[1]/(box[3]-box[1])]


def source_poses(mesh, items):
    result={}
    for g,d in items.items():
        p,scale,rot=ba.read_context_pose(d,mesh[g])
        result[g]=(p,scale,rot)
    return result


def template_poses(item, pose):
    p,scale,rot=pose
    points=item['c_pts'].copy()
    tangents=item['c_tang'].copy()
    points[:,:2]=points[:,:2]@rot
    tangents[:,:2]=tangents[:,:2]@rot
    return points*scale+p,tangents
