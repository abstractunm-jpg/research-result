"""Source paths, radial cameras, and visible-line rendering for the facade audit."""
from functools import lru_cache
import json
from pathlib import Path
import sys

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / 'v3_depth_tuned_east_17_19_lineart'
sys.path.insert(0, str(BASE))
from check_lineart import BODY, CTX, ba, ct, font, load_baseline, project, z_buffer
from tune_common import DRAW, V3, axis_transform, read_json
from adjust_depth import CORNERS, registration

PHOTO_DIR = Path(ba.DEFAULT_IMG_DIR)
RADIUS = -.11473846087797092


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


@lru_cache(maxsize=4)
def original(name):
    photo = cv2.imread(str(PHOTO_DIR / name))
    if photo is None:
        raise FileNotFoundError(PHOTO_DIR / name)
    return cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)


def view(image, box, long_side, rays=True):
    box = np.asarray(box)
    span = box[2:] - box[:2]
    assert np.all(span > 5) and image['cam']['k1'] == RADIUS
    size = tuple(map(int, np.maximum(1, np.rint(long_side * span / max(span)))))
    result = dict(image=image, box=box, scale=np.array(size) / span, size=size)
    if rays:
        result['rays'] = ct.view_samples(image['cam'], box, size, 2)
    return result


def chip(source, record):
    x0, y0, x1, y1 = record['box']
    return cv2.resize(source[y0:y1, x0:x1], record['size'], interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=1)
def detector():
    import torch
    torch.set_num_threads(6)
    return ba.LineartBatchRunner(str(OUT.parent/'lineart_weights'),512,512,batch_sz=1)


@lru_cache(maxsize=1)
def image_cache_dirs():
    fusion = Path('/tmp/nandasi-fusion-active-path')
    base = [OUT.parent/'lineart_cache_512']
    return [Path(fusion.read_text().strip())/'lineart',*base] if fusion.exists() else base


def photo_lineart(g, record, packet):
    name = record['image']['name']
    stem = Path(name).stem[-10:]
    box = record['box']
    key = f'{g}_{stem}_' + '_'.join(map(str,box))
    for directory in image_cache_dirs():
        p = directory/(key+'_f.png')
        if p.is_file():
            fine = cv2.imread(str(p),cv2.IMREAD_GRAYSCALE).astype(np.float32)/255
            return cv2.resize(fine,record['size'],interpolation=cv2.INTER_AREA), 'ControlNet 512 cached'
    if packet is not None and packet['line_fine'] is not None:
        fine = cv2.resize(packet['line_fine'],record['size'],interpolation=cv2.INTER_LINEAR)
        return fine,'ControlNet 192 cached'
    x0,y0,x1,y1 = box
    raw = original(name)[y0:y1,x0:x1]
    square = cv2.resize(raw,(512,512),interpolation=cv2.INTER_AREA)
    fine,_ = detector().run_batch([key],[square],[False])[0]
    return cv2.resize(fine,record['size'],interpolation=cv2.INTER_AREA), 'ControlNet 512 inferred'


def geometry_lines(mesh, span_limit=.045):
    """Weld duplicated OBJ vertices, then discard coplanar triangle diagonals."""
    xyz, first, index = np.unique(np.round(mesh['v']*2000).astype(np.int64), axis=0,
                                  return_index=True, return_inverse=True)
    v = mesh['v'][first]
    f = index[mesh['f']]
    normals = np.cross(v[f[:,1]]-v[f[:,0]], v[f[:,2]]-v[f[:,0]])
    length = np.linalg.norm(normals, axis=1)
    valid = length > 1e-10
    f, normals = f[valid], normals[valid]/length[valid,None]
    edges = np.sort(f[:,[0,1,1,2,2,0]].reshape(-1,2), axis=1)
    unique, ii, reindex, count = np.unique(edges, axis=0, return_index=True, return_inverse=True, return_counts=True)
    ni = np.repeat(np.arange(len(f)),3)
    cos = (normals[ni] * normals[ni[ii[reindex]]]).sum(axis=1)
    scores = np.full(len(unique), 1.)
    np.minimum.at(scores, reindex, abs(cos))
    lines = v[unique]
    use = ((count == 1) | (scores < .81)) & (np.linalg.norm(lines[:,0]-lines[:,1],axis=1) >= span_limit)
    return lines[use]


def silhouette(zbuf, size):
    w, h = size
    occupancy = (zbuf.reshape(h, 2, w, 2).max(axis=(1,3)) > 0).astype(np.uint8)
    output = np.zeros_like(occupancy)
    contours, _ = cv2.findContours(occupancy, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) > 12:
            points = cv2.approxPolyDP(contour, .65, True)
            cv2.polylines(output, [points], True, 1, 1, cv2.LINE_8)
    return output.astype(bool)
