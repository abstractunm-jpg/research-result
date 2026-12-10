"""Area-stratified surface samples and fixed-camera depth checks in ENU."""
from collections import defaultdict
import ctypes
import subprocess

import cv2
import numpy as np
import trimesh
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene

from colmap_fusion import OBJ, OUT, ba

TARGETS = {1:280_000,2:115_000,3:76_000}
POOLS = {1:690_000,2:270_000,3:350_000}
MISSING = 'SJ-32_east_21'


def building_axes():
    a = np.deg2rad(1.45)
    return np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])


def direction_set(g):
    axes = building_axes()
    direction = {'east':axes[0],'north':axes[1],'west':-axes[0],'south':-axes[1]}
    if g in ('SJ-32_east_21','SJ-32_east_26'):
        return np.array([direction['east'],direction['north' if g.endswith('21') else 'south']])
    if g.startswith('SJ-35_'):
        ends = {'north_27':'west','south_27':'west','north_28':'east','south_29':'east'}
        return np.array([direction[g.split('_')[1]],direction[ends[g[6:]]]])
    tokens = g.split('_')
    first = next((key for key in direction if key in tokens),'east')
    return np.array([direction[first]])


def raw_triangles(models):
    triangles = np.concatenate([m['v'][m['f']] for m in models.values()])
    cross = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    return triangles[np.linalg.norm(cross,axis=1)>1.e-12]


def oriented_groups():
    models = ba.load_obj_by_group(OBJ)
    assert len(models)==131
    result = []
    for g,m in sorted(models.items()):
        source = 2 if g.startswith('col_') else 1 if g[:5] in ba.DOUGONG_CIDS else 3
        tm = trimesh.Trimesh(m['v'],m['f'],process=True)
        tm.update_faces(tm.nondegenerate_faces())
        tm.update_faces(tm.unique_faces())
        trimesh.repair.fix_normals(tm,multibody=True)
        tri = np.asarray(tm.triangles)
        area = np.asarray(tm.area_faces)
        unit = np.asarray(tm.face_normals)
        assert np.isfinite(tri).all() and len(tri)
        low,high = tri.min((0,1)),tri.max((0,1))
        result.append(dict(name=g,source=source,tri=tri,unit=unit,area=area,axes=direction_set(g),
                           center=.5*(low+high),radius=.5*np.linalg.norm(high-low)))
    return models,result


def make_samples(groups):
    area = defaultdict(float)
    for g in groups:
        area[g['source']]+=float(g['area'].sum())
    rng=np.random.default_rng(381173)
    xyz,normal,group_index,face_index = [],[],[],[]
    for i,g in enumerate(groups):
        total=max(1200,round(POOLS[g['source']] * float(g['area'].sum())/area[g['source']]))
        bins=np.cumsum(g['area'])
        pick=np.searchsorted(bins,(np.arange(total)+rng.random(total))*(bins[-1]/total))
        u,v=rng.random((2,total))
        p,q=np.sqrt(u)*(1-v),np.sqrt(u)*v
        face=g['tri'][pick]
        points=face[:,0]+p[:,None]*(face[:,1]-face[:,0])+q[:,None]*(face[:,2]-face[:,0])
        g['start']=sum(map(len,xyz))
        g['stop']=g['start']+total
        xyz.append(points); normal.append(g['unit'][pick]); face_index.append(pick)
        group_index.append(np.full(total,i,np.int16))
    return np.vstack(xyz),np.vstack(normal),np.concatenate(group_index),np.concatenate(face_index)


def distances(scratch, triangles, points, band):
    binary = scratch/'mesh_distance.so'
    cpp = OUT/'mesh_distance.cpp'
    if not binary.exists() or binary.stat().st_mtime < cpp.stat().st_mtime:
        subprocess.run(['g++','-O3','-std=c++17','-fopenmp','-shared','-fPIC',str(cpp),'-o',str(binary)],check=True)
    dll = ctypes.CDLL(str(binary))
    double = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    fn = dll.nearest_band_sq
    fn.argtypes = [double,ctypes.c_int,double,ctypes.c_int,ctypes.c_double,double]
    fn.restype = None
    result=np.empty(len(points),np.float64)
    fn(np.ascontiguousarray(triangles,np.float64),len(triangles),np.ascontiguousarray(points,np.float64),len(points),band,result)
    return result


def ray_scene(triangles):
    scene=EmbreeScene()
    TriangleMesh(scene,np.ascontiguousarray(triangles,np.float32))
    return scene


def project(points, im):
    pc=points@im['R'].T+im['t']
    z=pc[:,2]
    q=pc[:,:2]/np.maximum(z[:,None],.05)
    r2=np.sum(q*q,axis=1)
    cam=im['cam']
    q *= (1.+cam['k1']*np.minimum(r2,2.5))[:,None]
    return q*[cam['fx'],cam['fy']]+[cam['cx'],cam['cy']],z,r2


def external_cameras(cameras, groups):
    axes=building_axes()
    centers=np.array([g['center'] for g in groups])
    xy=centers[:,:2]@axes.T
    lo=xy.min(0)+.62; hi=xy.max(0)-.62
    result=[]
    for im in cameras.values():
        x=im['C'][:2]@axes.T
        if (x>=lo).all() and (x<=hi).all() and im['C'][2]<9.8:
            continue
        result.append(im)
    return result


def occluder_depth(im, obs, old, lut, keep, scale=10):
    cam=im['cam']
    w,h=(cam['w']+scale-1)//scale,(cam['h']+scale-1)//scale
    depth=np.full((h,w),1.e6,np.float32)
    use=obs['id']>=0
    ix=lut[obs['id'][use]]
    valid=(ix>=0) & keep[ix]
    if valid.any():
        uv=np.floor(obs['xy'][use][valid]/scale).astype(int)
        ids=ix[valid]
        z=old['xyz'][ids]@im['R'][2]+im['t'][2]
        x,y=uv.T
        valid=(z>.2)&(x>=0)&(y>=0)&(x<w)&(y<h)
        np.minimum.at(depth,(y[valid],x[valid]),z[valid])
    return cv2.erode(depth,cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)))


def visible_from(im, scene, xyz, normals, index, foreground):
    """Exact mesh depth along each projected ray, then observed SfM foreground Z-buffer."""
    cam=im['cam']
    pts=xyz[index]
    v=im['C']-pts
    lengths=np.linalg.norm(v,axis=1)
    dot=np.einsum('ij,ij->i',v,normals[index])/lengths.clip(.05)
    u,z,r2=project(pts,im)
    use=(dot>.2)&(z>.35)&(r2<1.45)&(u[:,0]>2)&(u[:,1]>2)&(u[:,0]<cam['w']-3)&(u[:,1]<cam['h']-3)
    sx,sy=(u[use]//10).astype(int).T
    candidates=np.flatnonzero(use)
    geo=candidates[z[candidates] <= foreground[sy,sx]+.15]
    if not len(geo):
        return index[:0],u[:0],dot[:0]
    ray=np.ascontiguousarray(-v[geo],np.float32)
    far=scene.run(np.broadcast_to(im['C'],ray.shape).astype(np.float32),ray,query='DISTANCE')
    accepted=geo[(far<=1.+.025/lengths[geo])&(far>=1.-.007/lengths[geo])]
    quality=dot[accepted] / np.sqrt(z[accepted])
    return index[accepted],u[accepted],quality


def group_views(im, groups):
    center=np.array([g['center'] for g in groups])
    u,z,r2=project(center,im)
    cam=im['cam']
    margin=np.array([g['radius'] for g in groups])*cam['fx']/z.clip(.5)*1.75+80
    see=(z>-.5)&(r2<3.)&(u[:,0]>-margin)&(u[:,1]>-margin)&(u[:,0]<cam['w']+margin)&(u[:,1]<cam['h']+margin)
    outside=np.array([max(g['axes']@(im['C']-g['center'])[:2])>.40 for g in groups])
    return see & outside
