"""Fuse the approved facade in ENU without changing source files or poses."""
import argparse
from collections import Counter
import json
from pathlib import Path
import pickle
import shutil

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from colmap_fusion import (OUT, SOURCE, RADIAL, TRAIN, ba, cloud, images, observation_records, point_records, ply)
from colorize import choose, find_witness, schedule, transfer
from surface import distances, make_samples, oriented_groups, raw_triangles, ray_scene


def checks_distance(scratch):
    rng=np.random.default_rng(1017)
    tri=rng.normal(size=(180,3,3))
    query=rng.normal(size=(300,3))
    mesh=trimesh.Trimesh(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3),process=False)
    _,expected,_=trimesh.proximity.closest_point_naive(mesh,query)
    actual=distances(scratch,tri,query,.07)
    np.testing.assert_allclose(np.sqrt(actual),np.minimum(expected,.07),rtol=1e-9,atol=2.e-12)
    test=np.array([[[0,0,0],[1,0,0],[0,1,0]]],dtype=float)
    measured=distances(scratch,test,np.array([[.25,.25,.069999],[.25,.25,.07],[.25,.25,.070001]]),.07)
    np.testing.assert_array_equal(measured<.07**2,[True,False,False])


def preflight(scratch):
    old=cloud(SOURCE/'points3D.bin')
    cache=scratch/'geometry.pkl'
    if cache.exists():
        with cache.open('rb') as f:
            geometry=pickle.load(f)
    else:
        checks_distance(scratch)
        models,groups=oriented_groups()
        raw=raw_triangles(models)
        replacement=distances(scratch,raw,old['xyz'],.07)
        keep=replacement>=.07**2
        xyz,normal,gix,face=make_samples(groups)
        assert np.isfinite(xyz).all() and np.max(abs(np.linalg.norm(normal,axis=1)-1.))<1e-9
        geometry=(groups,raw,keep,replacement,xyz,normal,gix,face)
        temp=cache.with_suffix('.part')
        with temp.open('wb') as f:
            pickle.dump(geometry,f,protocol=5)
        temp.replace(cache)
        print('source cloud',len(keep),'removed',int((~keep).sum()),'candidate CAD',len(xyz),flush=True)
    return old,geometry


def compute(scratch, stop):
    cv2.setNumThreads(2)
    old, (groups,tri,keep,replacement,xyz,normal,gix,face)=preflight(scratch)
    if stop=='prepare':
        return
    cameras=ba.read_images_bin(SOURCE/'images.bin',ba.read_cameras_bin(SOURCE/'cameras.bin'))
    assert len(cameras)==1110 and all(abs(im['cam']['k1']+.11473846087797092)<1e-15 for im in cameras.values())
    order=schedule(cameras,groups)
    observed={iid:values for iid,_,_,values in images(SOURCE/'images.bin')}
    model=ray_scene(tri)
    witness=find_witness(scratch,order,groups,model,xyz,normal,observed,old,keep)
    ix,sources,group_report=choose(groups,normal,gix,face,witness)
    print('CAD selection',Counter(sources.tolist()),'groups',len(group_report),flush=True)
    if stop=='visibility':
        return
    cut=OUT.parent/'facade_131_lineart_review'/'facade_131_lineart_report.json'
    gallery=json.loads(cut.read_text())['audit']
    named={v['photo'] for entry in gallery.values() for v in entry['views'] if 'photo' in v}
    rgb,direct,views,fallback,photos=transfer(scratch,order,groups,model,xyz[ix],normal[ix],gix[ix],witness[ix],observed,old,keep,named)
    work=scratch/'colored.npz.part'
    with work.open('wb') as f:
        np.savez(f,xyz=xyz[ix],normals=normal[ix],rgb=rgb,source=sources,gix=gix[ix],direct=direct,views=views,
                 witness=witness[ix],keep=keep,replacement=replacement)
    work.replace(scratch/'colored.npz')
    report={'group_sampling':group_report,'photo_count':len(photos),'color_photos':photos,
            'fallback_color':fallback,'exterior_candidate_views':len(order),
            'sampling_gap_note':'Median nearest-neighbor spacing is measured after exterior visibility filtering. The total point budget governs sampling density.'}
    (scratch/'color_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))


def export(scratch):
    cad=np.load(scratch/'colored.npz')
    old=cloud(SOURCE/'points3D.bin')
    keep=cad['keep']
    rgb=cad['rgb']
    cad_xyz=cad['xyz']
    training_tracks,trans=observation_records(old,keep)
    for root, tracks in ((RADIAL,None),(TRAIN,training_tracks)):
        point_records(root/'sparse'/'0'/'points3D.bin',old,keep,cad_xyz,rgb,tracks)
    scene_xyz=np.vstack([old['xyz'][keep],cad_xyz])
    scene_rgb=np.vstack([old['rgb'][keep],rgb])
    scene_normals=np.vstack([np.zeros((int(keep.sum()),3)),cad['normals']])
    source=np.r_[np.zeros(int(keep.sum()),np.uint8),cad['source'].astype(np.uint8)]
    ply(OUT/'facade_fused_colored.ply',scene_xyz,scene_rgb,scene_normals,source)
    ply(RADIAL/'points3D.ply',scene_xyz,scene_rgb,scene_normals)
    for root in (RADIAL,TRAIN):
        ply_file=root/'sparse'/'0'/'points3D.ply'
        shutil.copyfile(RADIAL/'points3D.ply',ply_file)
        np.save(root/'cad_point_mask.npy',source>0)
    np.save(OUT/'cad_point_mask.npy',source>0)
    report=json.loads((scratch/'color_report.json').read_text())
    report.update(dict(input_points=len(keep),removed_points=int((~keep).sum()),retained_source_points=int(keep.sum()),
                       cad_points=len(cad_xyz),fused_points=len(scene_xyz),distance_band_m=.07,
                       removed_distance_quantiles_m=np.quantile(np.sqrt(cad['replacement'][~keep]),[0,.25,.5,.75,1]).tolist(),
                       directly_colored_points=int(cad['direct'].sum()),observation_counts=trans,
                       distinct_rgb_views_histogram=dict(Counter(str(n) for n in cad['views'])),
                       original_cameras_preserved=True,cadastral_transform='identity',source_normals='unavailable, recorded as (0,0,0)'))
    source_names={1:'dougong',2:'columns',3:'openings'}
    summary={}
    for i,name in source_names.items():
        mask=cad['source']==i
        pts=cad_xyz[mask]
        ds=cKDTree(pts).query(pts,k=2,workers=4)[0][:,1]
        area=sum(r['view_supported_face_area_m2'] for r in report['group_sampling'].values() if r['source']==i)
        summary[name]=dict(count=len(pts),median_nearest_neighbor_mm=float(np.median(ds)*1000),
                           visible_mesh_face_area_m2=area,equivalent_area_spacing_mm=float(np.sqrt(area/len(pts))*1000),
                           photo_color_rate=float(cad['direct'][mask].mean()))
    report['sources']=summary
    report['raw_photo_color_rate']=float(cad['direct'].mean())
    (OUT/'pointcloud_fusion_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print('exported',report['fused_points'],'points direct RGB',report['raw_photo_color_rate'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','visibility','color','export'])
    parser.add_argument('scratch',type=Path)
    args=parser.parse_args()
    if args.stage=='export':
        export(args.scratch)
    else:
        compute(args.scratch,args.stage)
