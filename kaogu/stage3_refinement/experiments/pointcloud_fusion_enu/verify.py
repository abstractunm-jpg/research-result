"""Independently read exported models and check every observation in both directions."""
from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image
from plyfile import PlyData

from colmap_fusion import OUT, PT, RADIAL, SOURCE, TRAIN, ba, cloud, id_index, images


def validate_tracks(points, refs):
    raw, starts=points['raw'],points['starts']
    counts=(np.diff(starts)-PT.size)//8
    ends=np.cumsum(counts)
    total=int(ends[-1])
    ref_offsets=np.full(max(refs)+1,-1,np.int64)
    ref_sizes=np.zeros_like(ref_offsets)
    full=np.concatenate(list(refs.values()))
    k=0
    for cam,arr in refs.items():
        ref_offsets[cam],ref_sizes[cam]=k,len(arr)
        k+=len(arr)
    recorded=np.zeros(len(full),bool)
    data=np.frombuffer(raw,np.uint8)
    for batch in np.array_split(np.arange(len(counts)),45):
        lengths=counts[batch]
        if not lengths.sum():
            continue
        positions=np.repeat(starts[batch]+PT.size, lengths)
        positions+=8*(np.arange(len(positions))-np.repeat(np.cumsum(lengths)-lengths,lengths))
        pair=data[positions[:,None]+np.arange(8)].view('<i4').reshape(-1,2)
        cam,idx=pair.T
        assert ((cam>=0)&(cam<len(ref_sizes))).all()
        assert ((idx>=0)&(idx<ref_sizes[cam])).all()
        flat=ref_offsets[cam]+idx
        np.testing.assert_array_equal(full[flat],np.repeat(points['ids'][batch],lengths))
        recorded[flat]=True
    np.testing.assert_array_equal(recorded,full>=0)
    assert recorded.sum()==total
    return total


def validate_ply(path, xyz, rgb, n, source=None):
    doc=PlyData.read(path)
    assert not doc.text and doc.byte_order=='<' and len(doc['vertex'])==len(xyz)
    p=doc['vertex'].data
    for i,axis in enumerate('xyz'):
        np.testing.assert_array_equal(p[axis],xyz[:,i].astype(p[axis].dtype))
        np.testing.assert_array_equal(p['n'+axis],n[:,i].astype(np.float32))
    for i,color in enumerate(('red','green','blue')):
        np.testing.assert_array_equal(p[color],rgb[:,i])
    if source is not None:
        np.testing.assert_array_equal(p['source_id'],source)


def check(scratch):
    select=np.load(scratch/'colored.npz')
    keep=select['keep']
    old=cloud(SOURCE/'points3D.bin')
    n_keep=int(keep.sum())
    cad_id=np.arange(int(old['ids'].max())+1,int(old['ids'].max())+1+len(select['xyz']),dtype=np.int64)
    ids=np.r_[old['ids'][keep],cad_id]
    xyz=np.vstack([old['xyz'][keep],select['xyz']])
    rgb=np.vstack([old['rgb'][keep],select['rgb']])
    normal=np.vstack([np.zeros((n_keep,3)),select['normals']])
    source=np.r_[np.zeros(n_keep,np.uint8),select['source']]
    expected_keep=id_index(ids)
    assert (RADIAL/'sparse/0/cameras.bin').read_bytes()==(SOURCE/'cameras.bin').read_bytes()
    for prop in ('frames.bin','rigs.bin'):
        assert all((root/'sparse/0'/prop).read_bytes()==(SOURCE/prop).read_bytes() for root in (RADIAL,TRAIN))
    src_stream=SOURCE/'images.bin'
    radial=RADIAL/'sparse'/'0'; train=TRAIN/'sparse'/'0'
    left,right=cloud(radial/'points3D.bin'),cloud(train/'points3D.bin')
    for p in (left,right):
        np.testing.assert_array_equal(p['ids'],ids)
        np.testing.assert_array_equal(p['xyz'],xyz)
        np.testing.assert_array_equal(p['rgb'],rgb)
        assert np.all(np.diff(p['starts'][n_keep:])==PT.size)
    for j,i in enumerate(np.flatnonzero(keep)):
        a,b=left['starts'][j:j+2]
        x,y=old['starts'][i:i+2]
        assert left['raw'][a:b]==old['raw'][x:y],ids[j]
    print('radial retained point records byte-identical',n_keep,flush=True)
    rd,tr={},{}
    reset,crop=0,0
    for src,r,t in zip(images(src_stream),images(radial/'images.bin'),images(train/'images.bin'),strict=True):
        assert src[:3]==r[:3]==t[:3]
        key,name,_,oldobs=src
        a,b=r[3],t[3]
        assert len(oldobs)==len(a)==len(b)
        np.testing.assert_array_equal(a['xy'],oldobs['xy'])
        in_mask=oldobs['id']>=0
        expected=oldobs['id'].copy()
        clear=in_mask & (expected_keep[expected.clip(0)]<0)
        expected[clear]=-1
        np.testing.assert_array_equal(a['id'],expected)
        assert ((b['id']==-1)|(b['id']==a['id'])).all()
        assert np.isfinite(b['xy']).all()
        reset+=int(clear.sum()); crop+=int(((a['id']>=0)&(b['id']<0)).sum())
        with Image.open(TRAIN/'images'/name) as image:
            assert image.size==(2640,1978)
        rd[key],tr[key]=a['id'].copy(),b['id'].copy()
    assert len(rd)==len(tr)==1110
    print('1110 image records and observation indices verified',flush=True)
    tracked=validate_tracks(left,rd)
    training_tracked=validate_tracks(right,tr)
    print('track bijections',tracked,training_tracked,flush=True)
    outmask=np.load(OUT/'cad_point_mask.npy')
    np.testing.assert_array_equal(outmask,source>0)
    for root in (RADIAL,TRAIN):
        np.testing.assert_array_equal(np.load(root/'cad_point_mask.npy'),outmask)
        validate_ply(root/'sparse'/'0'/'points3D.ply',xyz,rgb,normal)
    validate_ply(RADIAL/'points3D.ply',xyz,rgb,normal)
    validate_ply(OUT/'facade_fused_colored.ply',xyz,rgb,normal,source)
    assert np.isfinite(normal).all() and np.isfinite(xyz).all()
    np.testing.assert_allclose(np.linalg.norm(normal[n_keep:],axis=1),1,atol=1e-10,rtol=0)
    for name in ('fusion_overview_renders.png','fusion_closeup_seams.png','fusion_reproj_check.png'):
        with Image.open(OUT/name) as image:
            image.verify()
    result=dict(images=1110,radial_tracked_observations=tracked,pinhole_tracked_observations=training_tracked,
                removed_observations_reset=reset,pinhole_outside_crop_reset=crop,dangling_references=0,
                tracks_round_trip=True,rigs_frames_preserved=True,nonfinite_values=0,
                retained_records_identical=n_keep,consecutive_cad_ids=[int(cad_id[0]),int(cad_id[-1])],
                display_ply_roundtrip=True,training_ply_roundtrip=True,diagnostic_pngs_verified=3)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result


if __name__=='__main__':
    result=check(Path(sys.argv[1]))
    (Path(sys.argv[1])/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
