"""Preserve COLMAP point identities, tracks and the binary image record layout."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import struct
import sys

import cv2
import numpy as np
from plyfile import PlyData, PlyElement

OUT = Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'facade_131_lineart_review'))
from common import ba

SOURCE = Path(ba.DEFAULT_SFM_DIR)
PHOTO = Path(ba.DEFAULT_IMG_DIR)
MASK = PHOTO.parent/'COLMAP掩码'
OBJ = OUT.parent/'facade_131_lineart_review'/'stage3_ba_facade_with_ctx.obj'
RADIAL = OUT/'colmap_fused_enu'
TRAIN = OUT/'mixgs_pinhole_enu'
PT = struct.Struct('<QdddBBBdQ')
U64 = struct.Struct('<Q')
OBS = np.dtype([('xy','<f8',(2,)),('id','<i8')])


def cloud(path):
    raw = path.read_bytes()
    count = U64.unpack_from(raw)[0]
    ids = np.empty(count,np.int64)
    xyz = np.empty((count,3),np.float64)
    rgb = np.empty((count,3),np.uint8)
    starts = np.empty(count+1,np.int64)
    p = 8
    for i in range(count):
        starts[i] = p
        id_, x,y,z,r,g,b,_,length = PT.unpack_from(raw,p)
        ids[i],xyz[i],rgb[i] = id_,(x,y,z),(r,g,b)
        p += PT.size+length*8
    starts[-1] = p
    assert p==len(raw) and len(np.unique(ids))==count and np.isfinite(xyz).all()
    return dict(raw=raw, starts=starts,ids=ids,xyz=xyz,rgb=rgb)


def id_index(ids):
    index = np.full(int(ids.max())+1,-1,np.int32)
    index[ids] = np.arange(len(ids),dtype=np.int32)
    return index


def images(path):
    with path.open('rb') as fh:
        count = U64.unpack(fh.read(8))[0]
        for _ in range(count):
            pose = fh.read(64)
            key = struct.unpack_from('<I',pose)[0]
            name = bytearray()
            while (c:=fh.read(1))!=b'\x00':
                if not c:
                    raise ValueError(f'truncated image name in {path}')
                name.extend(c)
            size = U64.unpack(fh.read(8))[0]
            data = fh.read(size*OBS.itemsize)
            assert len(data)==size*OBS.itemsize
            yield key,bytes(name).decode(),pose,np.frombuffer(data,dtype=OBS)
        assert not fh.read(1)


def atomic_write(path, action):
    temp = path.with_suffix(path.suffix+'.part')
    with temp.open('wb') as fh:
        action(fh)
    temp.replace(path)


def point_records(target, orig, keep, new_xyz, new_rgb, training_tracks=None):
    first_id = int(orig['ids'].max())+1
    raw, offsets = orig['raw'], orig['starts']
    selected = np.flatnonzero(keep)
    def write(f):
        f.write(U64.pack(len(selected)+len(new_xyz)))
        for j in selected:
            off,end = offsets[j:j+2]
            if training_tracks is None:
                f.write(raw[off:end])
                continue
            pairs = np.frombuffer(raw,dtype='<i4',count=(end-off-PT.size)//4,offset=off+PT.size).reshape(-1,2)
            valid = [training_tracks[i][k] for i,k in pairs]
            f.write(raw[off:off+PT.size-8])
            f.write(U64.pack(sum(valid)))
            f.write(pairs[valid].tobytes())
        fields = np.dtype([('id','<u8'),('xyz','<f8',(3,)),('rgb','u1',(3,)),('error','<f8'),('len','<u8')])
        packed = np.zeros(len(new_xyz),fields)
        assert fields.itemsize==PT.size
        packed['id'] = np.arange(first_id,first_id+len(new_xyz),dtype=np.uint64)
        packed['xyz'],packed['rgb'] = new_xyz,new_rgb
        f.write(packed.tobytes())
    atomic_write(target,write)


def pinhole_setup():
    camera = next(iter(ba.read_cameras_bin(SOURCE/'cameras.bin').values()))
    width,height = camera['w']//2,camera['h']//2
    k1 = camera['k1']
    f,cx,cy = camera['fx'],camera['cx'],camera['cy']
    native = np.array([[f,0,cx],[0,f,cy],[0,0,1.]])
    small = native.copy(); small[:2] *= .5
    # Reduced JPEG decoding locates the center of each input 2×2 pixel block.
    image_input = small.copy()
    image_input[:2,2] -= .5
    matrix,remap = cv2.initUndistortRectifyMap(image_input,np.array([k1,0.,0.,0.,0.]),None,image_input,
                                                (width,height),cv2.CV_16SC2)
    return camera,native,small,(width,height),(matrix,remap)


def photos_to_pinhole(refresh=False):
    _,_,_,size,maps = pinhole_setup()
    names = [r[1] for r in images(SOURCE/'images.bin')]
    target = TRAIN/'images'
    target.mkdir(parents=True,exist_ok=True)
    def process(name):
        dst = target/name
        if not refresh and dst.exists() and dst.stat().st_size>1000:
            return
        source = cv2.imread(str(PHOTO/name),cv2.IMREAD_REDUCED_COLOR_2 | cv2.IMREAD_IGNORE_ORIENTATION)
        assert source is not None and source.shape[1::-1]==size, name
        rgb = cv2.remap(source,*maps,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        ok,encoded = cv2.imencode('.jpg',rgb,[cv2.IMWRITE_JPEG_QUALITY,92])
        assert ok
        atomic_write(dst,lambda f:f.write(encoded.tobytes()))
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=8) as workers:
        for i,_ in enumerate(workers.map(process,names),1):
            if i%100==0 or i==len(names):
                print('undistorted photos',i,'/',len(names),flush=True)


def observation_records(orig, keep):
    radial, pinhole = RADIAL/'sparse'/'0', TRAIN/'sparse'/'0'
    for path in (radial,pinhole):
        path.mkdir(parents=True,exist_ok=True)
    if not (RADIAL/'images').exists():
        (RADIAL/'images').symlink_to(PHOTO,target_is_directory=True)
    for name in ('cameras.bin','rigs.bin','frames.bin'):
        shutil.copyfile(SOURCE/name,radial/name)
        if name!='cameras.bin':
            shutil.copyfile(SOURCE/name,pinhole/name)
    cam,native,small,(w,h),_ = pinhole_setup()
    (pinhole/'cameras.bin').write_bytes(struct.pack('<QiiQQddd',1,cam['id'],0,w,h,small[0,0],small[0,2],small[1,2]))
    lut = id_index(orig['ids'])
    kept_lut = np.zeros(len(lut),bool)
    kept_lut[orig['ids'][keep]] = True
    output = [path/'images.bin' for path in (radial,pinhole)]
    pipes = [p.with_suffix('.bin.part') for p in output]
    radial_reset, cropped, max_err = 0,0,0.
    training_tracks = {}
    with (SOURCE/'images.bin').open('rb') as original, pipes[0].open('wb') as a, pipes[1].open('wb') as b:
        header = original.read(8)
        a.write(header); b.write(header)
        for iid,name,pose,old in images(SOURCE/'images.bin'):
            data = old.copy()
            ids = data['id']
            seen = ids>=0
            assert np.all(lut[ids[seen]]>=0)
            clear = seen & ~kept_lut[ids.clip(0)]
            radial_reset += int(clear.sum())
            ids[clear] = -1
            prefix = pose+name.encode()+b'\0'+U64.pack(len(ids))
            a.write(prefix); a.write(data.tobytes())
            points = cv2.undistortPointsIter(data['xy'].reshape(-1,1,2),native,np.array([cam['k1'],0.,0.,0.,0.]),None,
                                             small,(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_COUNT,80,1e-11)).reshape(-1,2) if len(ids) else data['xy']
            norm = (points-small[:2,2])/small[0,0]
            check = norm*(1.+cam['k1']*(norm*norm).sum(axis=1,keepdims=True))*native[0,0]+native[:2,2]
            max_err = max(max_err,float(np.abs(check-data['xy']).max(initial=0.)))
            ok = (points>=0).all(axis=1) & (points<[w,h]).all(axis=1)
            cropped += int(((ids>=0) & ~ok).sum())
            training_tracks[iid] = ok
            ids[~ok] = -1
            data['xy'] = points
            b.write(prefix); b.write(data.tobytes())
    for temp,path in zip(pipes,output):
        temp.replace(path)
    assert max_err<.00001, max_err
    return training_tracks,dict(radial_removed_observations=radial_reset,training_cropped_observations=cropped,
                                pinhole_resolution_px=[w,h],pinhole_inverse_max_px=max_err)


def ply(path,xyz,rgb,normal,source=None):
    coord = '<f8' if source is not None else '<f4'
    fields = [(axis,coord) for axis in 'xyz']+[(f'n{axis}','<f4') for axis in 'xyz']
    fields += [(channel,'u1') for channel in ('red','green','blue')]
    if source is not None:
        fields += [('source_id','u1')]
    data = np.empty(len(xyz),np.dtype(fields))
    for i,axis in enumerate('xyz'):
        data[axis],data[f'n{axis}'] = xyz[:,i],normal[:,i]
    for i,channel in enumerate(('red','green','blue')):
        data[channel] = rgb[:,i]
    if source is not None:
        data['source_id'] = source
    atomic_write(path,lambda fh:PlyData([PlyElement.describe(data,'vertex')],text=False,byte_order='<').write(fh))


if __name__=='__main__':
    photos_to_pinhole('--refresh' in sys.argv)
