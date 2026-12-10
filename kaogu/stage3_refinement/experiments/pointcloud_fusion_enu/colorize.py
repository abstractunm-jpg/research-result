"""Find exterior photo support and transfer robust multi-view colors."""
from collections import Counter
from pathlib import Path
import warnings

import cv2
import numpy as np
from scipy.spatial import cKDTree

from colmap_fusion import MASK, PHOTO, id_index
from surface import MISSING, TARGETS, external_cameras, group_views, occluder_depth, visible_from


def schedule(cameras, groups):
    allowed = external_cameras(cameras,groups)
    center=np.asarray([g['center'] for g in groups])
    items=[]
    for im in allowed:
        mask=group_views(im,groups)
        if mask.any():
            dist=np.linalg.norm(center[mask]-im['C'],axis=1)
            rank=float(np.sum(1./np.clip(dist,2.,65.)))
            items.append((im,mask,rank))
    return sorted(items,key=lambda e:(-e[2],e[0]['id']))


def find_witness(scratch, cameras, groups, scene, xyz, normal, obs, old, keep):
    witness=np.lib.format.open_memmap(scratch/'witness.npy',mode='r+' if (scratch/'witness.npy').exists() else 'w+',
                                     dtype=np.int32,shape=(len(xyz),))
    progress=scratch/'visibility_step.txt'
    if not progress.exists():
        witness[:]=-1
        witness.flush()
    start=int(progress.read_text()) if progress.exists() else 0
    lut=id_index(old['ids'])
    for i,(im,mask,_) in enumerate(cameras[start:],start+1):
        selection=[]
        for k in np.flatnonzero(mask):
            a,b=groups[k]['start'],groups[k]['stop']
            still=np.flatnonzero(witness[a:b]<0)+a
            if len(still):
                selection.append(still)
        if selection:
            depth=occluder_depth(im,obs[im['id']],old,lut,keep)
            ii,_,_=visible_from(im,scene,xyz,normal,np.concatenate(selection),depth)
            witness[ii]=im['id']
        if i%20==0 or i==len(cameras):
            witness.flush()
            progress.write_text(str(i))
            print('visibility views',i,'/',len(cameras),'supported',int((witness>=0).sum()),'/',len(xyz),flush=True)
    return np.asarray(witness)


def choose(groups, normal, gix, face_idx, witness):
    rng=np.random.default_rng(3985203)
    categories=np.array([g['source'] for g in groups])[gix]
    supported=witness>=0
    forced=np.zeros(len(gix),bool)
    for i,g in enumerate(groups):
        if g['name']!=MISSING and supported[g['start']:g['stop']].any():
            continue
        sl=slice(g['start'],g['stop'])
        exterior=(normal[sl,:2]@g['axes'].T).max(axis=1)>.15
        ix=np.flatnonzero(exterior & ~supported[sl])+g['start']
        chosen=rng.choice(ix,size=min(1800,len(ix)),replace=False)
        forced[chosen]=True
    output=[]
    minimum=np.zeros(len(gix),bool)
    for g in groups:
        sl=slice(g['start'],g['stop'])
        avail=np.flatnonzero(supported[sl]) + g['start']
        if len(avail):
            minimum[rng.choice(avail,min(72,len(avail)),replace=False)]=True
    reserve=minimum|forced
    for cat,target in TARGETS.items():
        valid=supported & (categories==cat) & ~reserve
        quota=target-int((reserve & (categories==cat)).sum())
        ix=np.flatnonzero(valid)
        selected=rng.choice(ix,min(quota,len(ix)),replace=False)
        output.extend(selected.tolist())
    output=np.sort(np.r_[np.asarray(output,dtype=int),np.flatnonzero(reserve)])
    assert len(np.unique(gix[output]))==131 and 350_000<=len(output)<=500_000,len(output)
    counts={}
    for i,g in enumerate(groups):
        ix=output[gix[output]==i]
        seen=np.unique(face_idx[g['start']:g['stop']][supported[g['start']:g['stop']]])
        counts[g['name']]=dict(source=g['source'],samples=len(ix),geometric_first_hit=int(supported[ix].sum()),
                               preserved_outward_no_confirmed_view=int(forced[ix].sum()),
                               total_mesh_area_m2=float(g['area'].sum()),view_supported_face_area_m2=float(g['area'][seen].sum()))
    return output,categories[output],counts


def valid_photo_colors(image, name, uv):
    # COLMAP uses half-pixel image coordinates; OpenCV addresses pixel centers by integer index.
    cell=(uv-.5).astype(np.float32)
    # OpenCV remap uses signed-short dimensions even for a 1-D point list.
    values=[]
    for points in np.array_split(cell,max(1,(len(cell)+15999)//16000)):
        coords=points.reshape(-1,1,2)
        values.append(cv2.remap(image,coords,None,cv2.INTER_LINEAR).reshape(-1,3)[:,::-1])
    rgb=np.concatenate(values)
    hue=rgb.astype(np.int16)
    r,g,b=hue.T
    leaves=(g>68)&(g-r>22)&(g-b>28)&(g>1.25*r)&(g>1.25*b)
    shine=(hue.min(axis=1)>245)&(hue.max(axis=1)>251)
    blocked=np.zeros(len(rgb),bool)
    mask=MASK/(name+'.png')
    if mask.exists():
        matte=cv2.imread(str(mask),cv2.IMREAD_GRAYSCALE)
        assert matte is not None
        x,y=np.floor(uv*[matte.shape[1]/image.shape[1],matte.shape[0]/image.shape[0]]).astype(int).T
        blocked=matte[y,x]<128
    return rgb,~(leaves|shine|blocked),[int(leaves.sum()),int(shine.sum()),int(blocked.sum())]


def transfer(scratch, schedule, groups, scene, xyz, normals, gix, witness, obs, old, keep, audit_photos):
    size=len(xyz)
    k=5
    quality=np.lib.format.open_memmap(scratch/'photo_quality.npy',mode='r+' if (scratch/'photo_quality.npy').exists() else 'w+',
                                     dtype=np.float32,shape=(size,k))
    colors=np.lib.format.open_memmap(scratch/'photo_colors.npy',mode='r+' if (scratch/'photo_colors.npy').exists() else 'w+',
                                    dtype=np.uint8,shape=(size,k,3))
    order=scratch/'color_step.txt'
    names=scratch/'color_photos.txt'
    if not order.exists():
        quality[:]=0; colors[:]=0
        names.write_text('')
    count_witness=Counter(witness[witness>=0])
    schedule=sorted(schedule,key=lambda row:(row[0]['name'] not in audit_photos,-count_witness[row[0]['id']],-row[2],row[0]['id']))
    lut=id_index(old['ids'])
    step=int(order.read_text()) if order.exists() else 0
    tally=np.zeros(3,dtype=int)
    for i,(im,mask,_) in enumerate(schedule[step:],step+1):
        routed=mask[gix] & (witness>=0)
        if i>360:
            # Once main coverage is complete, browse later photos only for weak points.
            routed &= (quality>0).sum(axis=1)<2
        ii=np.flatnonzero(routed)
        if len(ii):
            depth=occluder_depth(im,obs[im['id']],old,lut,keep)
            ix,uv,q=visible_from(im,scene,xyz,normals,ii,depth)
            worst=quality[ix].argmin(axis=1)
            eligible=q>quality[ix,worst]
            ix,uv,q,worst=ix[eligible],uv[eligible],q[eligible],worst[eligible]
            if len(ix):
                filename=im['name']
                photo=cv2.imread(str(PHOTO/filename),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                if photo is None:
                    raise OSError(filename)
                rgb,valid,rejected=valid_photo_colors(photo,filename,uv)
                tally+=rejected
                idx,slot = ix[valid],worst[valid]
                quality[idx,slot],colors[idx,slot]=q[valid],rgb[valid]
                with names.open('a') as note:
                    note.write(f'{filename}\n')
        if i%10==0 or i==len(schedule):
            quality.flush(); colors.flush()
            order.write_text(str(i))
        if i%35==0 or i==len(schedule):
            print('color views',i,'/',len(schedule),'direct',int((quality>0).any(1).sum()),'/',len(xyz),flush=True)
        if i>=360 and (quality>0).any(axis=1)[witness>=0].mean()>.997 and (quality>0).sum(axis=1)[witness>=0].mean()>4.:
            order.write_text(str(len(schedule)))
            break
    valid=quality>0
    direct=valid.any(axis=1)
    result=np.zeros((size,3),np.uint8)
    # Compute the median on the candidate views, remove discordant colors, and take the final median.
    for sl in np.array_split(np.flatnonzero(direct),24):
        pix=np.where(valid[sl,:,None],colors[sl],np.nan)
        mid=np.nanmedian(pix,axis=1)
        spread=np.linalg.norm(pix-mid[:,None,:],axis=2)
        plausible=spread<=np.maximum(30.,2.5*np.nanmedian(spread,axis=1))[:,None]
        clean=np.where(plausible[:,:,None],pix,np.nan)
        result[sl]=np.rint(np.nanmedian(clean,axis=1)).clip(0,255).astype(np.uint8)
    fallback={}
    for i,g in enumerate(groups):
        missed=np.flatnonzero((gix==i)&~direct)
        if not len(missed):
            continue
        base=np.flatnonzero((gix==i)&direct)
        substituted=False
        if not len(base):
            # Completely hidden templates still get measured colors from homologous parts.
            related=[j for j,a in enumerate(groups) if a['name'][:5]==g['name'][:5] and (direct&(gix==j)).any()]
            if not related:
                related=[j for j,a in enumerate(groups) if a['source']==g['source'] and (direct&(gix==j)).any()]
            donor=min(related,key=lambda j:np.linalg.norm(groups[j]['center']-g['center']))
            base=np.flatnonzero((gix==donor)&direct)
            origin_offset=g['center']-groups[donor]['center']
            substituted=True
        else:
            donor=i; origin_offset=np.zeros(3)
        _,nearest=cKDTree(xyz[base]+origin_offset).query(xyz[missed],workers=2)
        result[missed]=result[base[nearest]]
        fallback[g['name']]={'count':len(missed),'donor_group':groups[donor]['name'],'homologous_donor':substituted}
    return result,direct,valid.sum(axis=1),fallback,sorted(set(names.read_text().splitlines()))
