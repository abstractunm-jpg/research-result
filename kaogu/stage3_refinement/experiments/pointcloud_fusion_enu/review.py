"""Render matched before/after seam views and raw-camera verification plates."""
from pathlib import Path
import pickle
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from colmap_fusion import OBJ, OUT, PHOTO, SOURCE, ba, cloud, images, id_index
from surface import building_axes, group_views, occluder_depth, project, raw_triangles, ray_scene, visible_from

FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-{}.ttc'
BG=(12,23,35)
TAG_RGB = np.array([[160,172,184],[65,236,224],[250,139,121],[255,206,97]],np.uint8)
SEAMS = [
    ('抱厦东 17／19 · 昂嘴与檐梁',('SJ-31_east_17','SJ-31_east_19'),'0171'),
    ('抱厦东南角 · 梁端与柱头',('SJ-32_east_26','col_baoxia_e12_01'),'0499'),
    ('前殿东北角 · 梁柱交接',('SJ-35_north_28','col_front_north_06'),'0309'),
    ('南披水 · 接墙与木撑',('SJ-39_south_03',),'0492'),
]


def font(px, bold=False):
    return ImageFont.truetype(FONT.format('Bold' if bold else 'Regular'),px)


def splat(uv,z,rgb,width,height,radii):
    """Z-test small point splats with a one-pixel antialiased edge."""
    safe=np.isfinite(uv).all(axis=1)&np.isfinite(z)&(z>.05)&(uv[:,0]>-4)&(uv[:,0]<width+4)&(uv[:,1]>-4)&(uv[:,1]<height+4)
    xy=uv[safe]; z=z[safe]; rgb=rgb[safe]; radii=np.asarray(radii)[safe]
    px=np.rint(xy).astype(np.int32)
    dst=np.empty((height*width,3),np.uint8); dst[:]=BG
    depth=np.full(height*width,np.inf,np.float32)
    # Draw color with the nearest sample at every covered pixel, including overlaps.
    all_id=[]; all_q=[]
    for dx,dy in [(0,0),(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1),(-2,0),(2,0),(0,-2),(0,2)]:
        x,y=(px+[dx,dy]).T
        valid=(x>=0)&(x<width)&(y>=0)&(y<height)&(radii>=np.hypot(dx,dy))
        coord=y[valid]*width+x[valid]
        q=np.flatnonzero(valid)
        np.minimum.at(depth,coord,z[q])
        all_id.append(coord); all_q.append(q)
    for coord,q in zip(all_id,all_q):
        nearest=(z[q]<=depth[coord].astype(float)+.00001)
        dst[coord[nearest]]=rgb[q[nearest]]
    return dst.reshape(height,width,3),np.isfinite(depth).reshape(height,width)


def card_grid(items, title, subtitle, width=730, height=399):
    sheet=Image.new('RGB',(width*2+38,height*2+100),'#e4edf5')
    draw=ImageDraw.Draw(sheet)
    draw.text((12,5),title,font=font(31,True),fill='#152d42')
    draw.text((13,47),subtitle,font=font(16),fill='#345c74')
    for i,(tag,tiles) in enumerate(items):
        x=12+(i%2)*(width+13); y=76+(i//2)*(height+12)
        draw.rectangle((x,y,x+width-1,y+height-1),fill=BG)
        draw.text((x+10,y+6),tag,font=font(19,True),fill='#eef6fb')
        count=len(tiles)
        for j,(label,tile) in enumerate(tiles):
            tile=Image.fromarray(tile)
            cell=(width-20)//count
            tile.thumbnail((cell-5,height-72),Image.Resampling.LANCZOS)
            sx=x+10+j*cell
            if label:
                draw.text((sx+3,y+33),label,font=font(14),fill='#aedadf')
            sheet.paste(tile,(sx+(cell-tile.width)//2,y+63+(height-72-tile.height)//2))
    return sheet


def overview(full_xyz, full_rgb, n_old, groups):
    axes=building_axes()
    vert=np.concatenate([m['v'] for m in groups.values()])
    low,high=vert.min(0),vert.max(0)
    center=.5*(low+high)
    center[2]+=3.5
    limits_lo=low-np.array([4.5,4.5,2.5]); limits_hi=high+np.array([4.5,4.5,11.])
    use=((full_xyz>=limits_lo)&(full_xyz<=limits_hi)).all(axis=1)
    axial=np.c_[(full_xyz[use]-center)[:,:2]@axes.T,full_xyz[use,2]-center[2]]
    rgb=full_rgb[use]
    radii=np.where(np.flatnonzero(use)<n_old,1.51,1.15)
    tiles=[]
    for label,bearing,alt in [('东侧 · 抱厦正面',4,17),('东南 · 抱厦与前殿',-39,23),
                              ('北侧 · 全长立面',80,18),('西南 · 屋面与外廊',-141,35)]:
        az,el=np.deg2rad([bearing,alt])
        f=np.array([np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)])
        right=np.array([-np.sin(az),np.cos(az),0.])
        up=np.cross(f,right)
        xy=np.c_[axial@right,-axial@up]
        span=np.ptp(np.quantile(xy,[0,.997],axis=0),axis=0)
        size=(708,329)
        s=min((size[0]-32)/span[0],(size[1]-15)/span[1])
        c=np.mean(np.quantile(xy,[.003,.997],axis=0),axis=0)
        uv=(xy-c)*s+np.array(size)*.5
        img,_=splat(uv,200-axial@f,rgb,*size,radii)
        tiles.append((label,[('',img)]))
    return card_grid(tiles,'济南清真南大寺 · 立面点云融合','四个 ENU 视角。原场景点与 CAD 表面均按真实 RGB 显示。')


def choose_camera(cameras, token, center):
    frames=[i for name,i in cameras.items() if name[-10:-6]==token]
    if not frames:
        raise ValueError(token)
    # Tokens can be repeated between DJI sorties. Prefer the closest valid looking view.
    good=[]
    for im in frames:
        u,z,r=project(center[None],im)
        u=u[0]; cam=im['cam']
        if z[0]>.5 and r[0]<1.4 and (u>0).all() and (u<[cam['w'],cam['h']]).all():
            good.append((np.linalg.norm(im['C']-center),im))
    return min(good,key=lambda p:p[0])[1]


def crop(im, vertices, target):
    uv,_,_=project(vertices,im)
    mn,mx=np.quantile(uv,[.025,.975],axis=0)
    c=(mn+mx)/2
    span=np.maximum(mx-mn,48)
    desired=np.array(target)/max(target)
    scale=max(span/desired)*1.28
    half=desired*scale*.5
    tl=np.maximum(np.floor(c-half),0).astype(int)
    br=np.minimum(np.ceil(c+half),[im['cam']['w'],im['cam']['h']]).astype(int)
    ro=br-tl
    wh=tuple(map(int,np.rint(ro*min(np.array(target)/ro))))
    return tl,br,wh,np.array(wh)/ro


def points_for_crop(xyz, im, tl,br,dims,scale):
    u,z,r=project(xyz,im)
    keep=(z>.1)&(r<1.45)&(u>=tl-2).all(1)&(u<=br+2).all(1)
    px=(u[keep]-tl)*scale-.5
    return keep,px,z[keep]


def plates(scratch):
    cad=np.load(scratch/'colored.npz')
    xyz,normals,rgb=cad['xyz'],cad['normals'],cad['rgb']
    sources,gix=cad['source'],cad['gix']
    models=ba.load_obj_by_group(OBJ)
    original=cloud(SOURCE/'points3D.bin')
    kept=cad['keep']
    existing=np.vstack([original['xyz'][kept],xyz]); rgb_all=np.vstack([original['rgb'][kept],rgb])
    overview(existing,rgb_all,int(kept.sum()),models).save(OUT/'fusion_overview_renders.png')
    cameras=ba.read_images_bin(SOURCE/'images.bin',ba.read_cameras_bin(SOURCE/'cameras.bin'))
    with (scratch/'geometry.pkl').open('rb') as f:
        groups=pickle.load(f)[0]
    observations={iid:obs for iid,_,_,obs in images(SOURCE/'images.bin')}
    lut=id_index(original['ids'])
    scene=ray_scene(raw_triangles(models))
    seam_cards=[]; reproj_cards=[]
    checks=[]
    for label,names,token in SEAMS:
        part=[]
        for name in names:
            p=models[name]['v']
            if name.startswith('col_'):
                p=p[p[:,2]>p[:,2].max()-.46]
            part.append(p)
        verts=np.vstack(part)
        center=np.median(verts,axis=0)
        im=choose_camera(cameras,token,center)
        raw=cv2.imread(str(PHOTO/im['name']),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        assert raw is not None
        tl,br,wh,scale=crop(im,verts,(350,310))
        added=[]
        for scene_xyz,scene_rgb in ((original['xyz'],original['rgb']),(existing,rgb_all)):
            sel,uv,z=points_for_crop(scene_xyz,im,tl,br,wh,scale)
            scene_r=np.full(len(uv),1.47)
            arr,_=splat(uv,z,scene_rgb[sel],*wh,scene_r)
            added.append(arr)
        seam_cards.append((f'{label} · {token}_V',[('原稀疏点云',added[0]),('融合后',added[1])]))

        tl,br,wh,scale=crop(im,verts,(231,298))
        photo=cv2.resize(raw[tl[1]:br[1],tl[0]:br[0],::-1],wh,interpolation=cv2.INTER_AREA)
        mask=group_views(im,groups)
        selected=np.flatnonzero(mask[gix])
        depth=occluder_depth(im,observations[im['id']],original,lut,kept)
        ix,points,_=visible_from(im,scene,xyz,normals,selected,depth)
        inside=((points>=tl)&(points<br)).all(1)
        n_visible=int(inside.sum())
        xy=(points[inside]-tl)*scale-.5
        ids=ix[inside]
        d=xyz[ids]@im['R'][2]+im['t'][2]
        old_visible,old_xy,old_z=points_for_crop(original['xyz'][kept],im,tl,br,wh,scale)
        all_xy=np.vstack([old_xy,xy]); all_depth=np.r_[old_z,d]
        all_rgb=np.vstack([original['rgb'][kept][old_visible],rgb[ids]])
        visual=[]
        for coord,q,colors,alpha in ((all_xy,all_depth,all_rgb,.74),(xy,d,TAG_RGB[sources[ids]],.67)):
            layer,covered=splat(coord,q,colors,*wh,np.ones(len(coord))*.95)
            overlay=photo.copy()
            overlay[covered]=np.rint((1-alpha)*photo[covered]+alpha*layer[covered]).astype(np.uint8)
            visual.append(overlay)
        reproj_cards.append((f'{label} · {token}_V',[('原片',photo),('融合点云 · 实色',visual[0]),('新增 CAD 点 · 来源色',visual[1])]))
        checks.append({'case':label,'image':im['name'],'cam_id':im['id'],'reprojected_visible_cad_points':n_visible})
    card_grid(seam_cards,'四处梁柱与接墙细部','相同原相机、裁框和点尺度。左为原稀疏点，右为融合点。').save(OUT/'fusion_closeup_seams.png')
    card_grid(reproj_cards,'原片反投影核验','固定径向相机。来源色为青色斗栱、橙色立柱、黄色门窗栏杆与披水。').save(OUT/'fusion_reproj_check.png')
    return checks


if __name__=='__main__':
    import json
    work=Path(sys.argv[1])
    (work/'visual_checks.json').write_text(json.dumps(plates(work),ensure_ascii=False,indent=2)+'\n')
