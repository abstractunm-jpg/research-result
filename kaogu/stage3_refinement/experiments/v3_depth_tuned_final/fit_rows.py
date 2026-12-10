"""Find a shared row height and per-bracket tangent from training Lineart."""
from collections import defaultdict
import math

import numpy as np

from tune_common import (ba, camera_crop, valid_samples, dt_samples, template_poses,
                          frame_token, VISUAL_HOLDOUT, NORTH, SOUTH)


def set_up_observations(g,d,item_pose,mesh,delta,row,heldout):
    start,tangents=template_poses(d,item_pose)
    start+=delta
    surface=mesh['v']+delta
    visible=[]
    for view in d['tr_pk']:
        name=view['im']['name']
        if frame_token(name) in VISUAL_HOLDOUT:
            continue
        assert (g,name) not in heldout
        u,v,z=camera_crop(start,view)
        v0=valid_samples(u,v,z,view)
        hlr=ba.compute_hlr_crease_visibility(surface,mesh['f'],start,view['im'],view['box'],tol_m=.08)
        keep=v0 & (hlr > .5)
        if np.count_nonzero(keep)<8:
            continue
        u1,v1,_=camera_crop(start+.045*tangents,view)
        bins=np.rint(np.arctan2(v1-v,u1-u)/(math.pi/4)).astype(int)%4
        body=d['c_weights'][keep]<=.90
        # Give the unique central bracket edges more weight than repeat-pattern
        # beam edges. Keep the latter as a height constraint for the wall rows.
        w=np.where(body,2.1,1.0)
        if row not in (NORTH,SOUTH):
            w=np.where(body,1.7,1.0)
        visible.append((view,start[keep],bins[keep],w))
    return visible


def observed_cost(candidates,views,sig):
    results=np.zeros(len(candidates))
    for view,points,bins,weights in views:
        n=len(points)
        wrld=(points[None,:,:]+candidates[:,None,:]).reshape(-1,3)
        u,v,z=camera_crop(wrld,view)
        grid=view['pyr'][sig] if sig else view['raw_dt']
        dist=dt_samples(grid,u,v,np.tile(bins,len(candidates)))
        # Smooth, bounded losses make isolated carved details and clutter less
        # influential. All hypotheses compare the same chosen CAD samples.
        margin=np.maximum.reduce([1.-u,u-190.,1.-v,v-190.,0.*u])
        vis=ba.bilinear_sample(view['vis'],u,v)
        loss=np.minimum(np.sqrt(1+(dist/(2.2+.16*sig))**2)-1,6.)
        loss+=(.45*(1.-vis)+.08*margin)
        results+=(loss.reshape(-1,n)@weights)/weights.sum()
    return results/max(1,len(views))


def fit_dimensions(rows,mesh,items,poses,translations,lines,val_pairs):
    output={}
    diagnostics={}
    for row,names in rows.items():
        n=lines[row]['normal']
        unit_t=np.array([n[1],-n[0]])
        if unit_t[0]<0:
            unit_t*=-1
        observations={g:set_up_observations(g,items[g],poses[g],mesh[g],translations[g],row,val_pairs)
                      for g in names}
        take={g:v for g,v in observations.items() if v}
        assert take,row
        # Global coarse search over the actual translation planes. It avoids
        # convergence at the seed when the inherited depth moves a wall row.
        t_bound=.28 if row in (SOUTH,NORTH) else .18
        z_bound=.20 if row in (SOUTH,NORTH) else .15
        z_axis=np.arange(-z_bound,z_bound+1e-8,.02)
        t_axis=np.arange(-t_bound,t_bound+1e-8,.02)
        zz,tt=np.meshgrid(z_axis,t_axis,indexing='ij')
        candidates=np.einsum('i,j->ij',tt.ravel(),np.r_[unit_t,0.])
        candidates[:,2]=zz.ravel()
        coarse={}
        for g,vs in take.items():
            d10=observed_cost(candidates,vs,10.)
            d5=observed_cost(candidates,vs,5.)
            d2=observed_cost(candidates,vs,2.)
            prior=.032*(tt.ravel()/.24)**2
            coarse[g]=(.23*d10+.30*d5+.47*d2+prior).reshape(zz.shape)
        scores=np.mean([table.min(1) for table in coarse.values()],axis=0)+.022*(z_axis/.16)**2
        z_index=int(np.argmin(scores))
        init={g:float(t_axis[np.argmin(tab[z_index])]) for g,tab in coarse.items()}
        height=float(z_axis[z_index])
        print(f"{row} coarse z {height*100:+.2f} cm | t {[round(init[g]*100,1) for g in take]}",flush=True)
        # Refine in a local 5 mm neighbourhood about the globally selected
        # consensus. Height still has just one degree of freedom for the row.
        fine_z=np.clip(height+np.arange(-.030,.0301,.005),-z_bound,z_bound)
        tables={}
        tangents={}
        for g,vs in take.items():
            fine_t=np.clip(init[g]+np.arange(-.045,.0451,.005),-t_bound,t_bound)
            zzz,ttt=np.meshgrid(fine_z,fine_t,indexing='ij')
            candidates=np.einsum('i,j->ij',ttt.ravel(),np.r_[unit_t,0.])
            candidates[:,2]=zzz.ravel()
            d5=observed_cost(candidates,vs,5.)
            d2=observed_cost(candidates,vs,2.)
            prior=.032*(ttt.ravel()/.24)**2
            tables[g]=(.30*d5+.70*d2+prior).reshape(zzz.shape)
            tangents[g]=fine_t
        opt=np.mean([tab.min(1) for tab in tables.values()],axis=0)+.022*(fine_z/.16)**2
        iz=int(np.argmin(opt))
        dz=float(fine_z[iz])
        changes={}
        train_score={}
        for g in names:
            if g in take:
                t=float(tangents[g][np.argmin(tables[g][iz])])
                c=np.r_[unit_t*t,dz]
                seed=observed_cost(np.stack([np.zeros(3),c]),take[g],2.)
                train_score[g]=[float(p) for p in seed]
            else:
                t=0.
                c=np.array([0.,0.,dz])
            changes[g]={'dt_m':t,'dz_m':dz,'enu_addition_m':c.tolist(),
                         'training_photo_names':[o[0]['im']['name'] for o in observations[g]]}
            output[g]=c
        diagnostics[row]={'z_m':dz,'tangent_unit_enu_xy':unit_t.tolist(),'changes':changes,
                          'training_robust_dt_cost_seed_fit':train_score,
                          'other_minima_z_cm':(z_axis[np.argsort(scores)[:4]]*100).round(1).tolist()}
        print(f"{row} fine z {dz*100:+.2f} cm | t {[round(changes[g]['dt_m']*100,1) for g in names]}",flush=True)
    return output,diagnostics
