"""把既有行人掩码和独立深度重投到后续视角，只在评分时使用。"""
import numpy as np

from .metrics import camera_poses


def old_surface(folder, frame_data, camera_time, depth, inside, window):
    """历史人区深度缓冲，目标像素沿用预登记的每八像素一个样本。"""
    trace=np.loadtxt(folder/"post_vio_odometry.tum")
    f,c,cameras=camera_poses(folder,{0:trace},camera_time)
    ok,p,r=cameras[0]
    idx,off,frames=(frame_data[k] for k in ("ids","offsets","frames"))
    old=np.full(len(idx),np.inf)
    for b,(stamp,k,lag) in enumerate(frames):
        k=int(k)
        if abs(camera_time[k]-stamp-lag)>.001:
            raise ValueError("different frame timeline")
        if not ok[k]:
            continue
        nearest=np.full(4800,np.inf)
        for j in np.flatnonzero((camera_time<=stamp)&(camera_time>=stamp-window)&ok):
            row,col=np.nonzero(inside[j]&(depth[j]>=400)&(depth[j]<=6000))
            if not len(row):
                continue
            z=depth[j,row,col]*.001
            xyz=np.column_stack((((np.column_stack((col,row))-c)/f)*z[:,None],z))
            new=(xyz@r[j].T+p[j]-p[k])@np.linalg.inv(r[k]).T
            new=new[(new[:,2]>=.4)&(new[:,2]<=6)]
            uv=(new[:,:2]/new[:,2:])*f+c
            x,y=np.floor(uv/8).astype(int).T
            valid=(x>=0)&(x<80)&(y>=0)&(y<60)
            np.minimum.at(nearest,y[valid]*80+x[valid],new[valid,2])
        loc=slice(off[b],off[b+1])
        old[loc]=nearest[idx[loc]]
    return old


def transitions(before,after,truth,use):
    """列出错误遮挡转正、消失以及已有正确预测退化的真实分母。"""
    e=after[use]-truth[use]
    ref=before[use]-truth[use]
    near=ref<=-.30
    good=np.abs(ref)<=.10
    hit=np.abs(e)<=.10
    missing=~np.isfinite(e)
    matched=~missing & np.isfinite(ref)
    def count(g):
        return int(np.count_nonzero(g))
    return dict(n=len(e),absent=count(missing),hit=count(hit),near=count(e<=-.30),
                pair=count(matched),pair_median_mm=1000*np.median(np.abs(e[matched])) if matched.any() else None,
                base_near=count(near),fixed=count(hit & near),uncovered=count(missing & near),
                still_near=count(near & (e<=-.30)),base_good=count(good),
                retained=count(good & hit),lost_good=count(good & missing))


def compare(paths, masks, baseline, regions, window=1.5):
    with np.load(masks) as f:
        t,depth,mask=(f[k] for k in ("t","depth","mask"))
    pred={}
    data=None
    for arm,path in paths.items():
        with np.load(path) as a:
            d=dict(ids=a["ids"],offsets=a["offsets"],truth=a["truth"],frames=a["frames"][:,:3])
            if data is None:
                data=d
            if not all(np.array_equal(v,data[k]) for k,v in d.items()):
                raise ValueError("inconsistent population")
            pred[arm]=a["pred"]
    idx,offsets,y,frames=(data[k] for k in ("ids","offsets","truth","frames"))
    target=np.repeat(frames[:,1].astype(int),np.diff(offsets))
    v,u=idx//80*8+4,idx%80*8+4
    if not np.allclose(y,depth[target,v,u]*.001,rtol=0,atol=1.e-6):
        raise ValueError("different depth")
    inside,outside=np.empty_like(mask,dtype=bool),np.empty_like(mask,dtype=bool)
    for i in range(len(mask)):
        inside[i],outside[i]=regions(mask[i],slice(None),slice(None))
    old=old_surface(baseline,data,t,depth,inside,window)
    clear=outside[target,v,u] & (old<=y-.30)
    for label,use in (("cleared",clear),("current",inside[target,v,u]),
                      ("external",outside[target,v,u]&~clear),("all",np.ones_like(clear))):
        for name,values in pred.items():
            yield dict(region=label,arm=name,views=len(np.unique(target[use])),
                       **transitions(pred["00O"],values,y,use))
