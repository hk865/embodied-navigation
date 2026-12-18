"""同一输入、同类核心的多因素消融、弱方向和处理时间统计。"""
import csv as _csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .metrics import align_umeyama_se3, poses
from .trajectory import csv, health


def timing(folder):
    """从一次 LIO 开始计到下次 LIO 之前，计入图像处理，不计发布时间间隔。"""
    data = csv(folder,"processing")
    i = np.flatnonzero(data["stage"]==2)
    ms = np.add.reduceat(data["cost_ms"], i)
    p = np.percentile(ms,[50,95,99])
    return dict(scans=len(ms), med_ms=p[0], p95_ms=p[1], p99_ms=p[2], over100=float((ms>100).mean()))


def contrasts():
    """以 00、10、01、11 顺序给出差分，W−G 按相同的额定比例。"""
    for strategy in "OGW":
        arms = [x+strategy for x in ("00","10","01","11")]
        for name, weights in (("S",(-.5,.5,-.5,.5)),("D",(-.5,-.5,.5,.5)),
                              ("SxD",(1.,-1.,-1.,1.))):
            yield strategy,name,dict(zip(arms,weights))
    for sd in ("00","10","01","11"):
        for other in "GO":
            yield sd,"W-"+other,{sd+"W":1.,sd+other:-1.}
    yield "main","11W-00O",{"11W":1.,"00O":-1.}


def effects(rows,source):
    """失败与对比值同时保留。失跟组的数值不参与收益排名。"""
    idx = {x["arm"]:x for x in rows}
    example = idx["00O"]
    pos = "livo_rmse_mm" if example.get("livo_rmse_mm") else "livo_end_position_mm"
    names = [pos, "livo_delta1s_mm", "patch_rows","laser_matched","laser_inserted",
             "patch_selected","med_ms","p95_ms"]
    for sensor in source:
        names.extend(sensor+"_"+x for x in ("native_median_mm","hit","coverage","joint_median_mm"))
    for fixed, factor, weights in contrasts():
        group = [idx[k] for k in weights]
        losses = [r["arm"] for r in group if r.get("lost_s") not in ("",None)]
        result = dict(sequence=example["sequence"],cpu=example["cpu"],fixed=fixed,
                      factor=factor,lost=",".join(losses),max_jump_m=max(float(r["jump_m"]) for r in group))
        for name in names:
            if all(r.get(name) not in ("",None) for r in group):
                result[name] = sum(w*float(idx[k][name]) for k,w in weights.items())
        yield result


def table_rows(path):
    with Path(path).open() as f:
        return list(_csv.DictReader(f))


def first_crossing(times, predicate):
    hits = np.flatnonzero(predicate)
    return float(times[hits[0]]-times[0]) if len(hits) else None


def divergence(first, second):
    """按同一输入的首发位姿时刻比较，不重新对齐消掉初期差异。"""
    a,b = (np.loadtxt(d/"post_vio_odometry.tum") for d in (first,second))
    t = a[:,0]
    if not np.array_equal(t,b[:,0]):
        raise ValueError("not the same timestamps")
    shift = np.linalg.norm(a[:,1:4]-b[:,1:4],axis=1)
    turn = np.degrees((Rotation.from_quat(a[:,4:]).inv()*Rotation.from_quat(b[:,4:])).magnitude())
    result = {}
    for key, data, thresholds in (("metres",shift,(1.e-8,.001,.1,.5,1,5)),("degrees",turn,(.1,1,2,5,20))):
        for threshold in thresholds:
            result[key+"_"+str(threshold)] = first_crossing(t,data>threshold)
    for section,fields in (("laser",("stable","foreground","matched","inserted")),
                           ("visual",("candidates","selected","updated"))):
        left,right = csv(first,section),csv(second,section)
        if not np.array_equal(left["time"],right["time"]):
            raise ValueError("different decision times")
        for k in fields:
            result[section+"_"+k] = first_crossing(left["time"],left[k]!=right[k])
    return result


def weak_masks(folder):
    """只按固定 00O 的可用量测划分；无点面约束、跳变之后另列。"""
    x = csv(folder,"laser")
    t = x["time"]
    tr = np.loadtxt(folder/"post_vio_odometry.tum")
    jump = health(tr)["first_jump_at_s"]
    valid = x["ev5"]>0
    if jump is not None:
        valid &= t < tr[0,0]+jump
    ratio = np.maximum(x["ev0"],0)/np.where(valid, x["ev5"], 1.)
    limit = np.percentile(ratio[valid],25)
    masks = dict(weak=valid & (ratio<=limit),rest=valid & (ratio>limit),unsupported=~valid)
    return t, masks, dict(ratio_q25=limit,ratio_med=np.median(ratio[valid]),
                          ratio_small=int((valid & (ratio<=.01)).sum()),valid=int(valid.sum()))


def local_errors(tr,gt):
    """同组只在整个有效支撑上对齐一次，分段统计不再拟合。"""
    valid,p = poses(tr,gt[:,0])
    t=gt[valid,0]
    p=p[valid]
    truth=gt[valid,1:4]
    r,b=align_umeyama_se3(p,truth)
    delta=p@r.T+b-truth
    i = np.arange(len(t))
    k = np.searchsorted(t,t+1.).clip(1,len(t)-1)
    k -= (abs(t[k-1]-t-1)<abs(t[k]-t-1)).astype(int)
    okay = abs(t[k]-t-1)<.05
    return t, np.linalg.norm(delta,axis=1)*1.e3, i[okay], np.linalg.norm(delta[k[okay]]-delta[okay],axis=1)*1.e3


def nearest(x,t):
    k=np.searchsorted(x,t).clip(1,len(x)-1)
    return k-(np.abs(x[k-1]-t)<np.abs(x[k]-t)).astype(int)


def stratified(folder,gt,reference):
    """用基线的同一组时间标签检查弱段。分别报告参考点、位移对及失跟。"""
    t,masks,meta=reference
    tr=np.loadtxt(folder/"post_vio_odometry.tum")
    x=csv(folder,"laser")
    if not np.array_equal(x["time"],t):
        raise ValueError("different lidar times")
    if gt is not None:
        clock,error,pairs,move=local_errors(tr,gt)
        match=nearest(t,clock)
    for region,group in masks.items():
        item=dict(region=region, scans=int(group.sum()), **meta)
        if group.any():
            item["matches_med"]=np.median(x["matched"][group])
            item["foreground_pct"]=100*x["foreground"][group].sum()/x["points"][group].sum()
        if gt is not None:
            selected=group[match] & (np.abs(clock-t[match])<.085)
            item["n"]=int(selected.sum())
            item["pairs"]=int(selected[pairs].sum())
            if item["n"]:
                item["position_mm"]=np.sqrt(np.mean(error[selected]**2))
            if item["pairs"]:
                item["delta1s_mm"]=np.sqrt(np.mean(move[selected[pairs]]**2))
        yield item


def directions(folder):
    """归一化弱特征向量平移分量与一秒估计位移夹角，只解释方向，不使用真值。"""
    x=csv(folder,"laser")
    trans=np.column_stack([x[k] for k in ("tx","ty","tz")])
    length=np.linalg.norm(trans,axis=1)
    t=x["time"]
    trace=np.loadtxt(folder/"aft_mapped_to_init.tum")
    valid,p=poses(trace,t)
    ok,next_point=poses(trace,t+1)
    disp=next_point-p
    speed=np.linalg.norm(disp,axis=1)
    use=valid & ok & (length>.1) & (speed>.1) & (x["ev5"]>0)
    jumped=health(trace)["first_jump_at_s"]
    if jumped is not None:
        use &= t+1<trace[0,0]+jumped
    low=x["ev0"]<=.01*x["ev5"]
    for name,selected in (("low",low),("other",~low)):
        k=selected & use
        result=dict(group=name,usable=int(k.sum()),n=int(selected.sum()))
        if k.any():
            cos=np.abs(np.sum(trans[k]*disp[k],axis=1)/length[k]/speed[k])
            result.update(med_cos=np.median(cos),med_trans=np.median(length[k]),
                          along=float((cos>np.sqrt(.5)).mean()))
        yield result
