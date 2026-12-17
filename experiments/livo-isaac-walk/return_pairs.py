"""按原生通道和束内纳秒偏移匹配扫描，未回波槽始终保留空值。"""
import json
from pathlib import Path

import numpy as np


def collect(shots, origin, output, zone):
    if len(shots)%2:
        raise ValueError("需要等长的静态和动态片段")
    t = np.array([s["stamp"] for s in shots])
    if np.any(np.diff(t)!=100_000_000):
        raise ValueError(f"雷达时间不连续 {np.unique(np.diff(t),return_counts=True)}")
    keys = []
    for s in shots:
        if s["sensor"] != "SENSOR" or np.linalg.norm(s["origin"]-origin) > .0001:
            raise ValueError("光心与预设姿态不一致")
        k = 32*s["offset"].astype("i8")+s["channel"].astype("i8")
        if len(k) != len(np.unique(k)) or s["channel"].max()>=32:
            raise ValueError("发射槽位重复")
        keys.append(k)
    domain = np.unique(np.concatenate(keys))
    ranges = np.full((len(shots),len(domain)),np.nan,dtype="f4")
    rays = np.full((*ranges.shape,3),np.nan,dtype="f4")
    marks = np.full(ranges.shape,-1,dtype="i1")
    for i,(s,key) in enumerate(zip(shots,keys)):
        distances = np.linalg.norm(s["xyz"],axis=1)
        ok = ((s["flags"] & 64)!=0) & np.isfinite(distances) & (distances>.3)
        col = np.searchsorted(domain,key[ok])
        ranges[i,col] = distances[ok]
        rays[i,col] = s["xyz"][ok]/distances[ok,None]
        marks[i,col] = s["label"][ok]
    half = len(shots)//2
    pure, test = slice(None,half),slice(half,None)
    good = np.isfinite(ranges).any(axis=0)
    ranges,rays,marks,domain = ranges[:,good],rays[:,good],marks[:,good],domain[good]
    fixed = np.nanmean(rays,axis=0)
    fixed /= np.linalg.norm(fixed,axis=1,keepdims=True)
    static = np.full(len(domain),np.nan,dtype="f4")
    measured = np.isfinite(ranges[pure]).any(axis=0)
    static[measured] = np.nanmedian(ranges[pure][:,measured],axis=0)
    scatter = np.linalg.norm(rays[pure]-rays[test],axis=2)*1000
    hits = (marks==1).sum(axis=1)
    if hits[pure].sum() or hits[test].sum()==0:
        raise ValueError(f"动态物体身份与计划不符 {hits.tolist()}")
    report = dict(zone=zone,n=half,slots=len(domain),sensor_origin=list(origin),static_ns=int(t[0]),
                  dynamic_ns=int(t[half]),static_points=int(np.isfinite(ranges[pure]).sum()),
                  dynamic_points=int(np.isfinite(ranges[test]).sum()),person=int(hits.sum()),
                  unknown_id=int(((marks<0)&np.isfinite(ranges)).sum()),paired=int(np.isfinite(scatter).sum()),
                  person_counts=hits[test].tolist(),angular_chord_mrad=np.nanpercentile(scatter,[50,95,99,100]).tolist())
    (output/"scan.json").write_text(json.dumps(report,indent=2))
    np.savez_compressed(output/(zone+".npz"),origin=np.array(origin),directions=fixed,
                        static=static, ranges=ranges[test],stamp=t[test]*1.e-9,person=marks[test],
                        static_ranges=ranges[pure],dirs_by_frame=rays[test],static_dirs=rays[pure],
                        channel=(domain%32).astype("u1"),time_offset_ns=(domain//32).astype("i4"),
                        static_stamp_ns=t[pure],stamp_ns=t[test])
    print("完成",report,flush=True)
