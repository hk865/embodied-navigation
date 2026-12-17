"""按冻结射线、参考点和输入收据比分，分别核对三因子与两类逐束干预。"""
import argparse
from pathlib import Path
from runpy import run_path

import numpy as np
from embodied_navigation.common.runtime_io import atomic_write_json, atomic_write_text, sha256_file
from embodied_navigation.localization_mapping.probability_map import map_query, trajectory_score as ts

HERE = Path(__file__).parent
SHARED = HERE.parent/"livo-revisit-weight/evaluate.py"
DYNAMIC = {k: (k+"2", *(k+str(i) for i in range(3,8))) for k in ("R","S","N")}
JOINT = tuple(f"J{i:03b}" for i in range(8))
GROUPS = dict(**DYNAMIC, J=JOINT)
FILES = ("windows.csv","image_updates.csv","aft_mapped_to_init.tum","post_vio_odometry.tum","planes.bin")


# 复用单面影响分支 a601c7d 的共同参考误差分解。
def decompose(gt, traces, reference, scores):
    sampled = {k: ts.poses(v, gt[:, 0]) for k, v in traces.items()}
    mask = np.logical_and.reduce([v[0] for v in sampled.values()])
    truth = gt[mask, 1:4]
    errors = {}
    for arm, (_, points) in sampled.items():
        pos = points[mask]
        r, t = ts.align_umeyama_se3(pos, truth)
        err = 1000*(pos @ r.T+t-truth)
        errors[arm] = err
        reference_score = scores[arm]["common"]
        rmse = np.sqrt(np.mean(np.sum(err**2, axis=1)))
        if len(pos) != reference_score["n"] or abs(rmse-reference_score["rmse_mm"]) > 1e-8:
            raise ValueError(f"评分分母或位置误差不同 {arm}")
    base = errors[reference]
    out = {}
    for arm, err in errors.items():
        if arm == reference:
            continue
        d = err-base
        cross = 2*np.mean(np.sum(base*d, axis=1))
        delta = np.mean(np.sum(d*d, axis=1))
        difference = np.sum(err**2-base**2, axis=1)
        if abs(difference.mean()-cross-delta) > 1e-8:
            raise ValueError(f"平方误差分解不一致 {arm}")
        out[arm] = dict(n=len(d), trajectory_difference_rms_mm=float(np.sqrt(delta)),
                        displacement_mm2=float(delta), cross_mm2=float(cross),
                        change_mm2=float(difference.mean()), improved=int((difference < 0).sum()))
    return out


def evaluate(data, root, seq, group):
    shared=run_path(str(SHARED))
    folder=root/"matrix"/seq
    target=root/"evaluation"/group
    target.mkdir(parents=True, exist_ok=True)
    names=("O", *GROUPS[group])
    folders={arm: folder/("ref" if arm=="O" else arm) for arm in names}
    if group=="J":
        observer="J000"
    else:
        observer="capture"
    checks=shared["verify"](folder, {"A":folder/observer,**folders},False)
    checks["observer"]=observer
    if group=="R":
        for name in FILES:
            if checks["sha256"]["O"][name] != checks["sha256"]["R2"][name]:
                raise ValueError("R2 改变原始结果")
    sensors=data/"cache/slam_baselines"/("M3DGR_"+seq)
    pose=ts.score(seq,folders,sensors)
    render=map_query.renderer(root/"render.so")
    # 公共函数以 A 作为第一组的时刻锚点。
    paths={"A" if a=="O" else a:f for a,f in folders.items()}
    key=tuple(paths)
    mapping=shared["maps"](data,paths,target,seq,render,(key,))[key]
    for sensor in ("avia","depth"):
        mapping[sensor]["O"]=mapping[sensor].pop("A")
    truth=ts._load(sensors/"gt.tum")
    base=group+"2" if group in ("S","N") else "O"
    effects={}
    for stage in ts.STAGES:
        traces={a:ts._load(f/(stage+".tum")) for a,f in folders.items()}
        effects[stage]=decompose(truth,traces,base,pose[stage])
    table=shared["table"](pose,{names:mapping},False)
    rules={f.name:sha256_file(f) for f in (Path(__file__),Path(ts.__file__),Path(map_query.__file__),root/"render.so")}
    rules["shared"]=sha256_file(SHARED)
    result=dict(seq=seq,group=group,pose=pose,mapping=mapping,checks=checks,reference=base,
                rules=rules,decomposition=effects)
    atomic_write_json(target/(seq+".json"),result,indent=2,ensure_ascii=False,allow_nan=False)
    atomic_write_text(target/(seq+".csv"),table)
    print(seq,group,[(a,round(pose[ts.STAGES[1]][a]["common"]["rmse_mm"],3)) for a in names],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("root",type=Path)
    parser.add_argument("seq",choices=("Dynamic01","Dynamic03"))
    parser.add_argument("group",choices=tuple(GROUPS))
    a=parser.parse_args()
    evaluate(a.data,a.root,a.seq,a.group)
