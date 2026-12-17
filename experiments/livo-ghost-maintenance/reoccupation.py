"""保存旧指标，另按模拟横穿的再次占据时间截尾。仅复核，不能接入决策。"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from counterfactual import RUN, branches, classify, intercepted, mq, save, table, ts


def sweeps(centers, axes, o, d, back, first, now):
    """将有限面运动反解为每条历史束的占用区间，包含两次快照之间已解除的遮挡。"""
    current = np.full(len(back), np.nan)
    began = np.full(len(back), np.inf)
    for start, center, normal in zip((2, 8, 14, 20), centers, axes):
        if now < start:
            continue
        cosine = d @ normal
        t = np.divide((center-o)@normal, cosine, out=np.zeros_like(back), where=np.abs(cosine)>1e-9)
        offset = o+t[:, None]*d-center
        lateral = offset@np.array([-normal[1], normal[0], 0.])
        lo = start+np.maximum(0., (lateral+1.5-.4)/.6)
        hi = start+np.minimum(5., (lateral+1.5+.4)/.6)
        possible = ((first < start) & (t > .5) & (back-t > .10) &
                    (np.abs(offset[:, 2]) <= .9) & (lo <= hi) & (lo < start+5))
        began[possible] = np.minimum(began[possible], lo[possible])
        active = possible & (now >= lo) & (now <= hi) & (now < start+5)
        current[active] = t[active]
    return began <= now, current


def in_world(trace, ext):
    rotation = Rotation.from_quat(trace[:, 4:]).as_matrix()
    return (trace[:, 1:4]+rotation@np.array(ext["extrinsic_T"]),
            rotation@np.array(ext["extrinsic_R"]).reshape(3, 3))


def audit(runs, seq, render, previous):
    prior = runs/"livo-plane-joint/20261217-paired"
    base = prior/"matrix"/seq
    dirs = dict(O=base/"ref", S6=base/"S6", S2=base/"S2", **branches(runs, "S", seq, "DBC"))
    maps = {a: dict(mq.snapshots(p/"planes.bin")) for a, p in dirs.items()}
    stamps = np.array(list(maps["O"]))
    cfg = mq.config(dirs["O"])
    trace = ts._load(base/"capture/aft_mapped_to_init.tum")
    times = trace[:, 0]
    rel = times-times[0]
    frames = [int(np.argmin(abs(rel-start))) for start in (2,8,14,20)]
    transforms = {}
    for arm, path in dirs.items():
        tr = ts._load(path/"aft_mapped_to_init.tum")
        if not np.array_equal(times, tr[:, 0]) or not np.array_equal(stamps, list(maps[arm])):
            raise ValueError("回放时间轴不同")
        transforms[arm] = in_world(tr, cfg["extrin_calib"])
    origin, rot = transforms["O"]
    axes = rot[frames,:,0].copy()
    axes[:,2] = 0.
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    centers = origin[frames]+1.8*axes
    samples = list(intercepted(prior,seq,times))
    seen = set()
    metadata, state, match = [], {}, {}
    surfaces = []
    for index, stamp in enumerate(stamps):
        group = [b for b in samples if b[0] not in seen and 1.6 <= stamp-times[b[0]] < 4.6 and len(b[2])]
        if not group:
            continue
        seen.update(b[0] for b in group)
        frames = np.concatenate([np.full(len(x), i) for i, _, x, *_ in group])
        ray, front, back = [np.concatenate([b[k] for b in group]) for k in (2,3,4)]
        o = origin[frames]
        d = np.einsum("ijk,ik->ij",rot[frames],ray)
        p, q = o+d*front[:,None], o+d*back[:,None]
        scales = [np.all(np.floor(p/h)==np.floor(q/h), axis=1) for h in (.5,.25,.125)]
        # 诊断下界使用原渲染器 0.4 m 近裁面。仅平移查询起点，不改变树和观测。
        def behind(lower):
            shift = lower-.4
            prediction = render(maps["S2"][stamp], cfg["lio"]["voxel_size"], o+shift[:,None]*d, d)+shift
            return (np.abs(prediction-back) <= .10) & (prediction <= 6.)
        surfaces.append(np.column_stack([behind(front+.100001),behind(back-.10)]))
        flags = []
        for j in (0, 1):
            if index+j == len(stamps):
                flags.append(np.full(len(back), -1))
                for key in state:
                    if key[0] == j:
                        state[key].append(np.full(len(back), -1))
                        match[key].append(np.zeros(len(back), bool))
                continue
            tsnap = stamps[index+j]
            last = np.searchsorted(times, tsnap+1e-6, side="right")-1
            touched, active = sweeps(centers, axes, o, d, back, rel[frames], rel[last])
            flag = np.select([np.abs(active-front) <= .10, np.isfinite(active), touched],
                             [1, 2, 3], default=0)
            flags.append(flag)
            for mode in ("own", "fixed"):
                for arm in dirs:
                    pos, mat = transforms[arm if mode == "own" else "O"]
                    direction = np.einsum("ijk,ik->ij", mat[frames], ray)
                    pred = render(maps[arm][tsnap], cfg["lio"]["voxel_size"], pos[frames], direction)
                    key = j, mode, arm
                    state.setdefault(key, []).append(classify(pred, front, back))
                    match.setdefault(key, []).append(np.abs(pred-active) <= .10)
        metadata.append(np.column_stack([*scales,*flags]))
    meta = np.vstack(metadata)
    result = {k:np.concatenate(v) for k,v in state.items()}
    present = {k:np.concatenate(v) for k,v in match.items()}
    stats = dict(seq=seq,n=len(meta),**{name:int(meta[:,i].sum())
                                       for i,name in enumerate(("same50","same25","same125"))})
    exposed, exists = np.vstack(surfaces).T
    use = (meta[:,3] == 0) & (result[0,"fixed","S2"] == 0)
    across = use & (meta[:,0] == 0)
    regained = result[0,"fixed","B1"] == 1
    for key, mask in (("target",use),("cross",across)):
        for what, keep in (("n",mask), ("next_bg",exposed), ("has_bg",exists),
                           ("B1_bg",regained), ("B1_exposed", regained & exposed),
                           ("B1_preexisting", regained & exists)):
            stats[key+"_"+what] = int((mask & keep).sum())
    out = []
    for j, horizon in enumerate(("first","next")):
        flag = meta[:,3+j]
        if j and ((meta[:,3]>0) & (flag==0)).any():
            raise ValueError("再占据后不应重新计入同一存续事件")
        strata = dict(all=flag>=0, clear=flag==0, near=flag==1, occluded=flag==2, reopened=flag==3)
        strata["controls_clear"] = strata["clear"] & (result[j,"own","O"]==1) & (result[j,"own","S6"]==1)
        for name, mask in strata.items():
            stats[horizon+"_"+name] = int(mask.sum())
            for mode in ("own","fixed"):
                for a in dirs:
                    reference = "C1" if a=="C2" else "S2"
                    x = result[j,mode,reference]
                    y = result[j,mode,a]
                    after = np.full(len(y),-1) if j else np.where(meta[:,4]==0, result[1,mode,a], -1)
                    row = table(seq, name, a, x[mask], y[mask], after[mask])
                    row.update(horizon=horizon, query=mode, current_panel=int(present[j,mode,a][mask].sum()))
                    if (j,name,mode)==(0,"all","own"):
                        old = previous[seq,a]
                        for k,v in old.items():
                            if not k.startswith("later_") and v != str(row[k]):
                                raise ValueError((seq,a,k,v,row[k]))
                    out.append(row)
    return stats,out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    folder = args.runs/"livo-ghost-maintenance"/RUN
    with (folder/"DBC-panel.csv").open() as f:
        old = {(r["seq"], r["arm"]):r for r in csv.DictReader(f) if r["scope"]=="all"}
    totals, all_rows = [], []
    for seq in ("Dynamic01","Dynamic03"):
        sample, rows = audit(args.runs,seq,mq.renderer(folder/"render.so"),old)
        print(sample,flush=True)
        totals.append(sample)
        all_rows.extend(rows)
    save(args.output/"crossing.csv",totals)
    save(args.output/"censored.csv",all_rows)
