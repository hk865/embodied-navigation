"""在保持实际关联、滤波先验和残差不变时，反算有无激光暂缓的两次更新。"""
from pathlib import Path

import numpy as np


def decode(path):
    """每行 12 个状态量、三个列主序 6×6 矩阵和四个 6 维向量。"""
    path = Path(path)
    if path.stat().st_size % (144*8):
        raise ValueError("truncated information trace")
    data = np.fromfile(path, dtype="<f8").reshape(-1, 144)
    if not data.size or not np.isfinite(data).all():
        raise ValueError("missing or invalid solver output")
    fields = ("time", "formal", "iteration", "active", "rows", "suspect", "stable",
              "stable_suspect", "changed", "gate_before", "gate_after", "gate_applied")
    y = {k: data[:, j] for j, k in enumerate(fields)}
    for j, key in zip((12, 48, 84), ("H", "loss", "P")):
        y[key] = data[:, j:j+36].reshape(-1, 6, 6).transpose(0, 2, 1)
    for j, key in zip((120, 126, 132, 138), ("g", "drop", "prior", "step")):
        y[key] = data[:, j:j+6]
    if not np.array_equal(y["gate_applied"], np.where(y["active"], y["gate_after"], y["gate_before"])):
        raise ValueError("inconsistent anchor threshold")
    return y


def solve(p, h, g, prior):
    """用位姿边缘块重现完整状态更新中的前六维，避免求协方差逆。"""
    return np.linalg.solve(np.eye(6)+p@h, prior[..., None]+p@g[..., None])[..., 0]


def impact(y):
    a = y["active"]
    h = y["H"] + a[:, None, None]*y["loss"]
    g = y["g"] + a[:, None]*y["drop"]
    x = solve(y["P"], h, g, y["prior"])
    z = solve(y["P"], h-y["loss"], g-y["drop"], y["prior"])
    discrepancy = np.max(np.abs(np.where(a[:, None] == 0, x, z)-y["step"]), axis=1)
    scale = np.array([.25, .25, .25, 1., 1., 1.])
    normal = scale[:, None]*h*scale
    change = scale[:, None]*y["loss"]*scale
    values, vectors = np.linalg.eigh((normal+normal.transpose(0, 2, 1))*.5)
    axis = vectors[:, :, 0]
    weak_loss = np.einsum("ij,ijk,ik->i", axis, change, axis)
    weak_info = values[:, 0]
    trace_loss = np.trace(change, axis1=1, axis2=2)
    supported = weak_info > np.finfo(float).eps*6*values[:, -1]

    def ratio(v, w):
        return np.divide(v, w, out=np.full(len(w), np.nan), where=supported)

    return dict(supported=supported, ratio=ratio(weak_info, values[:, -1]), weak_info=weak_info,
                direct=ratio(weak_loss, weak_info), total=ratio(trace_loss, values.sum(axis=1)),
                delta_mm=1000*np.linalg.norm((z-x)[:, 3:], axis=1),
                # 六维归一化投影中，1 弧度旋转相当于 4 米切向位移。
                along_mm=1000*np.abs(((z-x)/scale*axis).sum(axis=1)),
                rotation_mrad=1000*np.linalg.norm((z-x)[:, :3], axis=1), error=discrepancy)


def validate_steps(y, laser):
    """本批只测有试配并正式过滤的 11W。每次激光各有两组从零起的连续迭代。"""
    start = np.flatnonzero(y["iteration"] == 0)
    if not np.array_equal(y["time"][start], np.repeat(laser["time"], 2)):
        raise ValueError("missing scan or trial")
    lengths = np.diff(np.r_[start, len(y["time"])])
    if (not np.array_equal(y["formal"], np.repeat(np.tile([0, 1],len(laser)), lengths)) or
            not np.array_equal(y["time"], np.repeat(y["time"][start], lengths)) or
            not np.array_equal(y["iteration"], np.arange(len(y["time"]))-np.repeat(start, lengths))):
        raise ValueError("iteration order")
    last = (start+lengths-1)[1::2]
    if not np.array_equal(y["rows"][last], laser["matched"]):
        raise ValueError("different accepted rows")
    return last


def summaries(y, q, last):
    t = y["time"]-y["time"][0]
    windows = ((0, 50), (50, 75), (75, 95), (95, 115), (115, np.inf), (180, 230), (0, np.inf))
    for begin, end in windows:
        for phase in ("trial","formal","last"):
            if phase == "last":
                keep = np.zeros(len(t), bool)
                keep[last] = True
            else:
                keep = y["formal"] == (phase == "formal")
            keep &= (t >= begin) & (t < end)
            for region, mask in (("all", keep), ("weak", keep & (q["ratio"] <= .01)),
                                 ("other", keep & (q["ratio"] > .01))):
                if not mask.any():
                    continue
                change = mask & (y["changed"] != 0)
                actual = change & (y["active"] == 1)
                item = dict(window=f"{begin}-{end}", phase=phase, region=region,
                            scans=len(np.unique(t[mask])), iters=int(mask.sum()),
                            solver_error=q["error"][mask].max(),
                            changes=len(np.unique(t[change])), affected=len(np.unique(t[actual])),
                            changed_rows=int(y["changed"][mask].sum()),
                            suspected_rows=int(y["suspect"][mask].sum()),
                            rows=int(y["rows"][mask].sum()),
                            threshold_flips=int((y["gate_before"][mask]!=y["gate_after"][mask]).sum()),
                            singular=int((~q["supported"][mask]).sum()))
                for key in ("ratio","weak_info","direct","total","delta_mm","along_mm","rotation_mrad"):
                    valid = np.isfinite(q[key])
                    for prefix, group in (("", mask), ("changed_", change)):
                        v = q[key][group & valid]
                        if len(v):
                            for suffix, value in zip(("median","p95","max"), np.percentile(v,[50,95,100])):
                                item[prefix+key+"_"+suffix] = value
                yield item
