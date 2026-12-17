"""实录地图的独立 Avia 重访。只用本快照的第一交点，不按整根体素计票。"""
from collections import Counter
import struct

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.probability_map import map_query as mq
from embodied_navigation.localization_mapping.probability_map import trajectory_score as ts
from counterfactual import branches


def visibility(ids, error, eligible, cuts, count):
    """同一视角命中优先，归并面级重访。"""
    support = np.zeros(count, int)
    empty = np.zeros(count, int)
    for left, right in zip(cuts, cuts[1:]):
        i = slice(left, right)
        ok = eligible[i] & (ids[i] >= 0)
        face, delta = ids[i][ok], error[i][ok]
        match = np.bincount(face[np.abs(delta) <= .10], minlength=count) > 0
        miss = np.bincount(face[delta > .30], minlength=count) > 0
        support += match
        empty += miss & ~match
    return support, empty


def stats(planes, rays, pred, ids, truth, cuts):
    usable = ids >= 0
    normals = planes[ids[usable], 3:6]
    eligible = np.zeros(len(ids), bool)
    eligible[usable] = ((np.abs(normals[:, 2]) < .8) &
                        (np.abs(np.einsum("ij,ij->i", normals, rays[usable])) >= .2))
    delta = truth-pred
    support, empty = visibility(ids, delta, eligible, cuts, len(planes))
    suspect = (empty >= 3) & (support == 0)
    stable = (support >= 3) & (empty == 0)
    anchor = eligible & (np.abs(delta) <= .1)
    anchor[eligible] &= stable[ids[eligible]]
    votes = support+empty
    record = Counter(leaves=len(planes), rays=len(pred), covered=usable.sum(),
                     close=(delta > .30).sum(), hit=(np.abs(delta) <= .1).sum(),
                     usable3=(votes >= 3).sum(), suspect=suspect.sum(), stable=stable.sum())
    return anchor, suspect, votes, record


class Captured:
    """同源后续扫描，从一次冻结的去畸变坐标生成统一目标。"""

    def __init__(self, base):
        self.time = ts._load(base/"capture/aft_mapped_to_init.tum")[:, 0]
        self.xyz = []
        with (base/"capture/xyz.bin").open("rb") as f:
            for t in self.time:
                stamp, n, _ = struct.unpack("<dIQ", f.read(20))
                if abs(stamp-t) > 1e-5:
                    raise ValueError("捕获时间不同")
                self.xyz.append(np.fromfile(f, "<f4", count=n*3).reshape(n, 3))

    def bind(self, path, trace):
        if not np.array_equal(self.time, trace[:, 0]):
            raise ValueError("时间线不一致")
        e = mq.config(path)["extrin_calib"]
        r = Rotation.from_quat(trace[:, 4:]).as_matrix()
        self.origin = trace[:, 1:4]+r @ np.array(e["extrinsic_T"])
        self.rotation = r @ np.array(e["extrinsic_R"]).reshape(3, 3)

    def targets(self, i):
        x = self.xyz[i].astype(float)
        z = np.linalg.norm(x, axis=1)
        ids = np.flatnonzero((z >= .4) & (z <= 6))
        rays = (x[ids]/z[ids, None]) @ self.rotation[i].T
        return ids, z[ids], self.origin[i]+np.zeros_like(rays), rays


def compare_real(runs, seq, selected, render, mid=False):
    prior = runs/"livo-plane-joint/20261217-paired/matrix"/seq/"ref"
    dirs = dict(ref=prior, **branches(runs, "O", seq, selected))
    source = Captured(prior.parent) if mid else mq.Laser(runs/"livo-replay-evidence/20261216-sensors"/("M3DGR_"+seq)/"avia.npz")
    width = mq.config(prior)["lio"]["voxel_size"]
    snapshots = {k: dict(mq.snapshots(f/"planes.bin")) for k, f in dirs.items()}
    track = "aft_mapped_to_init.tum" if mid else "post_vio_odometry.tum"
    traces = {k: ts._load(f/track) for k, f in dirs.items()}
    stamps = list(snapshots["ref"])
    if any(list(v) != stamps for v in snapshots.values()):
        raise ValueError("快照时刻不匹配")
    rows, details = [], []
    totals = {k: Counter() for k in dirs}
    unique = {k: set() for k in dirs}
    inspected = {k: set() for k in dirs}
    for index, t in enumerate(stamps):
        expected = t+np.arange(1, 6)*.5
        # 末帧没有后续轨迹，不能用包内更晚的观测外推。
        if expected[-1] > traces["ref"][-1, 0]:
            continue
        scans = np.array([np.argmin(np.abs(source.time-g)) for g in expected])
        if np.max(np.abs(source.time[scans]-expected)) > .26 or len(set(scans)) != 5:
            continue
        anchors = {}
        ref_keys = None
        for name, path in dirs.items():
            planes = snapshots[name][t]
            source.bind(path, traces[name])
            views = [source.targets(i) for i in scans]
            if any(not len(view[0]) for view in views):
                raise ValueError(f"空视角 {seq} {name} {t}")
            cuts = np.cumsum([0]+[len(view[0]) for view in views])
            ids, truth, orig, rays = map(np.concatenate, zip(*views))
            if ref_keys is None:
                ref_keys = (ids, truth, cuts)
            elif any(not np.array_equal(a, b) for a, b in zip((ids, truth, cuts), ref_keys)):
                raise ValueError(f"射线不同 {seq} {name} {t}")
            pred, leaf = render(planes, width, orig, rays)
            anchor, suspect, votes, record = stats(planes, rays, pred, leaf, truth, cuts)
            unique[name].update(p.tobytes() for p in planes[suspect])
            inspected[name].update(p.tobytes() for p in planes[votes >= 3])
            anchors[name] = anchor
            base = anchors["C1" if name == "C2" else "ref"]
            record.update(anchor_n=base.sum(), anchor_unknown=(~np.isfinite(pred[base])).sum(),
                          anchor_wrong=(np.abs(pred[base]-truth[base]) > .1).sum(),
                          snapshots=1, views=len(views))
            totals[name].update(record)
            details.append(dict(seq=seq, snap=index, time=t, arm=name, **record))
    for name, total in totals.items():
        rows.append(dict(seq=seq, arm=name, **total, unique_suspect=len(unique[name]),
                         unique_usable3=len(inspected[name])))
    return rows, details
