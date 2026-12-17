"""受控回波离开后的配对追踪。所有观测只用于后验统计。"""

import csv
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.probability_map import map_query as mq
from embodied_navigation.localization_mapping.probability_map import trajectory_score as ts

STATES = ("ghost", "background", "unknown", "other")
TOPICS = dict(D="livo-delayed-write", B="livo-surface-retirement", C="livo-background-recovery")
RUN = "20261217-history"


def save(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def branches(runs, group, seq, selected):
    return {a+k: runs / TOPICS[a] / RUN / group / "matrix" / seq / (a+k)
            for a in selected for k in "12"}


def intercepted(prior, seq, stamps):
    """以原始点序读取被遮住的真实返回。恢复目标是同一次原始距离。"""
    capture = prior / "matrix" / seq / "capture/xyz.bin"
    labels = prior / "masks" / (seq+"-S.bin")
    dtype = np.dtype([("index", "<u4"), ("xyz", "<f4", 3)])
    with capture.open("rb") as a, labels.open("rb") as b:
        for i, t in enumerate(stamps):
            header = a.read(20)
            stamp, n, _ = struct.unpack("<dIQ", header)
            if header != b.read(20) or abs(stamp-t) > 1e-5:
                raise ValueError(f"束序不同 {seq} {i}")
            pts = np.fromfile(a, "<f4", count=n*3).reshape(n, 3)
            m, = struct.unpack("<I", b.read(4))
            rec = np.fromfile(b, dtype, count=m)
            if len(rec) != m or (np.diff(rec["index"].astype(int)) <= 0).any():
                raise ValueError("截断或重复的束序号")
            q = pts[rec["index"]].astype(float)
            p = rec["xyz"].astype(float)
            front = np.linalg.norm(p, axis=1)
            back = np.linalg.norm(q, axis=1)
            ok = (back >= .4) & (back <= 6) & (back-front >= .30)
            ray = p[ok]/front[ok, None]
            if not np.allclose(ray, q[ok]/back[ok, None], atol=1e-6):
                raise ValueError("前后回波并非同一方向")
            yield i, m, ray, front[ok], back[ok]
        if a.read(1) or b.read(1):
            raise ValueError("轨迹未穷尽回波")


def classify(pred, front, back):
    return np.select([np.abs(pred-front) <= .10, np.abs(pred-back) <= .10,
                      ~np.isfinite(pred)], [0, 1, 2], default=3)


def transition(x, y):
    return np.bincount(4*x+y, minlength=16).reshape(4, 4)


def table(seq, scope, name, ref, obs, later):
    base = "C1" if name == "C2" else "S2"
    m = transition(ref, obs)
    repeat = transition(obs[later >= 0], later[later >= 0])
    result = dict(seq=seq, scope=scope, arm=name, base=base, n=int(m.sum()))
    result.update(zip(STATES, m.sum(axis=0)))
    for i, a in enumerate(STATES):
        for j, b in enumerate(STATES):
            result[a+"_to_"+b] = m[i, j]
    result.update(later_n=repeat.sum(), later_from_ghost=repeat[0].sum(),
                  later_still_ghost=repeat[0, 0], later_background=repeat[0, 1])
    return result


def compare(runs, seq, selected, render, picture=None):
    prior = runs / "livo-plane-joint/20261217-paired"
    base = prior / "matrix" / seq
    dirs = dict(O=base/"ref", S6=base/"S6", S2=base/"S2", **branches(runs, "S", seq, selected))
    traces = {a: ts._load(p/"aft_mapped_to_init.tum") for a, p in dirs.items()}
    times = traces["O"][:, 0]
    snapshots = {a: dict(mq.snapshots(p/"planes.bin")) for a, p in dirs.items()}
    stamps = np.array(list(snapshots["O"]))
    cfg = mq.config(base/"ref")
    calib = cfg["extrin_calib"]
    width = cfg["lio"]["voxel_size"]
    for key in dirs:
        if list(snapshots[key]) != stamps.tolist() or not np.array_equal(traces[key][:, 0], times):
            raise ValueError(f"查询时序不同 {key}")
    batches = list(intercepted(prior, seq, times))
    count = sum(m for _, m, *_ in batches)
    total = sum(len(ray) for _, _, ray, *_ in batches)
    groups = {}
    repeats = {}
    identifiers, positions = [], []
    seen = set()
    for idx, t in enumerate(stamps):
        valid = [b for b in batches if 1.6 <= t-times[b[0]] < 4.6 and len(b[2]) and b[0] not in seen]
        if not valid:
            continue
        seen.update(b[0] for b in valid)
        frame = np.concatenate([np.full(len(r), i) for i, _, r, *_ in valid])
        rays, front, back = [np.concatenate([b[k] for b in valid]) for k in (2, 3, 4)]
        sweep = np.floor((times[frame]-times[0]-2)/6).astype(int)+1
        identifiers.append(np.column_stack([np.full(len(frame), idx), sweep]))
        for name, tr in traces.items():
            imu = Rotation.from_quat(tr[:, 4:]).as_matrix()
            origins = tr[:, 1:4]+imu @ np.array(calib["extrinsic_T"])
            transform = imu @ np.array(calib["extrinsic_R"]).reshape(3, 3)
            directions = np.einsum("ijk,ik->ij", transform[frame], rays)
            if name == "O":
                k = np.argmin(np.abs(times-times[0]-2))
                x, y = transform[k, :2, 0]
                tangent = np.array([-y, x, 0])/np.hypot(x, y)
                d = origins[frame]+front[:, None]*directions-origins[k]
                positions.append(np.column_stack([d@tangent, d[:, 2]]))

            def query(stamp):
                pred = render(snapshots[name][stamp], width, origins[frame], directions)
                return classify(pred, front, back)
            groups.setdefault(name, []).append(query(t))
            repeats.setdefault(name, []).append(query(stamps[idx+1]) if idx+1 < len(stamps)
                                                 else np.full(len(frame), -1))
    labels = {a: np.concatenate(arr) for a, arr in groups.items()}
    repeat = {a: np.concatenate(arr) for a, arr in repeats.items()}
    snap, sweep = np.vstack(identifiers).T
    parts = {"all": np.ones(len(snap), bool), "clear_controls": (labels["O"] == 1) & (labels["S6"] == 1)}
    parts.update({"sweep"+str(i): sweep == i for i in np.unique(sweep)})
    parts.update({"snap"+str(i): snap == i for i in np.unique(snap)})
    if picture:
        use = (sweep == 1) & parts["clear_controls"]
        picture(seq, np.vstack(positions)[use], {a: v[use] for a, v in labels.items()})
    rows = []
    for scope, part in parts.items():
        for arm in dirs:
            ref = labels["C1" if arm == "C2" else "S2"]
            rows.append(table(seq, scope, arm, ref[part], labels[arm][part], repeat[arm][part]))
    print(seq, "替换、候选、可复查、非歧义", count, total, len(snap), parts["clear_controls"].sum())
    return rows
