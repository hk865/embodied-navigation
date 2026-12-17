"""固定首发轨迹上连续逐包测距。每包只用包头前两次位姿外推。"""
import json
import sys
import time
import resource
from pathlib import Path
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.localization_mapping.probability_map.stopping import classify, decide


def packets(path, trace, cfg):
    import rosbag2_py as ros
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py.point_cloud2 import read_points

    reader = ros.SequentialReader()
    reader.open(ros.StorageOptions(uri=str(path), storage_id="mcap"), ros.ConverterOptions("", ""))
    reader.set_filter(ros.StorageFilter(topics=[cfg["common"]["lid_topic"]]))
    rot = Rotation.from_quat(trace[:, 4:8])
    cal = cfg["extrin_calib"]
    while reader.has_next():
        _, buffer, stamp = reader.read_next()
        t = stamp/1.e9
        if t-trace[0, 0] < 1.:
            continue
        if t-trace[0, 0] >= 46.:
            break
        msg = deserialize_message(buffer, PointCloud2)
        assert msg.header.stamp.sec*10**9+msg.header.stamp.nanosec == stamp
        raw = read_points(msg, skip_nans=False)
        p = np.column_stack([raw[c] for c in "xyz"]).astype(float)
        dist = np.linalg.norm(p, axis=1)
        ok = (dist > .5) & (dist < 12) & np.isfinite(raw["intensity"]) & (raw["ring"] < cfg["preprocess"]["scan_line"])
        k = np.searchsorted(trace[:, 0], t)-1
        age = t-trace[k, 0]
        assert 0 < age < .16
        dt = trace[k, 0]-trace[k-1, 0]
        ratio = (age+raw["t"][ok]*1.e-9)/dt
        w = (rot[k-1].inv()*rot[k]).as_rotvec()
        R = (rot[k]*Rotation.from_rotvec(ratio[:, None]*w)).as_matrix()
        x = trace[k, 1:4]+ratio[:, None]*(trace[k, 1:4]-trace[k-1, 1:4])
        o = x+R @ cal["extrinsic_T"]
        q = p[ok] @ np.reshape(cal["extrinsic_R"], (3, 3)).T
        yield t, o, o+np.einsum("nij,nj->ni", R, q)


def evaluate(v, dt, viewpoints):
    held = v[:, dt > 3.]
    hit, gone = (held > 0).sum(1), (held < 0).sum(1)
    y = ((hit >= 3) & (gone == 0)).astype(int)-((gone >= 3) & (hit == 0))
    train = dt <= 3.
    tests = [decide(v[:, train], dt[train], a) for a in ("fixed", "groups", "sprt", "risk")]
    views = np.unique(np.floor(np.array(viewpoints)[train]/.10), axis=0, return_inverse=True)[1].ravel()
    features = []
    for pred, delay, used in tests:
        visible = (v[:, train] != 0) & (dt[train][None, :] <= delay[:, None])
        distinct = sum(visible[:, views == k].any(axis=1) for k in np.unique(views))
        features.extend([pred, delay, used, distinct])
    return np.column_stack([y]+features)


def summarize(rows):
    y = rows[:, 0]
    decided = rows[:, 1::4] != 0
    common = (y != 0) & decided.all(axis=1)
    out = dict(anchors=len(y), hits=int(sum(y > 0)), passes=int(sum(y < 0)), common=int(sum(common)))
    for i, name in enumerate(("fixed", "groups", "sprt", "risk")):
        pred, latency, votes, cells = rows[:, i*4+1:i*4+5].T
        ok = pred != 0
        test = (y != 0) & ok
        out[name] = dict(undecided=float(1-ok.mean()), mean_votes=float(votes.mean()), view_cells=float(cells.mean()),
                         n=int(sum(test)), p50_s=float(np.median(latency[ok])), p95_s=float(np.quantile(latency[ok], .95)),
                         wrong=float(np.mean(pred[test] != y[test])), common_wrong=float(np.mean(pred[common] != y[common])),
                         false_clear=float(np.mean(pred[y > 0] < 0)), cleared=float(np.mean(pred[y < 0] < 0)),
                         loss=float(np.mean(np.where(ok, (pred != y)*1., .25)[y != 0])))
    return out


def run(data, name):
    baseline = data/"runs/livo-joint-frontend/20261216-closed-loop/matrix"/name/"00O"
    receipt = json.loads((baseline/"receipt.json").read_text())
    bag = Path(receipt["data"])
    trajectory = baseline/"aft_mapped_to_init.tum"
    cfg = baseline/"frontend.yaml"
    assert receipt["complete"] and sha256_file(cfg) == receipt["frontend"]
    assert sha256_file(trajectory) == receipt["aft_mapped_to_init"]["sha256"]
    config = yaml.safe_load(cfg.read_text())["/**"]["ros__parameters"]
    active, results, stamps, times = [], [], [], []
    for t, o, end in packets(bag, np.loadtxt(trajectory), config):
        start = time.perf_counter()
        remain = []
        for birth, x, evidence, delta, viewpoint in active:
            if t-birth > 5.:
                results.append(evaluate(np.column_stack(evidence), np.array(delta), viewpoint))
            else:
                remain.append((birth, x, evidence, delta, viewpoint))
        active = remain
        if active:
            v = classify(np.vstack([a[1] for a in active]), o, end)
            for a, part in zip(active, np.split(v, len(active))):
                a[2].append(part)
                a[3].append(t-a[0])
                a[4].append(o.mean(0))
        if len(stamps) % 10 == 0:
            mask = np.linalg.norm(end-o, axis=1) < 6
            x = end[mask]
            active.append((t, x[np.linspace(0, len(x)-1, 600, dtype=int)], [], [], []))
        stamps.append(t)
        times.append((time.perf_counter()-start)*1000)
    stats = summarize(np.vstack(results))
    stats.update(frames=len(stamps), cohorts=len(results), gap_max=float(max(np.diff(stamps))),
                 query_ms=np.quantile(times, [.5,.95]).tolist(), peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 input={str(p):sha256_file(p) for p in [cfg,trajectory,bag/"metadata.yaml",baseline/"receipt.json"]})
    return stats


if __name__ == "__main__":
    data, output = map(Path, sys.argv[1:])
    for seq in ("Dynamic01", "Dynamic03", "Corridor02"):
        stats = run(data, seq)
        (output/(seq+".json")).write_text(json.dumps(stats, indent=2))
        print(seq, stats["frames"], stats["anchors"], flush=True)
