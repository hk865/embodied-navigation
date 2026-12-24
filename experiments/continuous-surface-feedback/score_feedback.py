"""只对已封存的输出评分，不向估计器传递参考轨迹或全段对齐结果。"""

import argparse
from pathlib import Path
import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from pose_eval import trajectory
from visits import VISITS


def position_mm(poses, target):
    """计算对应位姿的逐帧位置误差，单位为毫米。"""
    return np.linalg.norm(poses[:, :3, 3]-target[:, :3, 3], axis=1)*1000


def reference(source, visit):
    """读取指定复访趟次的独立评分参考。"""
    first = source/VISITS["A"]/"evaluation"/"truth.npz"
    archive = source/VISITS[visit]/"evaluation"/"truth.npz"
    with np.load(first) as base, np.load(archive) as test:
        # 用首次建图的固定坐标系评分。当前复访不得通过全段配准消除起点误差。
        return base["anchor"] @ np.linalg.inv(test["anchor"]) @ test["body"]


def latency(trace, clock):
    """按实际记录端间隔做单线程先到先服务重放，不把仿真时钟和墙钟相减。"""
    arrivals = clock["post"][:len(trace), 1]
    intervals = np.diff(arrivals)/1.e6
    occupied = np.empty(len(trace))
    for i, runtime in enumerate(trace["runtime_ms"]):
        occupied[i] = runtime+(max(0., occupied[i-1]-intervals[i-1]) if i else 0.)
    return dict(next_post=int((occupied[:-1] > intervals).sum()),
                deadline=int((occupied > 100.).sum()),
                p95_ms=float(np.percentile(occupied, 95)), maximum_ms=float(occupied.max()))


def compare(source, run, folder, visit, arms):
    """对齐已封存的各臂输出并比较位姿误差。"""
    stream = source/VISITS[visit]/"sensors"
    truth = reference(source, visit)
    base = np.load(stream/"post_vio_odometry.npz")
    stamps = base["stamp_ns"]
    vectors = {"post": base["poses"]}
    for name, key in (("backend", "corrected_odometry"), ("lio", "aft_mapped_to_init")):
        with np.load(stream/(key+".npz")) as raw:
            np.testing.assert_array_equal(raw["stamp_ns"], stamps)
            vectors[name] = raw["poses"]
    clock = dict(np.load(run/"streams"/visit/"arrivals.npz"))
    rows = {}
    for name in arms:
        path = folder/name/(visit+".npz")
        receipt = load_json(path.with_suffix(".json"))
        if receipt["sha256"] != sha256_file(path):
            raise ValueError("回放轨迹与收据不符")
        with np.load(path) as data:
            trace = data["trace"]
            np.testing.assert_array_equal(trace["stamp"], stamps[:len(trace)])
            if receipt.get("transport") != "ros":
                np.testing.assert_array_equal(trace["trigger"], clock["post"][:len(trace), 2])
            if np.any(trace["available"] > trace["trigger"]):
                raise ValueError("估计器使用了触发时尚未收到的数据")
            vectors[name] = data["poses"]
            rows[name] = dict(runtime=receipt, queue=latency(trace, clock))
    initial = position_mm(vectors["post"], truth)
    for name, estimate in vectors.items():
        ref = truth[:len(estimate)]
        err = position_mm(estimate, ref)
        diff = err-initial[:len(err)]
        entry = rows.setdefault(name, {})
        entry.update(trajectory(estimate, ref))
        entry.update(count=len(err), over_20mm=int((err > 20.).sum()), worse_5mm=int((diff > 5.).sum()),
                     improved_5mm=int((diff < -5.).sum()), peak_mm=float(err.max()),
                     peak_index=int(np.argmax(err)), final_mm=float(err[-1]), worst_deterioration_mm=float(diff.max()))
        print(visit, name, *(round(v, 3) for v in [entry["anchor_rmse_mm"], entry["anchor_p95_mm"],
               entry["anchor_deg"], entry["per_step"]["mm"], entry["per_10"]["mm"], entry["peak_mm"]]),
              entry["worse_5mm"], flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "run", "folder", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--visits", nargs="+", default=["B", "C", "D"])
    parser.add_argument("--arms", nargs="+", required=True)
    args = parser.parse_args()
    result = {v: compare(args.source, args.run, args.folder, v, args.arms) for v in args.visits}
    atomic_write_json(args.out, result, indent=2)
