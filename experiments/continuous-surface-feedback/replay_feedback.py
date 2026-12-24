"""逐帧回放并封存估计值和运行成本。不调用评分器，不读后端、真值和最终轨迹。"""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from arrival_stream import RecordedStream
from feedback import CausalFeedback, ARMS, perturb
from observable_map import read_guard, FrozenSurface
from photometric_factors import PatchLibrary
from visits import MAPS, VISITS


def summarize(rows):
    """汇总各帧的接纳、拒绝与运行成本。"""
    result = dict(total=len(rows), states=dict(Counter(rows["state"])),
                  mean_candidates=float(rows["usable"].mean()), mean_selected=float(rows["count"].mean()))
    for k in ("applied", "early", "degenerate", "images", "unverified"):
        result[k] = int(rows[k].sum())
    result["image_frames"] = int((rows["images"] > 0).sum())
    for k in ("runtime_ms", "read_ms", "move_m", "turn_rad", "shared", "window"):
        result[k] = np.percentile(rows[k], [50, 95, 99, 100]).tolist()
    result["over_period"] = int((rows["runtime_ms"] > 100).sum())
    result["late_consumed"] = int((rows["available"] > rows["trigger"]).sum())
    return result


def replay(source, run, guard_root, name, visit, arm, out, budget=2304, stride=1,
           normal_mode="all", limit=None, initial=None, blackout=False, offset=None):
    """顺序回放指定复访趟次，将估计过程和评分隔离。"""
    if visit in name:
        raise ValueError("当前观测的访问段不得参与冻结地图建模")
    cv2.setNumThreads(1)
    start = perf_counter_ns()
    stream = RecordedStream(source, run, visit)
    policy = ARMS[arm]
    surface = FrozenSurface(source, run, name, original=arm=="mesh")
    guard = read_guard(guard_root)
    library = None
    if policy.photo != "none":
        library = PatchLibrary(surface, run/"models"/name, stream.intrinsics)
    if offset is not None:
        initial = perturb(stream.body[0], 1., *offset)
    system = CausalFeedback(surface, guard, policy, library, initial)
    load_ms = (perf_counter_ns()-start)/1.e6
    rows, states, camera = [], [], []
    n = len(stream.body) if limit is None else min(limit, len(stream.body))
    for i in range(n):
        start = perf_counter_ns()
        obs = stream.frame(i, budget if i % stride == 0 else 0)
        if blackout:
            from dataclasses import replace
            obs = replace(obs, image=None)
        read = perf_counter_ns()
        pose, decision = system.update(obs, normal_mode)
        states.append(pose)
        camera.append(pose @ obs.T_body_camera)
        rows.append(dict(stamp=obs.stamp_ns, available=obs.max_event, trigger=obs.event, **vars(decision),
                         read_ms=(read-start)/1.e6, runtime_ms=(perf_counter_ns()-start)/1.e6))
        if (i+1) % 1000 == 0:
            print(visit, arm, i+1, flush=True)
    extra = dict(visit=visit, map=name, revision=surface.revision, arm=arm, budget=budget, stride=stride,
                 normal_mode=normal_mode, startup_ms=load_ms, blackout=blackout,
                 initial=None if initial is None else initial.tolist())
    write_trace(out, visit, rows, states, camera, extra)


def write_trace(out, visit, rows, states, camera, extra):
    """保存同一索引下的帧决策、机体位姿、相机位姿与输入摘要。"""
    entries = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    trace = np.rec.fromarrays(list(entries.values()), names=list(entries))
    out.mkdir(parents=True, exist_ok=True)
    dest = out/(visit+".npz")
    np.savez_compressed(dest, poses=states, exposure=camera, trace=trace)
    report = summarize(trace)
    report.update(sha256=sha256_file(dest), **extra)
    atomic_write_json(out/(visit+".json"), report, indent=2)
    print(visit, extra["arm"], report["states"], report["runtime_ms"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "run", "guard_root"):
        parser.add_argument(field, type=Path)
    parser.add_argument("name", choices=MAPS)
    parser.add_argument("visit", choices=VISITS)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--budget", type=int, default=2304)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--normal-mode", choices=("all", "floor", "corridor"), default="all")
    parser.add_argument("--blackout", action="store_true")
    parser.add_argument("--offset", nargs=2, type=float, metavar=("METRES", "DEGREES"))
    replay(**vars(parser.parse_args()))
