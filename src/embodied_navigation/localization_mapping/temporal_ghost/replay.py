"""因果识别、独立未来检验与逐行证据导出。"""

from __future__ import annotations

import os
import resource
from time import perf_counter

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json
from .alignment import refit, verify
from .components import compare
from .recording import Recording
from .visibility import HIT, measure, radius


def _evidence(keys, ledger):
    return dict(**keys, votes=ledger.votes, times=np.broadcast_to(ledger.times, ledger.votes.shape))


def decide(planes, stamp, origin, history, local):
    """只消费迄今为止的观测。主算法计时不含写盘和未来检验。"""
    start = perf_counter()
    fixed, ledger = measure(history, planes, stamp)
    t_rays = perf_counter()
    decisions, fits = compare(planes, ledger)
    t_graph = perf_counter()
    fitted = refit(planes[:, :3], local)
    correction, stats = verify(planes, ledger, decisions["g"], fitted, origin)
    t_pose = perf_counter()
    timings = dict(rays=t_rays - start, graph=t_graph - t_rays,
                   local_pose=t_pose - t_graph, total=t_pose - start)
    decisions.update(correction)
    decisions.update(
        fixed=fixed.test()[0], first_hit=ledger.first_hit, last_hit=ledger.last_hit,
        first_free=ledger.first_free, last_free=ledger.last_free,
        hit_count=(ledger.votes == HIT).sum(axis=1),
        volume=(2 * planes[:, 9]) ** 3, area=np.pi * radius(planes) ** 2,
        stamp=np.full(len(planes), stamp),
    )
    return decisions, ledger, stats, fits, timings


def evaluate(record, frame, audit=False):
    """评分在判定结束后开始，标识和时间箱供纹理组按键核对。"""
    stamp, origin, rows, raw, planes = record.snapshot(frame)
    keys = dict(frame=np.full(len(rows), frame, dtype="i4"), row=rows.astype("i4"))
    scans = record.window(stamp - 6)
    data, ledger, pose, fits, timings = decide(
        planes, stamp, origin, scans, record.local_points(stamp),
    )
    history = _evidence(keys, ledger)
    timing = perf_counter()
    future, _ = measure(record.window(stamp), planes, stamp, historical=False)
    scores = _evidence(keys, future)
    timings["future"] = perf_counter() - timing
    stats = dict(frame=int(frame), stamp=float(stamp), n=len(rows), pose=pose,
                 fits=fits, timings=timings, audit=None)
    if audit:
        # 加密方向邻居的诊断只旁读，不回写算法选择。
        _, extra = measure(scans, planes, stamp, neighbors=32)
        wider = extra.test()[0]
        stats["audit"] = dict(changed=int((ledger.votes != extra.votes).sum()),
                              n=int(ledger.votes.size), selected=int(wider.sum()),
                              overlap=int((wider & data["d"]).sum()),
                              original=int(data["d"].sum()))
    versions = raw.view("V48").ravel()
    leaves = np.ascontiguousarray(raw[:, 6:10]).view("V16").ravel()
    outputs = dict(
        decisions=dict(**keys, **data, version=versions, leaf=leaves),
        history=history, scores=scores,
    )
    return outputs, stats


def publish(path, arrays):
    """发布整份文件，读取者只会打开完整的压缩包。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial.npz")
    np.savez_compressed(temp, **arrays)
    os.replace(temp, path)


def replay(folder, output, sample=False):
    """可先选九帧联测，扩至三十三帧时仍按相同时间窗和相同阈值计算。"""
    start = perf_counter()
    record = Recording(folder)
    name = folder.parent.name
    frames = record.selection[::4] if sample else record.selection
    results, rows = [], []
    for frame in frames:
        arrays, stats = evaluate(record, frame, frame in record.selection[::8])
        results.append(arrays)
        rows.append(stats)
        numbers = [int(arrays["decisions"][k].sum()) for k in "defgi"]
        print(name, frame, stats["n"], *numbers, flush=True)
    for key in ("history", "scores", "decisions"):
        combined = {field: np.concatenate([r[key][field] for r in results])
                    for field in results[0][key]}
        publish(output / key / (name + ".npz"), combined)
    run = dict(
        frames=rows, elapsed_s=perf_counter() - start,
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        cpu=sorted(os.sched_getaffinity(0)), unstable=record.unstable,
        max_speed=float(record.speed.max()), origin_offset=record.translation.tolist(),
        scans=len(record.updates.times), snapshots=len(record.planes.times),
        cache=record.scan.cache_info()._asdict(),
    )
    atomic_write_json(output / (name + ".json"), run, allow_nan=False, indent=2)
    return run
