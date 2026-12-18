"""固定米制阈值下的增量投票原型，只复用同一观测与同一面元版本。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from time import perf_counter

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json
from .recording import Recording
from .visibility import intersect


def _fixed(scan, planes, versions, old):
    if old is None or not len(old[0]):
        return intersect(scan, planes)[0], 0
    previous, prior = old
    ids = previous.searchsorted(versions)
    ids[ids == len(previous)] = 0
    hits = previous[ids] == versions
    result = prior[ids].copy()
    if not hits.all():
        result[~hits] = intersect(scan, planes[~hits])[0]
    return result, int(hits.sum())


def benchmark(record, cached, workers, start, stop):
    """每帧独立调度扫描，归并后才发布下一版缓存。"""
    snapshots = []
    latencies = []
    reused = peak = 0
    cache = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for frame in range(start, stop):
            stamp, _, _, raw, planes = record.snapshot(frame)
            scans = record.window(stamp - 6)
            # 在两种方法中都预热同一方向索引，避免把建树代价误当成投票加速。
            for scan in scans:
                _ = scan.index
            begin = perf_counter()
            versions = raw.view("V48").ravel()
            if cached:
                order = versions.argsort()
                current = versions[order]
            jobs = [pool.submit(_fixed, s, planes, versions, cache.get(s.stamp)) for s in scans]
            results = [job.result() for job in jobs]
            if cached:
                cache = {s.stamp: (current, row[0][order]) for s, row in zip(scans, results)}
                peak = max(peak, current.nbytes + sum(x.nbytes for _, x in cache.values()))
            snapshots.append(np.column_stack([row[0] for row in results]))
            reused += sum(row[1] for row in results)
            latencies.append(perf_counter() - begin)
    return np.vstack(snapshots), dict(
        workers=workers, cached=cached, reuse=reused, cache_bytes=peak, frames=stop-start,
        pairs=sum(x.size for x in snapshots), total_s=sum(latencies),
        latency_ms=np.percentile(np.array(latencies) * 1000, [50, 95]).tolist(),
    )


def compare_cache(matrix, output, label):
    """以每一票完全相同为前提比较三个重复区组，不把不同核型混算。"""
    record = Recording(matrix / "Dynamic01" / "00O")
    rows = []
    baseline = None
    for block in range(3):
        cases = [(False, 1), (True, 1), (False, 2), (True, 2)]
        for cached, workers in cases[block:] + cases[:block]:
            actual, stats = benchmark(record, cached, workers, 40, 60)
            if baseline is None:
                baseline = actual
            if not np.array_equal(baseline, actual):
                raise ValueError("incremental vote mismatch")
            rows.append(dict(block=block, **stats))
    publish = dict(cpu=sorted(os.sched_getaffinity(0)), all_equal=True, rows=rows,
                   votes_sha256=hashlib.sha256(baseline.tobytes()).hexdigest())
    atomic_write_json(output / f"cache-{label}.json", publish, allow_nan=False, indent=2)
    return publish
