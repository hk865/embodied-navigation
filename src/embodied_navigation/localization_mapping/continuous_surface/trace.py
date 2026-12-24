"""汇总发布器的只读轨迹和延迟，记录输入与输出的对应关系。"""

from collections import Counter

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file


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
