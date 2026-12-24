"""按前后端实测完成时刻，在每个 IMU 事件上把最新可用修正外推到采样时刻。"""

import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from clock_pairing import align_events, sample_times
from inertial_support import IMU_PERIOD_NS
from native_receipt import decode, validate
from render_clock import advance_imu, zero_end_speed_offset
from visits import VISITS


def solve_terminal(stamps, imu, dt, inc, anchors, corrected, fallback):
    """末姿态固定，位移减去比力回代项。最多五次已到达的修正共同给出当前位置与速度。"""
    end = anchors[-1]
    position = corrected[-1, :3, 3]
    if len(anchors) == 1:
        return position, fallback
    observed = corrected[:, :3, 3].copy()
    for row, start in enumerate(anchors[:-1]):
        observed[row] -= zero_end_speed_offset(corrected[-1, :3, :3], start, end, imu, stamps, dt, inc)
    elapsed = (stamps[anchors]-stamps[end])*1.e-9
    design = np.stack((np.ones_like(elapsed), elapsed), axis=1)
    origin, speed = np.linalg.lstsq(design, observed, rcond=None)[0]
    return origin, speed


def available_ticks(stamps, release, source, complete):
    """并行 IMU 监听器只读在当前释放时刻已经结束的校正。到达与物理时间分别检查。"""
    if (np.diff(complete) < 0).any() or (np.diff(release) < 0).any():
        raise ValueError("回放时刻倒退")
    return np.minimum(np.searchsorted(complete, release, side="right"),
                      np.searchsorted(source, stamps+IMU_PERIOD_NS//2, side="left"))-1


def predict(stamps, imu, release, source, complete, local, world, speed):
    """以物理步为单位复算。批量生成的增量只供对应时刻使用，当前修正更新时回算尚未发布的这一帧。"""
    base = sample_times(stamps, source)
    active = available_ticks(stamps, release, source, complete)
    start = np.searchsorted(active, 0)
    rows = active[start:]
    dt = np.diff(stamps, prepend=stamps[0])*1.e-9
    inc = Rotation.from_rotvec(imu[:, :3]*dt[:, None]).as_matrix()
    gaps = np.cumsum(abs(dt-IMU_PERIOD_NS*1.e-9) >= IMU_PERIOD_NS*.5e-9)
    out = {key: np.empty((len(rows), 3)) for key in ("native", "mapped", "linear", "joint", "fit")}
    spins = np.empty((len(rows), 3, 3))
    valid = np.empty(len(rows), bool)
    cost = np.empty(len(rows))
    prior = -1
    for j, row in enumerate(rows):
        begin = perf_counter_ns()
        t = j+start
        i = base[row]
        # 缺步以后继续报告最近已经完成的姿态，直到新的原生锚落在缺步以后的完整区间。
        valid[j] = i >= 0 and i <= t and gaps[i] == gaps[t]
        if not valid[j]:
            out["native"][j] = local[row, :3, 3]
            for key in ("mapped", "linear", "fit", "joint"):
                out[key][j] = world[row, :3, 3]
            spins[j] = world[row, :3, :3]
        else:
            if row != prior:
                first = row
                while first > max(0, row-4) and base[first-1] >= 0 and gaps[base[first-1]] == gaps[i]:
                    first -= 1
                pose, corrected = local[row].copy(), world[row].copy()
                velocity = speed[row].copy()
                rotated = corrected[:3, :3] @ pose[:3, :3].T @ velocity
                segment = slice(first, row+1)
                origin, slope = solve_terminal(stamps, imu, dt, inc, base[segment], world[segment], rotated)
                bias = origin-corrected[:3, 3]
                delta = slope-rotated
                mapped = rotated.copy()
                previous = i
            else:
                previous = t-1
            for k in range(previous+1, t+1):
                advance_imu(pose, velocity, imu[k, 3:], dt[k], inc[k])
                advance_imu(corrected, mapped, imu[k, 3:], dt[k], inc[k])
            interval = (stamps[t]-stamps[i])*1.e-9
            out["native"][j] = pose[:3, 3]
            out["linear"][j] = world[row, :3, 3]+rotated*interval
            out["mapped"][j] = corrected[:3, 3]
            out["fit"][j] = corrected[:3, 3]+delta*interval
            out["joint"][j] = out["fit"][j]+bias
            spins[j] = corrected[:3, :3]
        prior = row
        cost[j] = (perf_counter_ns()-begin)/1.e6
    return dict(stamp=stamps[start:], row=rows, valid=valid, spin=spins, cost_ms=cost, **out)


def replay(source, run, visit, scheme):
    """按实际完成时间释放校正，在逐个惯性采样时刻回放传播。"""
    root = run/"inside"/"pacing"/scheme/visit/"budget_fixed"
    info, table = validate(root)
    evidence = info["handoff"]
    traces, sensor = root/"world"/(visit+".npz"), source/VISITS[visit]/"sensors"/"imu.npz"
    timing = root/"arrival.npz"
    if sha256_file(traces) != evidence["sha256"] or sha256_file(timing) != evidence["pacing"]["file"]:
        raise ValueError("交接计时或位姿与本次收据不符")
    with np.load(traces) as data:
        world = data["poses"]
        np.testing.assert_array_equal(data["trace"]["trigger"], table[:, 1])
        np.testing.assert_array_equal(data["trace"]["stamp"], table[:, 0])
    with np.load(timing) as data:
        ns = data["events"]
    index = run/"streams"/visit/"arrivals.npz"
    with np.load(index) as events, np.load(sensor) as data:
        inertial = align_events(events, ns, scheme)
        stamps = data["stamp_ns"]
        np.testing.assert_array_equal(stamps, events["imu"][:, 0])
        imu = data["samples"]
    release = ns[inertial, 0]
    complete = ns[table[:, 1].astype(int)-1, 2]
    output = predict(stamps, imu, release, table[:, 0].astype(np.int64), complete,
                     decode(table), world, table[:, 16:19])
    dest = root/"prediction.npz"
    np.savez_compressed(dest, **output)
    stats = dict(visit=visit, scheme=scheme, states=info["sha256"], poses=evidence["sha256"],
                 imu=sha256_file(sensor), index=sha256_file(index), timing=evidence["pacing"]["file"],
                 sha256=sha256_file(dest), count=len(output["stamp"]), held=int(np.sum(~output["valid"])),
                 loop_ms=np.percentile(output["cost_ms"], [50, 95, 99, 100]).tolist())
    atomic_write_json(root/"prediction.json", stats, indent=2)
    print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("visit", choices=("B", "C", "D"))
    parser.add_argument("scheme", choices=("imu", "recorded"))
    replay(**vars(parser.parse_args()))
