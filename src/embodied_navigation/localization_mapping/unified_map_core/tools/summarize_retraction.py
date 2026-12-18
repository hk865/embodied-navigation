"""核验撤销实验完整性，分开汇总固定线性化算子与真实台账的历史覆盖。"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


def quantiles(values):
    """使用最近秩，窗外未做增量求解的负数哨兵不参与统计。"""
    data = sorted(v for v in values if v >= 0)
    return {f"p{p}": data[math.ceil(len(data) * p / 100) - 1] for p in (50, 95, 99)} if data else None


def coverage(source):
    """同编号同帧算一条记录，另按激光点数、图块数给出分项。"""
    with source.open(encoding="utf-8") as stream:
        all_rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    result = {"retirements": len({r["event"] for r in all_rows}), "surfaces": len({r["surface"] for r in all_rows})}
    for kind in ("frame_hits", "lidar", "patch"):
        rows = [r for r in all_rows if r["delay_frames"] >= 0 and r.get(kind, 1)]
        events = {r["event"] for r in rows}
        info = {
            "events": len(events),
            "count": sum(r.get(kind, 1) for r in rows),
            "seconds_per_frame_hit": quantiles(r["delay_ns"] / 1e9 for r in rows),
        }
        for delay in (6, 20, 50):
            covered = [r for r in rows if r["delay_frames"] <= delay]
            outside = {r["event"] for r in rows if r["delay_frames"] > delay}
            info[delay] = {
                "any": len({r["event"] for r in covered}),
                "all": len(events - outside),
                "count": sum(r.get(kind, 1) for r in covered),
            }
        result[kind] = info
    return result


def summarize(run):
    """固定五个种子和三个模态，计时重复与独立的观测场景分别统计。"""
    rows = []
    first = run / "delays-1.csv"
    delays = (0, 1, 3, 6, 7, 20, 50)
    expected = {(s, m, d, r) for s in (13, 37, 71, 101, 127) for m in (1, 2, 3)
                for d in delays for r in range(40)}
    for trial in (1, 2, 3):
        if (run / f"delays-{trial}.csv").read_bytes() != first.read_bytes():
            raise ValueError("台账重放结果不一致")
        with (run / f"bench-{trial}.csv").open(encoding="utf-8") as stream:
            records = list(csv.DictReader(stream))
        keys = {tuple(int(row[k]) for k in ("seed", "mode", "delay", "rep")) for row in records}
        if keys != expected or len(keys) != len(records):
            raise ValueError("撤销实验缺行或重复")
        for row in records:
            rows.append({k: float(v) for k, v in row.items() if k != "action"} | {"trial": trial})
    errors = ("H", "g", "gram", "reference_dx", "window_dx", "replay_dx", "dense_dx", "objective")
    result = {"trials": 3, "rows": len(rows), "max_errors": {k: max(r[k] for r in rows) for k in errors},
              "controlled": {}, "ledger": coverage(first)}
    for delay in delays:
        group = [r for r in rows if r["delay"] == delay]
        events = [r for r in group if r["trial"] == 1 and r["rep"] == 0]
        times = ("incremental_us", "rebuild_us", "replay_us")
        metric = ("keep_mm", "updated_mm", "oracle_mm", "replay_mm", "window_oracle_dx", "prior_g")
        info = {k: median(r[k] for r in events) for k in metric}
        info["by_mode"] = {
            name: {k: median(r[k] for r in events if r["mode"] == mode) for k in metric}
            for mode, name in ((1, "lidar"), (2, "patch"), (3, "both"))
        }
        info["times"] = {k: quantiles(r[k] for r in group) for k in times}
        info["trial_p95"] = {k: [quantiles(r[k] for r in group if r["trial"] == t)["p95"]
                                 for t in (1, 2, 3)] for k in times if info["times"][k]}
        if delay <= 6:
            info["paired_median_saved_us"] = median(r["rebuild_us"] - r["incremental_us"] for r in group)
        result["controlled"][delay] = info
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(summarize(parser.parse_args().run), indent=2, allow_nan=False))
