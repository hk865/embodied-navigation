"""复算每帧观测覆盖和已知运动标签的独立算子评测。"""
from pathlib import Path
from collections import defaultdict
import csv
import json
import sys

import numpy as np


def record(lines, truth, votes, start, end):
    lo = sum(int(row["queries"]) for row in lines[:start])
    hi = sum(int(row["queries"]) for row in lines[:end])
    labels = truth[lo:hi]
    stable = votes[lo:hi, 3].astype(bool)
    dynamic = votes[lo:hi, 4].astype(bool)
    if np.any(stable & dynamic):
        raise AssertionError("overlapping decisions")

    def percent(decision, population):
        if population.any():
            return float(100 * decision[population].mean())

    moving = labels == 1
    return dict(n=len(labels), motion=int(moving.sum()), pillar=int((labels == 2).sum()),
                hits=int((dynamic & moving).sum()), removed=int(dynamic.sum()),
                static_hits=int((stable & ~moving).sum()),
                motion_anchors=int((stable & moving).sum()),
                rejected_pillar=int((dynamic & (labels == 2)).sum()),
                recall=percent(dynamic, moving), false_positive=percent(dynamic, ~moving),
                precision=percent(moving, dynamic), stable_rate=percent(stable, ~moving),
                anchor_leak=percent(stable, moving), special=percent(dynamic, labels == 2))


def real(csvpath, start):
    d = np.genfromtxt(csvpath, delimiter=",", names=True)
    d = d[d["frame"] >= start]
    results = {k: np.percentile(d[k], [50,95,99]).tolist()
               for k in ("first_ms", "second_ms", "commit_ms", "total_ms")}
    for k in ("stable", "dynamic", "occluded"):
        results[k] = 100 * d[k].sum() / d["queries"].sum()
    return results


def summarize(root):
    report = {}
    for arm in ("base", "sided", "long", "combined"):
        run = root / arm
        cohorts = defaultdict(list)
        for src in sorted((root / "synthetic").glob("*.labels")):
            key = src.stem
            case, seed, jitter = key.split("_")
            with (run / f"{key}.csv").open() as f:
                lines = list(csv.DictReader(f))
            truth = np.fromfile(src, np.uint8)
            votes = np.fromfile(run / f"{key}.votes", np.uint8).reshape(-1, 5)
            if len(lines) != 40 or len(truth) != len(votes) or sum(int(row["queries"]) for row in lines) != len(votes):
                raise ValueError(key)
            for name, start, end in (("all", 12, 40), ("middle", 12, 30), ("late", 30, 40)):
                stats = record(lines, truth, votes, start, end)
                cohorts[f"{case}_{jitter}_{name}"].append(dict(seed=seed, **stats))
        results = {}
        for name, values in cohorts.items():
            if len(values) != 3:
                raise ValueError(name)
            avg = {}
            for key in ("recall", "false_positive", "precision", "stable_rate", "anchor_leak", "special"):
                samples = [v[key] for v in values if v[key] is not None]
                if samples:
                    avg[key] = float(np.mean(samples))
            results[name] = dict(trials=values, avg=avg)
        report[arm] = dict(cases=results, real=real(run/"real.csv", 30))
    report["threads"] = {str(t): real(root / f"real{t}.csv", 12) for t in (1, 3)}
    (root / "stats.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
