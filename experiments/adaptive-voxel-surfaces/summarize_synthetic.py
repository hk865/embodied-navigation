"""核对单体素实验覆盖率并按图像、场景、间距、支持数和测距噪声分别汇总。"""
import argparse
import csv
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import sys


def expected_rows(start):
    scenes = [("edge", 0, 0), ("slope", 0, 0), ("outliers", 0, 0), ("corner", 0, 32)]
    scenes.extend(product(["step"], (4, 6, 8, 12, 18), (32, 8, 4)))
    return {
        (*scene, sigma, appearance, seed, arm)
        for scene, sigma, appearance, seed, arm in product(
            scenes, (3, 10), ("stable", "flat", "inverted"),
            range(start, start + 30), ("fixed", "lidar", "joint")
        )
    }


def groups(row):
    yield row["scene"]
    if row["scene"] == "step":
        yield f"step_gap_{row['gap_cm']}"
        yield f"step_minor_{row['minority']}"
        yield f"step_gap_{row['gap_cm']}_sigma_{row['sigma_mm']}"


def summarize(path, start):
    remaining = expected_rows(start)
    totals = defaultdict(Counter)
    with path.open(newline="") as stream:
        for rec in csv.DictReader(stream):
            r = {k: v if k in {"scene", "arm", "appearance"} else int(v)
                 for k, v in rec.items()}
            key = tuple(r[k] for k in ("scene", "gap_cm", "minority", "sigma_mm",
                                      "appearance", "seed", "arm"))
            if key not in remaining:
                raise ValueError(f"重复或意外样本 {key}")
            remaining.remove(key)
            values = {k: r[k] for k in (
                "exact", "merged_pairs", "cross_pairs", "split_pairs", "same_pairs",
                "missing", "missing_minor", "duplicates", "clutter_retained",
                "geometry_splits", "texture_splits", "deferred")}
            values.update(n=1, wrong_split=int(r["parts"] > 1 and not r["exact"]),
                          mixed=int(r["mixed_parts"] > 0))
            for label in groups(r):
                totals[r["arm"], r["appearance"], label].update(values)
    if remaining:
        raise ValueError(f"缺少 {len(remaining)} 条样本")
    for (arm, appearance, label), c in sorted(totals.items()):
        yield dict(arm=arm, appearance=appearance, group=label, **c,
                   merged_pct=percent(c["merged_pairs"], c["cross_pairs"]),
                   split_pct=percent(c["split_pairs"], c["same_pairs"]))


def percent(count, total):
    return f"{100 * count / total:.3f}" if total else ""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("start", type=int)
    args = parser.parse_args()
    records = list(summarize(args.data, args.start))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
