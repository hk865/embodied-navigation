"""汇总历史三帧投票，按场景、传感器运动及种子区分分母。"""

from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys


def summarize(path: Path) -> list[dict]:
    """分开统计激光候选和纹理失配；当前观测聚合一次，历史票另记。"""
    optical = path.stem == "texture"
    positive, negative = ("mismatch", "supported") if optical else ("dynamic", "admitted")
    votes = ("matched", "rejected", "missing") if optical else ("hit", "free", "occluded", "missing")
    totals = defaultdict(Counter)
    first = {}
    frames = defaultdict(set)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            values = Counter({k: int(row[k]) for k in ("n", positive, negative, "unknown", *votes)})
            n = values["n"]
            if sum(values[k] for k in votes) != 3*n or sum(
                    values[k] for k in (positive, negative, "unknown")) != n:
                raise ValueError("分母校验失败")
            run = (row["scenario"], row["part"], row["sensor_moves"], row["seed"])
            event = (*run, row["time"])
            if row["arm"] in frames[event]:
                raise ValueError("同一臂重复计数")
            frames[event].add(row["arm"])
            for group in (run, (*run[:3], "all"), (*run[:2], "all", "all")):
                key = (*group, row["arm"])
                totals[key].update(values)
                totals[key]["frames"] += 1
            # 合成物体单帧至少十分之一的可见点被检出，才计一次起动信号。
            key = (*run, row["arm"])
            if row["part"] == "board" and n and 10*values[positive] >= n:
                first.setdefault(key, int(row["time"]))
    arms = {"near", "half", "one", "two", "five", "mixed"}
    if not frames or any(value != arms for value in frames.values()):
        raise ValueError("六组配对不完整")
    result = []
    for key, values in totals.items():
        n = values["n"]
        result.append(dict(
            zip(("scenario", "part", "sensor_moves", "seed", "arm"), key),
            frames=values["frames"], n=n, metric=positive,
            positive_pct=round(100*values[positive]/n, 4),
            supported_pct=round(100*values[negative]/n, 4),
            unknown_pct=round(100*values["unknown"]/n, 4),
            evidence_pct=round(100-100*values["missing"]/(3*n), 4),
            first_10pct_ms=first.get(key, ""),
        ))
    return result


def phase_sensitivity(base: Path) -> list[dict]:
    """逐帧对齐固定中点和五组相位。保留每组百分比，均值和极差按配对臂单列。"""
    result = []
    for dataset in ("D01", "D03"):
        paired = {}
        for seed in (0, 11, 12, 13, 14, 15):
            path = base / str(seed) / f"{dataset}.csv"
            with path.open() as f:
                keys = [(r["time"], r["arm"], r["n"]) for r in csv.DictReader(f)]
            if not seed:
                baseline = keys
            elif keys != baseline:
                raise ValueError("种子间时间、实验臂或样本数不一致")
            paired[seed] = {r["arm"]: r for r in summarize(path)
                            if r["scenario"] == dataset and r["seed"] == str(seed)}
            if len(paired[seed]) != 6:
                raise ValueError("场景、种子或实验臂不符")
        for arm, midpoint in paired[0].items():
            for metric in ("supported_pct", "positive_pct", "unknown_pct", "evidence_pct"):
                values = {f"seed_{s}": r[arm][metric] for s, r in paired.items() if s}
                avg = sum(values.values())/len(values)
                result.append(dict(scenario=dataset, arm=arm, metric=metric, n=midpoint["n"],
                                   midpoint=midpoint[metric], **values, mean_pct=round(avg, 5),
                                   delta_pp=round(avg-midpoint[metric], 5),
                                   range_pp=round(max(values.values())-min(values.values()), 5)))
    return result


if __name__ == "__main__":
    base = Path(sys.argv[1])
    if sys.argv[2:] == ["--phase"]:
        rows = phase_sensitivity(base)
        output = "sensitivity.csv"
    else:
        rows = [r for d in ("synthetic", "texture", "D01", "D03") for r in summarize(base / f"{d}.csv")]
        output = "summary.csv"
    with (base / output).open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
