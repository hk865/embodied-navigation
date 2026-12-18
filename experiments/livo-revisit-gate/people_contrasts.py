"""汇总完整 2×2×3 共同采样时刻，不把相关点数作为独立试验数。"""
import csv
import json
from pathlib import Path
import sys

from people_score import table


METRICS = ("human_matched_pct", "human_inserted_pct", "outside_matched_pct",
           "outside_inserted_pct", "human_in_matches_pct")
PREFIX = ("00", "10", "01", "11")
ARMS = tuple(k+v for v in "OGW" for k in PREFIX)


def common(folder):
    receipt = json.loads((folder / "receipt.json").read_text())
    if not receipt["complete"] or set(receipt["arms"]) != set(ARMS):
        raise ValueError(folder)
    with (folder/"summary.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["span"] == "common" and r["label"] == "main"]
    if len(rows) != len(ARMS) or any(int(r["frames"]) != len(receipt["common"]) for r in rows):
        raise ValueError("coverage")
    return {r["arm"]: r for r in rows}


def contrasts(dataset, rows):
    for key in METRICS:
        values = {arm: float(row[key]) for arm, row in rows.items()}
        for v in "OGW":
            a, b, c, d = (values[k+v] for k in PREFIX)
            for factor, delta in (("support", (b-a+d-c)/2), ("dynamic", (c-a+d-b)/2),
                                  ("interaction", d-c-b+a)):
                yield dict(dataset=dataset, metric=key, factor=factor, fixed=v, delta_pp=delta)
        for k in PREFIX:
            yield dict(dataset=dataset, metric=key, factor="weak_minus_grid", fixed=k,
                       delta_pp=values[k+"W"]-values[k+"G"])


def format_cell(row):
    counts = " / ".join(row[name] for name in ("human", "human_matched", "human_inserted", "human_rejected"))
    if row["arm"][:2] == "00":
        return counts+"（未启用）"
    return counts + "（{:.2f}% / {:.2f}%）".format(float(row["human_dynamic_pct"]),
                                               float(row["outside_dynamic_pct"]))


def combine(root):
    groups = {name: common(root/("matrix-"+name)) for name in ("Dynamic01", "Dynamic03")}
    table(root/"contrasts.csv", [r for seq, rows in groups.items() for r in contrasts(seq, rows)])
    table(root/"groups.csv", [dict(dataset=seq, **row) for seq, rows in groups.items() for row in rows.values()])
    print("|组别|Dynamic01|Dynamic03|")
    print("|---|---|---|")
    for arm in ARMS:
        print("|"+arm+"|"+"|".join(format_cell(values[arm]) for values in groups.values())+"|")


if __name__ == "__main__":
    combine(Path(sys.argv[1]))
