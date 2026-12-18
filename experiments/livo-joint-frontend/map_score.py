"""按同一传感器留出输入验证多个前端八叉树快照。"""
import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.livo_research.map_query import (
    Depth, Laser, predict, renderer, summarize,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("arms", nargs="+", type=Path)
    p.add_argument("--gap", type=float, default=1.)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--laser", action="store_true")
    p.add_argument("--query", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    source = Laser(a.source) if a.laser else Depth(a.source, a.stride)
    render = renderer(a.library)
    paths = {}
    for d in a.arms:
        receipt = json.loads((d/"receipt.json").read_text())
        if not receipt["complete"] or d.name in paths:
            raise ValueError(d)
        dst = a.output/(d.name+".npz")
        predict(d, source, render, a.gap, dst, a.query)
        paths[d.name] = dst
    scores = summarize(paths)
    for k in paths:
        row = scores[k]
        print(k, *(round(x, 4) for x in (row["coverage"], row["hit"],
                                        row["native"]["median_mm"], row["common"]["median_mm"],
                                        row["common"]["p90_mm"])))
    (a.output/"scores.json").write_text(json.dumps(scores, indent=2)+"\n")


if __name__ == "__main__":
    main()
