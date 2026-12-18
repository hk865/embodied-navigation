"""在每个同核同母臂组内比较相同传感器射线，拆开三种前端干预。"""
import argparse
from functools import lru_cache
from pathlib import Path

from embodied_navigation.localization_mapping.livo_research.effects import table_rows
from embodied_navigation.localization_mapping.livo_research.rollup import table
from embodied_navigation.localization_mapping.livo_research.validation import load_view, paired_changes
from channels import ACTIONS


def pairs(stage, base):
    if stage == "channels":
        for a, x in ACTIONS.items():
            for b, y in ACTIONS.items():
                if x == y:
                    continue
                j = [i for i in range(3) if x[i] != y[i]]
                if len(j) == 1 and x[j[0]] == "0":
                    yield "LVR"[j[0]], a, b
                elif a == "watch":
                    yield "combined", a, b
    elif stage == "local":
        for name in ("full", "camera"):
            yield "veto", name, name+"-either"
            yield "add", base, name+"-either"
    elif stage == "influence":
        for name in ("early", "late", "pulse", "lidar", "full"):
            yield "intervene", "watch", name
    elif stage == "line":
        yield "lineage", "generation", "anchors"
        yield "origin", "00O", "generation"
        yield "late", "anchors", "late"
        yield "footprint", "generation", "fit"
    else:
        for name in ("guarded", "temporal", "groups", "views", "retire"):
            yield "add", base, name
        yield "motion", "guarded", "temporal"
        yield "group", "views", "groups"


def comparisons(path):
    folder = path.parent
    group = folder.parents[2].name
    stage, base = group.split("-")
    methods = {r["arm"]: r for r in table_rows(path)}
    seq, cpu = folder.name, folder.parent.name
    key = "livo_end_position_mm" if seq == "Corridor02" else "livo_rmse_mm"
    for channel in (["laser"] if seq == "Hilti_Exp18" else ["depth", "avia"]):
        @lru_cache(maxsize=4)
        def measurements(name):
            return load_view(folder/channel/(name+".npz"))

        for kind, first, second in pairs(stage, base):
            if stage != "channels" and (first not in methods or second not in methods):
                continue
            a, b = methods[first], methods[second]
            x = paired_changes(measurements(first), measurements(second))
            for k in ("hit", "cover"):
                name = channel+("_coverage" if k == "cover" else "_hit")
                if abs(x[k+"_pp"]-100*(float(b[name])-float(a[name]))) > 1e-7:
                    raise ValueError(f"inconsistent aggregate {path} {name} {first} {second}")
            yield dict(stage=stage, base=base, cpu=cpu, sequence=seq, channel=channel, kind=kind,
                       first=first, second=second, measure=key, failure=bool(a["lost_s"] or b["lost_s"]),
                       before_pos_mm=a[key], after_pos_mm=b[key], delta_pos_mm=float(b[key])-float(a[key]), **x)
        measurements.cache_clear()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("stages", nargs="+", choices=("dev2", "reserve", "line", "channels", "local", "influence"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = []
    for stage in a.stages:
        for f in sorted(a.scores.glob(stage+"-*/delay-1/*/*/summary.csv")):
            result.extend(comparisons(f))
        print(stage, len(result), flush=True)
    table(a.output, result)


if __name__ == "__main__":
    main()
