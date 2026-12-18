"""按同核型和同母臂逐束比较，时段边界沿用已登记的外部短窗。"""
import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.localization_mapping.livo_research.effects import table_rows
from embodied_navigation.localization_mapping.livo_research.rollup import table
from embodied_navigation.localization_mapping.livo_research.validation import (
    load_view, paired_blocks, paired_changes,
)


def subset(data, zero, lo, hi):
    stamps = data["frames"][:, 0] - zero
    i, j = np.searchsorted(stamps, [lo, hi])
    first, last = data["offsets"][[i, j]]
    return dict(frames=data["frames"][i:j], offsets=data["offsets"][i:j+1]-first,
                **{k: data[k][first:last] for k in ("ids", "truth", "error")})


def leave_one_out(a, b, paired):
    """事后诊断每次拿掉连续十秒后，全分母命中及覆盖差的范围。"""
    blocks = list(paired_blocks(a, b, (10,)))
    if len(blocks) < 2:
        return {}
    values = {}
    for key in ("cover", "hit"):
        field = key + "_pp"
        full = paired[field] * paired["rays"]
        tests = [(full-r[field]*r["rays"])/(paired["rays"]-r["rays"]) for r in blocks]
        values[field+"_min"] = min(tests)
        values[field+"_max"] = max(tests)
    return values


def compare(folder):
    cpu = folder.parent.name
    seq = folder.name
    rows = {r["arm"]: r for r in table_rows(folder/"summary.csv")}
    for name, record in rows.items():
        if "-" not in name:
            continue
        policy, source = name.split("-")
        base = rows[source]
        for kind in ("depth", "avia"):
            before = load_view(folder/kind/(source+".npz"))
            after = load_view(folder/kind/(name+".npz"))
            zero = before["frames"][0, 0]
            for part, start, end in (("all", 0, np.inf), ("first", 50., 117.), ("second", 180., 230.)):
                if seq != "Corridor02" and part != "all":
                    continue
                a, b = (subset(x, zero, start, end) for x in (before, after))
                metrics = paired_changes(a, b)
                if part == "all":
                    metrics.update(leave_one_out(a, b, metrics))
                    for key, col in (("hit_pp", "hit"), ("cover_pp", "coverage")):
                        field = f"{kind}_{col}"
                        if abs(metrics[key] - 100*(float(record[field])-float(base[field]))) > 1e-7:
                            raise ValueError(f"aggregate mismatch {cpu} {name} {field}")
                yield dict(sequence=seq, cpu=cpu, parent=source, policy=policy, part=part, channel=kind,
                           parent_coverage=np.isfinite(a["error"]).mean(),
                           coverage=np.isfinite(b["error"]).mean(),
                           parent_hit=(a["error"] <= .1).mean(), hit=(b["error"] <= .1).mean(),
                           **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    result = [r for cpu in ("P", "E")
              for seq in ("Corridor02", "Dynamic01")
              if (a.root/"scores/delay-1"/cpu/seq/"summary.csv").is_file()
              for r in compare(a.root/"scores/delay-1"/cpu/seq)]
    table(a.output, result)


if __name__ == "__main__":
    main()
