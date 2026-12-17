"""从传感器留出和历史树快照统一复评，支持先行核验旧基线。"""
import argparse
from pathlib import Path

from counterfactual import RUN, TOPICS, compare, save
from independent import compare_real
from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.localization_mapping.probability_map import map_query as mq


def verify(runs, seq, selected):
    old = runs / "livo-plane-joint/20261217-paired/matrix" / seq
    rows = []
    for group, reference in (("O", "ref"), ("S", "S2")):
        for prefix in selected:
            d = runs / TOPICS[prefix] / RUN / group / "matrix" / seq
            checks = [(d/"ref", old/reference)]
            if prefix == "C" and "B" in selected:
                checks.append((d/"C1", runs/TOPICS["B"]/RUN/group/"matrix"/seq/"B1"))
            for actual, anchor in checks:
                for f in ("aft_mapped_to_init.tum", "post_vio_odometry.tum", "windows.csv",
                          "image_updates.csv", "planes.bin"):
                    first = sha256_file(actual/f)
                    second = sha256_file(anchor/f)
                    rows.append(dict(seq=seq, group=group, branch=prefix, arm=actual.name,
                                     reference=anchor.name, file=f, equal=int(first == second),
                                     sha256=first, ref_sha256=second))
                    if first != second and actual.name == "ref":
                        raise ValueError(f"旁观结果不同 {actual/f}")
    return rows


def review(runs, out, selected):
    render = mq.renderer(out/"render.so")
    render_id = mq.renderer(out/"render.so", True)
    extended = []
    panel, reports, slices, hashes = [], [], [], []
    for seq in ("Dynamic01", "Dynamic03"):
        hashes.extend(verify(runs, seq, selected))
        panel.extend(compare(runs, seq, selected, render))
        rows, details = compare_real(runs, seq, selected, render_id)
        extended.extend(compare_real(runs, seq, selected, render_id, mid=True)[0])
        reports.extend(rows)
        slices.extend(details)
    label = selected or "controls"
    if hashes:
        save(out/(label+"-checks.csv"), hashes)
    save(out/(label+"-panel.csv"), panel)
    save(out/(label+"-real.csv"), reports)
    save(out/(label+"-mid.csv"), extended)
    save(out/(label+"-slices.csv"), slices)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    cli.add_argument("--branches", default="DBC")
    arg = cli.parse_args()
    review(arg.runs, arg.runs/"livo-ghost-maintenance"/RUN, arg.branches)
