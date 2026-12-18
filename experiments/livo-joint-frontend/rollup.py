"""按异构核心的原生分块分别汇总，不拼接两个不同的数值轨迹。"""
import argparse
from pathlib import Path

from embodied_navigation.localization_mapping.livo_research.rollup import summarize_group, table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("sensors", type=Path)
    p.add_argument("sequences", nargs="+")
    p.add_argument("--cpu", choices=["P", "E"], nargs="+", default=["P","E"])
    p.add_argument("--gap", type=float, default=1.)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--table", type=Path)
    args = p.parse_args()
    all_rows = []
    for seq in args.sequences:
        stem = ("M3DGR_"+seq) if seq != "Hilti_Exp18" else seq
        sensor = args.sensors/stem
        gt = args.cache/stem if seq in ("Dynamic01", "Dynamic03") else sensor
        for cpu in args.cpu:
            rows = summarize_group(args.root, seq, cpu, gt, sensor, args.gap, args.partial)
            print(seq, cpu, len(rows), flush=True)
            all_rows.extend(rows)
    if args.table:
        table(args.table, all_rows)


if __name__ == "__main__":
    main()
