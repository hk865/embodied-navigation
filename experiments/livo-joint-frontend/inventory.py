"""对当前批次的全部串行和原生回放作收据与输入核验。"""
import argparse
from pathlib import Path

from embodied_navigation.localization_mapping.livo_research.receipts import receipts, summary
from embodied_navigation.localization_mapping.livo_research.rollup import table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--hash-maps", action="store_true")
    args = p.parse_args()
    rows = []
    for file in receipts(args.root):
        try:
            rows.append(summary(args.root, file, args.hash_maps))
        except Exception as exc:
            raise RuntimeError(file) from exc
    table(args.output, rows)
    for kind in (False, True):
        group = [x for x in rows if x["ros"] == kind]
        full = [x for x in group if not x["partial"] and x["complete"]]
        failed = [x for x in group if not x["complete"]]
        print("ROS" if kind else "MCAP", len(group), len(full), len(failed))


if __name__ == "__main__":
    main()
