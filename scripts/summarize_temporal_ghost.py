"""统计未来证据、版本持续时长及合成反例。"""

import argparse
from pathlib import Path

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.localization_mapping.temporal_ghost.evaluation import summarize, view_sensitivity
from embodied_navigation.localization_mapping.temporal_ghost.synthetic import trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--figures", action="store_true", help="额外生成几何与覆盖代价图")
    args = parser.parse_args()
    atomic_write_json(args.output / "synthetic.json", trials(), allow_nan=False, indent=2)
    for seq in ("Dynamic01", "Dynamic03", "Corridor02", "Hilti_Exp18"):
        summary = summarize(args.matrix, args.output, seq)
        arms = summary["arms"]
        print(seq, summary["snapshots"], *(arms[k]["n"] for k in ("all", "d", "e", "f", "g", "i")))
    view_sensitivity(args.output)
    if args.figures:
        from embodied_navigation.localization_mapping.temporal_ghost.figures import figures
        figures(args.matrix, args.output)


if __name__ == "__main__":
    main()
