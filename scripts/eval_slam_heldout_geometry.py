"""在冻结后端四组结果上评测未参与后端建图的扫描。"""

import argparse
from pathlib import Path

from embodied_navigation.localization_mapping.backend.heldout_geometry import sample_scans, score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sample", type=Path)
    group.add_argument("--alignment", choices=("initial", "umeyama"))
    parser.add_argument("--uniform", action="store_true")
    args = parser.parse_args()
    if args.sample is not None:
        sample_scans(args.source, args.sample, args.run / "held.npz")
    else:
        score(args.source, args.run, args.alignment, uniform=args.uniform)


if __name__ == "__main__":
    main()
