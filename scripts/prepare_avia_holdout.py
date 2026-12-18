"""另存 Avia 测距，按传感器标定建立与 MID-360 的关联。"""

import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.backend.avia_reference import extract_avia


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sequence", nargs="+")
    args = parser.parse_args()
    for name in args.sequence:
        report = extract_avia(args.raw / (name + ".bag"), args.raw / "calibration.md", args.output / ("M3DGR_" + name))
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
