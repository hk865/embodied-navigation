"""检查 Hilti 原始逐点时差及光流和参考运动的一致性。"""

import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.backend.hilti_timing import audit_timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bag", "cache", "calibration", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    report = audit_timing(**vars(args))
    (args.output / "timing.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["intervals"]["0-110"]))


if __name__ == "__main__":
    main()
