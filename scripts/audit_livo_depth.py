"""按预登记的同一扫对照方法检查两路测距和 RGB-D。"""

import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.backend.depth_reference import audit_projection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for name in ("Dynamic01", "Dynamic03", "Corridor02"):
        result = audit_projection(args.raw / (name + ".bag"), args.raw / "calibration.md")
        path = args.output / (name + "-projection.json")
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(path.name, flush=True)


if __name__ == "__main__":
    main()
