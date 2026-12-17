"""用未送入前端的相机帧对检查 Corridor02 前进方向冲突。"""

import argparse
from pathlib import Path

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.localization_mapping.probability_map.corridor_motion import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("arms", nargs="+", help="组名=回放目录")
    args = parser.parse_args()
    groups = {}
    for item in args.arms:
        key, _, folder = item.partition("=")
        if not key or not folder or key in groups:
            parser.error(f"无效分组 {item}")
        groups[key] = Path(folder)
    result = compare(args.reference, groups)
    atomic_write_json(args.output, result, indent=2, ensure_ascii=False, allow_nan=False)
    for key, streams in result["groups"].items():
        for name, row in streams.items():
            print(key, name, row["valid"], row["reverse"], row["both"], round(row["front_m"], 3))


if __name__ == "__main__":
    main()
