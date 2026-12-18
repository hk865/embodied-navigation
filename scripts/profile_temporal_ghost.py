"""比较精确版本长时回看和固定阈值缓存，分别运行以便绑定核型。"""

import argparse
from pathlib import Path

from embodied_navigation.localization_mapping.temporal_ghost.long_history import extended
from embodied_navigation.localization_mapping.temporal_ghost.profile import compare_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=["long", "performance", "efficiency"])
    args = parser.parse_args()
    if args.mode == "long":
        for name in ("Dynamic01", "Dynamic03"):
            result = extended(args.matrix, args.output, name)
            print(name, {k: v for k, v in result.items() if k != "snapshots"})
    else:
        compare_cache(args.matrix, args.output, args.mode)


if __name__ == "__main__":
    main()
