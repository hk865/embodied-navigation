"""按照联合前端的定位协议对同输入各臂评分，输出首发、视觉后和参考覆盖。"""

import argparse
import json
from pathlib import Path

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.localization_mapping.probability_map.trajectory_score import SEQUENCES, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", choices=SEQUENCES)
    parser.add_argument("sensors", type=Path, help="含 gt.tum、控制点或 endpoint.json 的序列参考目录")
    parser.add_argument("out", help="JSON 输出路径，使用 - 仅输出到标准输出")
    parser.add_argument("groups", nargs="+", help="各组以 名称=回放目录 给出")
    args = parser.parse_args()
    dirs = {}
    for item in args.groups:
        name, _, path = item.partition("=")
        if not name or not path or name in dirs:
            parser.error(f"组名、路径缺失或重复 {item}")
        dirs[name] = Path(path)
    result = score(args.sequence, dirs, args.sensors)
    if args.out == "-":
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out, result, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
