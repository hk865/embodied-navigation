"""对有共同输入、时间、发布记录的各组汇总独立定位与有效观测。"""
import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.livo_research.trajectory import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence")
    parser.add_argument("sensors", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("groups", nargs="+", help="每组提供名称=目录")
    args = parser.parse_args()
    dirs = {}
    for item in args.groups:
        name, path = item.split("=", 1)
        if name in dirs:
            raise ValueError(name)
        dirs[name] = Path(path)
    result = score(args.sequence, dirs, args.sensors)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False)+"\n")
    v = "post_vio_odometry"
    for arm, diag in result["diag"].items():
        row = result[v][arm]["common"] if v in result else result[v+"_anchors"][arm]["T_Cend_Cstart"]
        print(arm, diag["n"], diag["applied"], str(diag["first_jump_at_s"])[:5],
              *(round(x, 3) for x in row.values()))


if __name__ == "__main__":
    main()
