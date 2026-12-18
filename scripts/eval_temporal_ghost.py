"""固定激光轨迹下离线比较历史面元的多视角反证、运动拟合和公共漂移解释。"""

import argparse
from pathlib import Path

from embodied_navigation.localization_mapping.temporal_ghost.replay import replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path, help="已有联合研究的 matrix 目录")
    parser.add_argument("output", type=Path, help="数据卷本次运行目录")
    parser.add_argument("sequence", choices=["Dynamic01", "Dynamic03", "Corridor02", "Hilti_Exp18"])
    parser.add_argument("--sample", action="store_true", help="仅输出九帧接口联测子集")
    args = parser.parse_args()
    replay(args.matrix / args.sequence / "00O", args.output, args.sample)


if __name__ == "__main__":
    main()
