#!/usr/bin/env python3
"""封存后按同一物理步复原旁观镜头、前视彩深、激光和私有评分。"""

import argparse
import math
from pathlib import Path

from embodied_navigation.visualization.living_video import render_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="已封存且完成私有评分的本次原生采集目录")
    parser.add_argument("--isaac-root", type=Path, required=True, help="同一原生渲染器的安装目录")
    parser.add_argument("--score", type=Path, help="本次私有评分目录，默认读取 private/score")
    parser.add_argument("--start", type=float, default=0., help="首帧下界，含该时刻，单位为仿真秒")
    parser.add_argument("--end", type=float, help="末帧上界，不含该时刻，单位为仿真秒")
    args = parser.parse_args()
    if not math.isfinite(args.start) or args.start < 0 or (
            args.end is not None and (not math.isfinite(args.end) or args.end <= args.start)):
        parser.error("时间窗须为非负有限数且终点晚于起点")
    folder = render_video(args.run, args.isaac_root, args.start, args.end, args.score)
    print(folder / "review.mp4")


if __name__ == "__main__":
    main()
