"""从已有工作树只读调用同一渲染器，计算虚拟移除面元后的留出预测。"""

import argparse
from pathlib import Path
import sys

from embodied_navigation.localization_mapping.temporal_ghost.diagnostics import expand
from embodied_navigation.localization_mapping.temporal_ghost.heldout import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("joint_tree", type=Path, help="联合研究工作树")
    parser.add_argument("joint_run", type=Path, help="联合研究运行目录")
    parser.add_argument("sensors", type=Path, help="独立传感器证据运行目录")
    parser.add_argument("output", type=Path, help="已发布判定的几何研究运行目录")
    parser.add_argument("sequence", choices=["Dynamic01", "Dynamic03", "Corridor02", "Hilti_Exp18"])
    parser.add_argument("--additional", action="store_true", help="另算背景见证和扩大锚点范围")
    args = parser.parse_args()
    sys.path.insert(0, str(args.joint_tree / "src/embodied_navigation/localization_mapping"))
    from livo_research import map_query

    name = args.sequence
    if args.additional:
        expand(map_query, args.joint_run, args.output, name)
    if name == "Hilti_Exp18":
        channels = dict(laser=args.sensors / name / "heldout.npz")
    else:
        channels = dict(depth=args.joint_run / "depth" / (name + ".npz"),
                        avia=args.sensors / ("M3DGR_" + name) / "avia.npz")
    for channel, source in channels.items():
        stats = predict(map_query, args.joint_run, name, channel, source, args.output, args.additional)
        print(name, channel, [(gap, data["views"]) for gap, data in stats.items()], flush=True)


if __name__ == "__main__":
    main()
