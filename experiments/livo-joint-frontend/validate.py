"""补充检查固定口径的机体系相对运动和留出射线的分时段差值。"""
import argparse
import json
from pathlib import Path

import numpy as np
from embodied_navigation.localization_mapping.livo_research.rollup import digest, table
from embodied_navigation.localization_mapping.livo_research.validation import (
    load_view, paired_blocks, relative,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "sensors", "mount", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("scores", nargs="+", type=Path, help="每组已完成汇总的 delay-1 目录")
    p.add_argument("--sequences", nargs="+")
    args = p.parse_args()
    cfg = json.loads(args.mount.read_text())
    subjects = {"Dynamic01": args.cache/"M3DGR_Dynamic01"/"gt.tum",
                "Hilti_Exp18": args.sensors/"Hilti_Exp18"/"gt.tum"}
    if digest(subjects["Dynamic01"]) != cfg["evaluation_truth_sha256"]:
        raise ValueError("different tracking reference")
    mount = np.array(cfg["T_sensor_body"])
    if mount[:3, 3].any():
        raise ValueError("only rotation was registered")
    result, blocks = [], []
    for root in args.scores:
        for folder in sorted(root.glob("*/*/summary.csv")):
            folder = folder.parent
            seq = folder.name
            if args.sequences and seq not in args.sequences:
                continue
            d = json.loads((folder/"pose.json").read_text())
            labels = dict(experiment=root.parent.name, sequence=seq, cpu=folder.parent.name)
            if seq in subjects:
                truth = np.loadtxt(subjects[seq])
                rotation = mount[:3, :3] if seq == "Dynamic01" else np.eye(3)
                for name, src in d["groups"].items():
                    tr = np.loadtxt(args.root/src/"post_vio_odometry.tum")
                    for row in relative(tr, truth, rotation):
                        result.append(dict(**labels, arm=name, **row))
            for channel in ("depth", "avia", "laser"):
                view = folder/channel
                if not (view/"00O.npz").is_file():
                    continue
                base = load_view(view/"00O.npz")
                for name in d["groups"]:
                    if name == "00O" or not (view/(name+".npz")).is_file():
                        continue
                    for item in paired_blocks(base, load_view(view/(name+".npz"))):
                        blocks.append(dict(**labels, channel=channel, arm=name, **item))
            print(*labels.values(), len(result), len(blocks), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if result:
        table(args.output/"relative.csv", result)
    if blocks:
        table(args.output/"blocks.csv", blocks)


if __name__ == "__main__":
    main()
