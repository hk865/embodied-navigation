"""从原始灰度、相机姿态和冻结逐行结果生成图表。"""
from argparse import ArgumentParser
from pathlib import Path

from embodied_navigation.visualization.ghost_texture import coverage, explain

if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("joint", "geometry", "images", "output", "figures"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    coverage(args.output, args.figures)
    for name in ("Dynamic01", "Dynamic03"):
        explain(args.joint, args.images, args.geometry, args.output, args.figures, name)
    explain(args.joint, args.images, args.geometry, args.output, args.figures, "Dynamic01", ambiguous=True)
