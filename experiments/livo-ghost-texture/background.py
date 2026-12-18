"""评估背景的纹理区分度和局部约束方向，不更改冻结判断。"""
from argparse import ArgumentParser
from pathlib import Path

from embodied_navigation.localization_mapping.ghost_texture.archive import SEQUENCES
from embodied_navigation.localization_mapping.ghost_texture.background import analyze

if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("joint", "geometry", "images", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    for name in SEQUENCES:
        result = analyze(args.joint / "matrix" / name / "00O", args.images, args.geometry, args.output / name)
        print(name, result["strict"], flush=True)
