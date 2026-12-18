"""对照完全忽略灰度、固定高纹理参考和完整光度复核三种处理。"""
from argparse import ArgumentParser
from pathlib import Path

from embodied_navigation.localization_mapping.ghost_texture.archive import SEQUENCES
from embodied_navigation.localization_mapping.ghost_texture.controls import controls

if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("joint", "geometry", "images", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    for name in SEQUENCES:
        report = controls(args.joint / "matrix" / name / "00O", args.geometry, args.images, args.output / name)
        print(name, report, flush=True)
