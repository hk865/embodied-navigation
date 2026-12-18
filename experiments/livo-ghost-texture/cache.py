"""解码四段相机输入，保持原始目录只读。"""
from argparse import ArgumentParser
from pathlib import Path

from embodied_navigation.localization_mapping.ghost_texture.archive import SEQUENCES, cache_images

if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("joint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("sequences", nargs="+", choices=SEQUENCES)
    args = p.parse_args()
    for name in args.sequences:
        print(name, cache_images(args.joint / "matrix" / name / "00O", args.output / name), flush=True)
