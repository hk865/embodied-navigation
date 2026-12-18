"""对联合实验首发位姿进行因果历史纹理核验，不读取留出深度或未来票。"""
from argparse import ArgumentParser
from pathlib import Path

from embodied_navigation.localization_mapping.ghost_texture.archive import SEQUENCES
from embodied_navigation.localization_mapping.ghost_texture.replay import replay

if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("joint", "geometry", "images", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("sequences", nargs="+", choices=SEQUENCES)
    args = p.parse_args()
    for name in args.sequences:
        result = replay(args.joint / "matrix" / name / "00O", args.geometry, args.images, args.output)
        print(name, result["rows"], result["pair_count"], result["seconds"], result["counts"], flush=True)
