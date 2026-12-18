"""对冻结掩码做虚拟面元剔除，复用几何组 holdout 同射线评分。"""
from argparse import ArgumentParser
from pathlib import Path

from embodied_navigation.localization_mapping.ghost_texture.archive import SEQUENCES
from embodied_navigation.localization_mapping.ghost_texture.virtual import virtual_holdout

if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("joint", "geometry", "sensors", "result", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    for name in SEQUENCES:
        rows = virtual_holdout(name, args.joint, args.geometry, args.sensors, args.result, args.output)
        for label, result in rows.items():
            print(label, result["all"]["h"], result["all"]["enhanced"], flush=True)
