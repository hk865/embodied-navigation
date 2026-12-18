"""分解无灰度的视野与深度条件，并在相同快照内等量抽样。"""
from argparse import ArgumentParser
from pathlib import Path

from embodied_navigation.localization_mapping.ghost_texture.archive import SEQUENCES
from embodied_navigation.localization_mapping.ghost_texture.factors import METHODS, factorial

if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("joint", "geometry", "sensors", "images", "result", "virtual", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    for name in SEQUENCES:
        report = factorial(**vars(args), name=name)
        print(name, {k: report[k]["n"] for k in METHODS}, flush=True)
