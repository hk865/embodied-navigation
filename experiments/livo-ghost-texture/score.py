"""核验冻结决策，独立读取后续激光和留出相机深度。"""
from argparse import ArgumentParser
from pathlib import Path

from embodied_navigation.localization_mapping.ghost_texture.archive import SEQUENCES
from embodied_navigation.localization_mapping.ghost_texture.scoring import score

if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("joint", "geometry", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--cross", type=Path)
    args = p.parse_args()
    for name in SEQUENCES:
        result = score(args.joint / "matrix" / name / "00O", args.geometry, args.output,
                       args.joint / "depth" if name != "Hilti_Exp18" else None, args.cross)
        print(name, result["groups"]["g_defer"]["near"], result["groups"]["extra"]["near"], flush=True)
