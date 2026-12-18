"""生成可复核的受控反例汇总。"""
from argparse import ArgumentParser
from pathlib import Path

from embodied_navigation.localization_mapping.ghost_texture.archive import record
from embodied_navigation.localization_mapping.ghost_texture.synthetic import CASES, evaluate

if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    record(p.parse_args().output, {key: evaluate(key) for key in CASES})
