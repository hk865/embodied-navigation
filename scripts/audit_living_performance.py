#!/usr/bin/env python3
"""离线复核原生人群场次的墙钟吞吐、曝光、动作开销与显存采样。"""

import argparse
from pathlib import Path

from embodied_navigation.simulation.street.living.performance import audit_performance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="已封存原生场次，可给多个目录作同批对照")
    for folder in audit_performance(parser.parse_args().runs):
        print(folder / "REPORT.md")


if __name__ == "__main__":
    main()
