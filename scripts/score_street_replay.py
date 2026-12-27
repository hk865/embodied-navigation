#!/usr/bin/env python3
"""独立给原生回放及原采集终图打分。仅供离线评测，禁止挂载到在线 Agent。"""

import argparse
from pathlib import Path

from embodied_navigation.simulation.street.native_score import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="已完成独立回放的目录")
    score(parser.parse_args().replay)


if __name__ == "__main__":
    main()
