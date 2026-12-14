#!/usr/bin/env python3
"""从首遍回放提取同戳的激光局部动点，仅用于离线双遍定位消融。"""

import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.backend.replay_labels import export_replay_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(export_replay_labels(**vars(parser.parse_args()))))


if __name__ == "__main__":
    main()
