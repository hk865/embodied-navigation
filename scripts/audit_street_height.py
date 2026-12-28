#!/usr/bin/env python3
"""核查已记录的单层街道快照。只读统计不证明地面、障碍消失或可通行性。"""

import argparse
import json
from pathlib import Path

from embodied_navigation.simulation.street.living.height_evidence import audit_height


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshots', nargs='+', type=Path, help="各快照所在目录")
    rows = [audit_height(snapshot) for snapshot in parser.parse_args().snapshots]
    print(json.dumps(dict(scope=__doc__, snapshots=rows), ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
