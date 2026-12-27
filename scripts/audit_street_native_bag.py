#!/usr/bin/env python3
"""离线核验原生医院录包的来源时钟、完整扫描证明和逐帧点云。"""

import argparse
import json
from pathlib import Path

from embodied_navigation.simulation.street.rtx_audit import audit_native_bag


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="本次采集目录，含 sensors 和 native/capture")
    root = parser.parse_args().directory
    report = audit_native_bag(root / "sensors", root / "native/capture")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
