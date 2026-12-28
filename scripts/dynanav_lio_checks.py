#!/usr/bin/env python3
"""原生观察器的启动前检查与来源收据入口。"""

from pathlib import Path
import sys

from dynanav_observer_transport import select_transport

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from embodied_navigation.localization_mapping import livo_launch


def main(argv):
    if argv[0] == "preflight":
        livo_launch.preflight(argv, select_transport)
    elif argv[0] == "launch":
        livo_launch.record_launch(argv)
    else:
        raise SystemExit("未知的前端启动检查")


if __name__ == "__main__":
    main(sys.argv[1:])
