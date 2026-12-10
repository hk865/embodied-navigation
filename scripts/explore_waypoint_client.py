#!/usr/bin/env python3
"""操作端航点邮箱、动作回执与实测占据图客户端。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from embodied_navigation.simulation.dynanav import waypoint_client as implementation

main = implementation.main


def __getattr__(name):
    """兼容通过历史脚本路径导入的调用方。"""
    return getattr(implementation, name)


if __name__ == "__main__":
    raise SystemExit(main())
