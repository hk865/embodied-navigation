#!/usr/bin/env python3
"""按显式绑定的输入生成覆盖审计图。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from embodied_navigation.visualization import review_generation as implementation

main = implementation.main


def __getattr__(name):
    """兼容通过历史脚本路径导入的调用方。"""
    return getattr(implementation, name)


if __name__ == "__main__":
    raise SystemExit(main())
