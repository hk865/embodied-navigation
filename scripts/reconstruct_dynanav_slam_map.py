#!/usr/bin/env python3
"""用录制的里程计位姿重建实测点云图层。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from embodied_navigation.localization_mapping.semantic_mapping import slam_reconstruction as implementation

main = implementation.main


def __getattr__(name):
    """兼容通过历史脚本路径导入的调用方。"""
    return getattr(implementation, name)


if __name__ == "__main__":
    raise SystemExit(main())
