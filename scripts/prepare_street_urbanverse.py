#!/usr/bin/env python3
"""用 Isaac Sim 的解释器构建街景派生层并执行 PhysX 支撑检查。"""

from embodied_navigation.simulation.street.urbanverse import prepare_urbanverse


if __name__ == "__main__":
    raise SystemExit(0 if prepare_urbanverse() else 1)
