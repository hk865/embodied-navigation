#!/usr/bin/env python3
"""在项目数据卷安装或核对公开的街景、人物和医院资产。"""

import argparse

from embodied_navigation.simulation.street.assets import prepare_assets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("people", "hospital", "urbanverse", "furniture"))
    prepare_assets(parser.parse_args().kind)
