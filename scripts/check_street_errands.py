#!/usr/bin/env python3
"""自验配送契约，或用单笔外部回执核验真实执行的阶段。"""

import argparse
import json
from pathlib import Path

from embodied_navigation.project import project_root
from embodied_navigation.simulation.street.errands import review_errands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", help="配送剧本标识")
    parser.add_argument("--receipts", type=Path, help="外部回执逐行记录，须与 --case 一同使用")
    args = parser.parse_args()
    folder = project_root() / "configs/simulation/street"
    review = review_errands(folder, name=args.case, log=args.receipts)
    print(json.dumps(review, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
