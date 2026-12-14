#!/usr/bin/env python3
"""对统一前端的 Dynamic01 回放评分，按需导出同输入对照。"""
import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.backend.visibility_replay import evaluate_replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("capture", "output", "truth", "calibration"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--export-scans", action="store_true")
    parser.add_argument("--require-window", action="store_true")
    print(json.dumps(evaluate_replay(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
