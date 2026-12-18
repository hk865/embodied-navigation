"""构建 Hilti 走廊序列的三传感器前端输入和独立留出样本。"""

import argparse
import json
from pathlib import Path

from embodied_navigation.perception.hilti_stream import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bag", "cache", "calibration", "template", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    print(json.dumps(prepare(**vars(parser.parse_args()))["read"]))


if __name__ == "__main__":
    main()
