#!/usr/bin/env python3
"""回放固定延迟的三维纹理锚实验，默认只评估合成场景。"""

import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.temporal_patches.replay import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, help="含前端和相机配置及输出包的回放根目录")
    parser.add_argument("--images", type=Path, help="含原始 RGB 消息的传感器 MCAP 目录")
    parser.add_argument("--output", type=Path, required=True, help="新建的运行结果目录")
    args = parser.parse_args()
    if (args.capture is None) != (args.images is None):
        parser.error("--capture 与 --images 必须同时提供")
    print(json.dumps(evaluate(**vars(args)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
