#!/usr/bin/env python3
"""只读检查封存的七路原生消息和公开交互目录，在本场私有区生成验收收据。"""

import argparse
import json
import os
from pathlib import Path
import sys

from embodied_navigation.common.runtime_io import load_json
from embodied_navigation.simulation.street.living.boundary import audit_boundary
from embodied_navigation.simulation.street.native import recorder_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="已封存的在线居民采集目录")
    parser.add_argument("--lio-prefix", type=Path, help="含 install/ros 的完整扫描消息构建目录")
    args = parser.parse_args()
    if args.lio_prefix:
        domain = load_json(args.runs[0] / "manifest.json")["ros_domain_id"]
        env = recorder_environment(domain, args.lio_prefix.resolve())
        os.execve(sys.executable, [sys.executable, "-B", sys.argv[0], *map(str, args.runs)], env)
    for run in args.runs:
        path, item = audit_boundary(run)
        print(json.dumps(dict(receipt=str(path), messages=sum(item["topics"].values()),
                              points=item["points"], public_files=len(item["mail_files"]),
                              images=item["verified_images"], absent=item["absent"]), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
