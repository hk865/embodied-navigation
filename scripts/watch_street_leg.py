#!/usr/bin/env python3
"""监视一个已接收的街区航点，仅可基于当轮传感器请求定向取消。"""

import argparse
import json
from pathlib import Path

from embodied_navigation.agent.adapters.street_proximity import watch_leg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="原生街区本轮启动器输出目录")
    p.add_argument("--seq", required=True, type=int, help="已接收的独占航点序号")
    p.add_argument("--backend-pose", action="store_true", help="本场操作者显式采用后端校正位姿")
    p.add_argument("--wall-s", type=float, default=180., help="单段策略运行的墙钟上限")
    p.add_argument("--archive-trigger", action="store_true", help="定向撤销后留存最近五个有效测量格和关联")
    result = watch_leg(**vars(p.parse_args()))
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] in ("completed", "cancelled", "preempted") else 1


if __name__ == "__main__":
    raise SystemExit(main())
