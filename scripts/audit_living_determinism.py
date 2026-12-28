#!/usr/bin/env python3
"""只读重演封存的人群决策，逐帧比较关节与事件，在数据卷新建私有核验目录。"""

import argparse
import json
from pathlib import Path

from embodied_navigation.simulation.street.living.determinism import audit_determinism


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="已封存的人群采集目录")
    parser.add_argument("--source-commit", help="显式指定采集 SHA，在数据卷导出该版街道代码。默认检查当前实现")
    parser.add_argument("--joint-window", type=float, nargs=2, metavar=("START", "END"),
                        help="另存指定秒数闭区间的重算关节与碰撞体目标，仍比较整场")
    args = parser.parse_args()
    folder, report = audit_determinism(args.run, source_commit=args.source_commit, joint_window=args.joint_window)
    result = dict(receipt=str(folder), exact=report["exact"], frames=report["replay_summary"]["frames"],
                  events=report["events"]["actual"], events_exact=report["events"]["exact"],
                  different=[k for k, v in report["channels"].items() if not v["exact"]],
                  counters=list(report["counters_different"]), profiles_exact=report["actor_profiles_exact"])
    print(json.dumps(result, ensure_ascii=False))
    return 0 if report["exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
