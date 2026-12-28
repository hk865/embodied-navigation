#!/usr/bin/env python3
"""只读同域的原生前视与雷惯测量，输出 768×384 双联图和三态局部占据切片。"""

import argparse
import os
from pathlib import Path

from dynanav_observer_transport import select_transport

from embodied_navigation.perception.street_observer import ObservationOptions, observe
from embodied_navigation.project import project_root


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True, help="本轮的独立空目录 measured/egoview")
    parser.add_argument("--domain", type=int, required=True, help="本轮传感器所用的独立 ROS 域")
    parser.add_argument("--imu-mount", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"),
                        help="显式标定的惯导原点在基座前左上坐标系中的位置，单位米")
    parser.add_argument("--max-hz", type=float, default=2.0, help="最高渲染频率，按单调墙钟计")
    parser.add_argument("--stale-s", type=float, default=1.5, help="最早到达的源消息或源时戳落后多久算过期")
    parser.add_argument("--archive-every-s", type=float, default=1.0, help="存档最小间隔，按原始传感器秒计")
    parser.add_argument("--archive-count", type=int, default=120, help="最多保留最近多少份存档，零为不存档")
    parser.add_argument("--duration-s", type=float, help="观测预算，单位墙钟秒。省略时等 SIGINT 或 SIGTERM")
    args = parser.parse_args()
    try:
        options = ObservationOptions(**vars(args))
        # 只调整该只读进程的接收缓冲。已有的传输配置优先，绝不回写发端或系统网络参数。
        choice = select_transport("livo", "auto", os.environ, project_root(), Path.cwd())
        os.environ.update(choice["environment_assignment"])
        print("测量端接收配置", choice["profile_sha256"] or "沿用原设置", flush=True)
        result = observe(options)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    print("停止原因", result["status"], "严格配对", result["matched"], "已渲染", result["rendered"],
          "存档保留", result["archive_retained"], flush=True)
    return int(not result["rendered"] or result["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
