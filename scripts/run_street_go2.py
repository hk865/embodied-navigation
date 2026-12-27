#!/usr/bin/env python3
"""使用既有启动器在医院或街区运行 Go2，单独录制并校验传感器。"""

import argparse
from functools import partial
from pathlib import Path

from embodied_navigation.simulation.street.native import run_go2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urbanverse", type=Path, help="已核查支撑的派生街区目录，省略时使用医院")
    parser.add_argument("--storefront", type=Path, help="在同一街区挂接通过彩深与碰撞检查的动作层")
    parser.add_argument("--isaac-root", type=Path, help="指定 Isaac 安装目录，覆盖原生启动器默认值")
    parser.add_argument("--bake-skin", action="store_true", help="先烘焙并校验每个人物的变形缓存")
    parser.add_argument("--domain", type=int, required=True, help="独占的 ROS 2 域")
    parser.add_argument("--seconds", type=int, default=180, help="仿真秒数上限")
    parser.add_argument("--observe-until", type=float, help="驻足观察到指定的后视觉估计秒数，再经受限端口请求停车")
    parser.add_argument("--speed", type=float, default=0.5, help="请求的速度上限，单位米每秒")
    parser.add_argument("--scan-prefix", type=Path, required=True, help="与本检出匹配的 SCAN 安装目录")
    parser.add_argument("--lio-prefix", type=Path, required=True, help="含扫描消息和原生前端的构建前缀")
    args = parser.parse_args()
    if args.storefront and not args.urbanverse:
        parser.error("商铺动作必须配合原来核查的街区")
    if args.bake_skin and not (args.storefront and args.isaac_root):
        parser.error("变形缓存需要门店片段和 Isaac 安装目录")
    if not 8 <= args.seconds <= 1800 or not 0 < args.speed <= 1:
        parser.error("原生时长须在 8 至 1800 秒之间，速度须大于零且不超过 1 米每秒")
    until = vars(args).pop("observe_until")
    if until is not None:
        if not 0 < until < args.seconds:
            parser.error("驻足观察的结束时间须早于原生时长上限")
        from embodied_navigation.agent.adapters.street import stop_after_observation

        args.request_stop = partial(stop_after_observation, until_s=until)
    return 0 if run_go2(**vars(args)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
