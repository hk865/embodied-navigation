#!/usr/bin/env python3
"""使用既有启动器在医院或街区运行 Go2，单独录制并校验传感器。"""

import argparse
from functools import partial
from pathlib import Path

from embodied_navigation.simulation.street.native import run_go2
from embodied_navigation.common.runtime_io import load_json
from embodied_navigation.project import project_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urbanverse", type=Path, help="已核查支撑的派生街区目录，省略时使用医院")
    spec = load_json(project_root() / "configs/simulation/street/living.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--storefront", type=Path, help="在同一街区挂接通过彩深与碰撞检查的动作层")
    mode.add_argument("--living", choices=list(spec["episodes"]), help="按实际物理步驱动居民")
    parser.add_argument("--bank", type=Path, help="经核验的重定向动作库目录")
    parser.add_argument("--population", type=int, help="同场居民人数，关卡关键角色优先")
    parser.add_argument("--seed", type=int, help="覆盖本关的居民种子")
    parser.add_argument("--isaac-root", type=Path, help="指定 Isaac 安装目录，覆盖原生启动器默认值")
    parser.add_argument("--domain", type=int, required=True, help="独占的 ROS 2 域")
    parser.add_argument("--seconds", type=int, help="仿真秒数上限，默认采用关卡时长")
    stop = parser.add_mutually_exclusive_group()
    stop.add_argument("--observe-until", type=float, help="驻足观察到指定的估计位姿时戳，再经受限端口请求停车")
    stop.add_argument("--patrol-until", type=float, help="移动巡查到指定估计时戳时申请停车，允许操作者提前结束")
    parser.add_argument("--speed", type=float, default=0.5, help="请求的速度上限，单位米每秒")
    parser.add_argument("--backend-pose", action="store_true", help="控制使用经在线后端修正的估计，点云仍严格配对原始雷惯")
    parser.add_argument("--operator-resolution-m", type=float, help="仅更改人审栅格的米制分辨率")
    parser.add_argument("--lio-threads", type=int, help="给前端的并行运行库设置线程限制，实际效果依赖构建")
    parser.add_argument("--lio-cpu", type=int, help="仅将前端绑定到指定逻辑核，复播沿用并核实该约束")
    parser.add_argument("--imu-profile", type=Path, help="冻结前端陀螺噪声和零偏估计参数的差量配置")
    parser.add_argument("--visual-levels", type=int, choices=range(1, 5),
                        help="显式冻结视觉图块金字塔层数，省略时保持原始配置")
    parser.add_argument("--visual-normals", choices=("on", "off"),
                        help="只冻结视觉法向参数 normal_en，省略时保持原始配置")
    parser.add_argument("--scan-prefix", type=Path, required=True, help="与本检出匹配的 SCAN 安装目录")
    parser.add_argument("--lio-prefix", type=Path, required=True, help="含扫描消息和原生前端的构建前缀")
    args = parser.parse_args()
    if args.living and args.bank is None:
        parser.error("在线人群需要 --bank")
    if not args.living and any(x is not None for x in (args.population, args.seed, args.bank)):
        parser.error("动作库、人口、种子仅用于在线人群")
    if args.population is not None and not 12 <= args.population <= 100:
        parser.error("同场人数须在 12 至 100 之间")
    if args.operator_resolution_m is not None and not .02 <= args.operator_resolution_m <= .5:
        parser.error("人审分辨率须在 0.02 到 0.5 米之间")
    if args.lio_threads is not None and args.lio_threads <= 0:
        parser.error("前端线程数须为正整数")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("需使用无符号三十二位种子")
    if args.seconds is None:
        args.seconds = spec["episodes"][args.living]["seconds"] if args.living else 180
    if args.storefront and not args.urbanverse:
        parser.error("商铺动作必须配合原来核查的街区")
    if not 8 <= args.seconds <= 1800 or not 0 < args.speed <= 1:
        parser.error("原生时长须在 8 至 1800 秒之间，速度须大于零且不超过 1 米每秒")
    until = vars(args).pop("observe_until")
    if args.patrol_until is not None:
        until = args.patrol_until
    if until is not None:
        if not 0 < until < args.seconds - 5:
            parser.error("请求停车后须预留超过五秒，请另留估计与通信余量")
        from embodied_navigation.agent.adapters.street import stop_after_observation

        args.request_stop = partial(stop_after_observation, until_s=until, backend_pose=args.backend_pose)
    return 0 if run_go2(**vars(args)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
