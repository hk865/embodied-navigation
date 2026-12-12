#!/usr/bin/env python3
"""绑定本代实测数据的 DynaNav 探索入口。

    python3 scripts/dynanav_exploration.py COMMAND --help

sop         执行状态、观测、快照及显式航点操作。
collect     收集严格按时戳配对的实时点云。
view        绘制实测点云和位姿。
review      复核单代轨迹与高度格网。
roi         查看指定范围的侧视与斜视图。
candidates  为待选航点生成实测规划信息。
agent       在已启动运行的邮箱上执行统一具身 Agent 任务。
"""
from pathlib import Path
import os
import subprocess
import sys


REPO = Path(__file__).resolve().parents[1]
SKILL = REPO / '.agents/skills/dynanav-explore/scripts'
TOOLS = REPO / 'scripts/dynanav_exploration'
COMMANDS = {
    'sop': SKILL / 'dynanav_sop.py',
    'collect': SKILL / 'record_current_lio_cloud.py',
    'view': SKILL / 'render_live_3d_views.py',
    'review': TOOLS / 'review_generation.py',
    'roi': TOOLS / 'review_roi.py',
    'candidates': REPO / 'scripts/prepare_dynanav_waypoint_candidates.py',
}


def command_line(arguments):
    command, *tail = arguments
    if command not in COMMANDS:
        raise ValueError(f'Unknown command {command!r}; choose {", ".join(COMMANDS)}')
    if command == 'sop' and not any(v == '--repo' or v.startswith('--repo=') for v in tail):
        tail = ['--repo', str(REPO), *tail]
    return [sys.executable, '-B', str(COMMANDS[command]), *tail]


def run_agent(arguments):
    """从已启动运行绑定 Agent、语言模型和本代测量端口。"""
    import argparse
    import importlib
    import json

    parser = argparse.ArgumentParser(prog="dynanav_exploration.py agent")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--pose-source", default="livo_post_vio")
    parser.add_argument("--provider", default="opencode")
    parser.add_argument("--model")
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--body-support-offset-m", type=float,
                        help="本代冻结的机体位姿原点到行走支撑面的竖向距离")
    parser.add_argument("--bindings", metavar="MODULE:FACTORY",
                        help="本代地图、规划器、执行器端口的 Python 装配工厂")
    args = parser.parse_args(arguments)
    if args.max_turns <= 0:
        parser.error("--max-turns must be positive")

    sys.path.insert(0, str(REPO / "src"))
    from embodied_navigation.agent.adapters.four_d_loop_wiring import build_four_d_embodied_loop
    from embodied_navigation.agent.runtime.llm_transport import OpenCodeToolChatClient
    from embodied_navigation.common.llm_config import LlmClientConfig
    from embodied_navigation.planning.exploration import waypoint_mailbox

    run_dir = args.run_dir.resolve(strict=True)
    mailbox = waypoint_mailbox.mailbox_for(run_dir)
    obs = waypoint_mailbox.read_observation(mailbox)
    if not obs or obs.get("run_id") != run_dir.name:
        parser.error("missing current-generation mailbox observation")
    if (obs.get("pose") or {}).get("source") != args.pose_source:
        parser.error("current mailbox pose source differs from --pose-source")
    if (obs.get("waypoints") or {}).get("terminal_reason"):
        parser.error("run already terminal")
    bindings = {}
    if args.bindings:
        module, sep, factory = args.bindings.partition(":")
        if not sep or not module or not factory:
            parser.error("--bindings requires MODULE:FACTORY")
        bind = getattr(importlib.import_module(module), factory)
        bindings = bind(run_dir=run_dir, mailbox=mailbox, pose_source=args.pose_source)
    if args.body_support_offset_m is not None:
        bindings = dict(bindings, body_support_offset_m=args.body_support_offset_m)
    loop = build_four_d_embodied_loop(
        run_dir=run_dir, mailbox=mailbox, run_id=run_dir.name, pose_source=args.pose_source,
        **bindings,
    )
    adapter = loop.adapter
    client = OpenCodeToolChatClient(LlmClientConfig(
        provider=args.provider, model=args.model, timeout_s=120, max_tokens=4096,
    ))
    try:
        result = adapter.run_task(chat_client=client, task_label=args.task, max_turns=args.max_turns)
        print(json.dumps(dict(run_id=run_dir.name, completed=result.completed,
                              termination_reason=result.termination_reason,
                              turns_used=result.turns_used, tool_calls_count=result.tool_calls_count),
                         ensure_ascii=False))
        return 0 if result.completed else 1
    finally:
        loop.close()
        client.close()


def main(arguments=None):
    arguments = list(sys.argv[1:] if arguments is None else arguments)
    if not arguments or arguments[0] in ('-h', '--help'):
        print(__doc__)
        return 0
    if arguments[0] == "agent":
        return run_agent(arguments[1:])
    try:
        command = command_line(arguments)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    return subprocess.call(command, env=environment)


if __name__ == '__main__':
    raise SystemExit(main())
