"""操作端航点邮箱、动作回执与实测占据图客户端。"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import time
from pathlib import Path

CLI_DESCRIPTION = 'Operator-side client for the simulation-only interactive waypoint explorer.\n\nThe current static exploration entry accepts goto/cancel/stop and an independent\nyaw action. Goto keeps its original XYZ arrival and treats ttl_s as transport\nmetadata. Yaw uses its own existing action TTL and requires an owned SCAN\nrotation-space reply; it accepts a relative delta or an absolute map heading.\nThe native adapter does not require the legacy heartbeat or floor-admission\nprotocol. Maneuver remains an older interactive-controller action.\n\nThis is the DSH operator tool, not a controller. It publishes waypoints into the\nrun mailbox, keeps the operator heartbeat alive, reads the observation bundle and\nreceipts, and can build a coarse operator-side occupancy snapshot from the live\nmeasured topics. It never writes a velocity command, never imports Isaac and\nnever asks the simulator for ground truth.\n\nTypical loop (one waypoint per decision, local follower does the 50 Hz job):\n\n    python3 scripts/explore_waypoint_client.py heartbeat --run-dir RUN --loop --duration 600\n    python3 scripts/explore_waypoint_client.py goto --run-dir RUN --x 3.0 --y -1.5 --z -3.3 --ttl 30\n    python3 scripts/explore_waypoint_client.py observe --run-dir RUN\n    python3 scripts/explore_waypoint_client.py map --run-dir RUN --odometry-topic TOPIC --pose-source lio_estimate\n    python3 scripts/explore_waypoint_client.py stop --run-dir RUN\n\n`goto`, `yaw` and `maneuver` accept `--wait` (with `--timeout`) to block on\none structured action result; `scan` waits per step. A rejected,\ncancelled, dropped, expired or held action and a global terminal receipt end\nthe wait immediately instead of being reported as still running, so an upper\nlayer never re-sends an action the tracker already refused.\n\nPose source of the map snapshot is recorded in its JSON: it is the measured\nestimator odometry plus live depth, never a simulator pose and never the offline\nground-truth geometry.\n\nExit codes (`--wait` and `scan`, returned by `main`):\n\n    0  the action completed (yaw_complete, maneuver_complete, waypoint_reached)\n    1  the action was rejected, cancelled, dropped, expired or held, or the run\n       latched a terminal failure; the structured result is printed to stdout\n    2  no closing receipt arrived within the timeout: the action is still\n       pending, so it must not be re-sent blindly\n    3  the request was refused locally (invalid argument, missing mailbox,\n       unavailable ROS); the error JSON is printed to stdout\n'

# 写入邮箱前拒绝真值位姿。
from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.common.state_contract import FORBIDDEN_POSE_SOURCES
from embodied_navigation.planning.exploration.waypoint_mailbox import (
    ACTION_COMPLETION_EVENTS,
    ACTION_FAILURE_STATUS,
    DEFAULT_MAILBOX_NAME,
    EXIT_ACTION_FAILED,
    EXIT_ACTION_TIMEOUT,
    EXIT_OK,
    EXIT_USAGE,
    GLOBAL_ACTION_STATUS,
    PROTOCOL_VERSION,
    ReceiptCursor,
    action_exit_code,
    build_request,
    latest_sim_frame,
    mailbox_for,
    next_sequence,
    read_json,
    read_observation,
    run_id_for,
    state_path_for,
    submit,
    summarize_observation,
    tail_receipts,
    timeout_result,
    wait_for_action,
    write_heartbeat,
    _action_result,
    match_action_result as _match_action_result,
    receipt_run_matches as _receipt_run_matches,
    _same_sequence,
)

OCCUPIED = 1
FREE = 0

# 超过新鲜度窗口的时钟不能代表当前源时间。
MAP_CLOCK_MAX_WALL_AGE_S = 0.25

EXIT_CODE_HELP = """exit codes:
  0  action completed (yaw_complete, maneuver_complete, waypoint_reached, cancel/stop_accepted)
  1  action rejected/cancelled/dropped/expired/held, or the run latched a terminal
  2  no closing receipt within the timeout (still pending; do not re-send blindly)
  3  request refused locally (invalid argument, missing mailbox, unavailable ROS)
"""


class OccupancyGrid:
    """离线测试使用的稀疏占据格网。"""

    def __init__(
        self,
        resolution_m=0.10,
        pose_floor_tolerance_m=0.12,
        min_obstacle_height_m=0.15,
        max_obstacle_height_m=2.2,
        max_range_m=12.0,
    ):
        if not 0.02 <= resolution_m <= 0.5:
            raise ValueError("resolution_m must be within [0.02, 0.5]")
        self.resolution = float(resolution_m)
        self.pose_floor_tolerance_m = float(pose_floor_tolerance_m)
        self.min_obstacle_height_m = float(min_obstacle_height_m)
        self.max_obstacle_height_m = float(max_obstacle_height_m)
        self.max_range_m = float(max_range_m)
        self.cells = {}
        self.pose_trail = []
        self.scans = 0
        self.points = 0

    def _index(self, x, y):
        return (
            int(math.floor(x / self.resolution)),
            int(math.floor(y / self.resolution)),
        )

    def add_pose(self, position_xyz):
        """记录覆盖轨迹的实测位姿。"""
        self.pose_trail.append([float(value) for value in position_xyz])

    def add_points(self, points_xyz, pose_xyz, yaw_rad):
        """按实测位姿累积一批地图坐标点。"""
        px, py, pz = (float(value) for value in pose_xyz)
        self.scans += 1
        for point in points_xyz:
            x, y, z = float(point[0]), float(point[1]), float(point[2])
            if math.hypot(x - px, y - py) > self.max_range_m:
                continue
            self.points += 1
            dz = z - pz
            if dz < -self.pose_floor_tolerance_m:
                continue
            index = self._index(x, y)
            if abs(dz) <= self.pose_floor_tolerance_m:
                self.cells.setdefault(index, FREE)
            elif self.min_obstacle_height_m <= dz <= self.max_obstacle_height_m:
                self.cells[index] = OCCUPIED

    def frontier(self, limit=200, pose_xyz=None):
        """返回紧邻未知区域的已测自由格。"""
        result = []
        for (ix, iy), code in self.cells.items():
            if code != FREE:
                continue
            touches_unknown = False
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    if (ix + dx, iy + dy) not in self.cells:
                        touches_unknown = True
                        break
                if touches_unknown:
                    break
            if touches_unknown:
                result.append((ix, iy))
        if pose_xyz is not None:
            px, py = float(pose_xyz[0]), float(pose_xyz[1])
            result.sort(
                key=lambda cell: math.hypot(
                    (cell[0] + 0.5) * self.resolution - px,
                    (cell[1] + 0.5) * self.resolution - py,
                )
            )
        cells = [
            {
                "xy_m": [
                    round((cell[0] + 0.5) * self.resolution, 3),
                    round((cell[1] + 0.5) * self.resolution, 3),
                ]
            }
            for cell in result[:limit]
        ]
        return {"cell_count": len(result), "cells": cells}

    def to_dict(self, pose_xyz=None):
        """生成本次快照的回执。"""
        free_cells = [cell for cell, code in self.cells.items() if code == FREE]
        occupied_cells = [cell for cell, code in self.cells.items() if code == OCCUPIED]
        xs = [cell[0] for cell in self.cells] or [0]
        ys = [cell[1] for cell in self.cells] or [0]
        path_length = 0.0
        for previous, current in zip(self.pose_trail, self.pose_trail[1:]):
            path_length += math.hypot(
                current[0] - previous[0], current[1] - previous[1]
            )
        return {
            "kind": "operator_side_occupancy",
            "resolution_m": self.resolution,
            "scans": self.scans,
            "points": self.points,
            "free_cells": len(free_cells),
            "occupied_cells": len(occupied_cells),
            "observed_area_m2": round(len(self.cells) * self.resolution ** 2, 3),
            "free_area_m2": round(len(free_cells) * self.resolution ** 2, 3),
            "bounds_cells": {"min": [min(xs), min(ys)], "max": [max(xs), max(ys)]},
            "pose_samples": len(self.pose_trail),
            "measured_path_length_m": round(path_length, 3),
            "frontier": self.frontier(pose_xyz=pose_xyz),
            "map_source": "live_depth_points_transformed_by_measured_estimator_pose",
            "ground_truth_used": False,
            "note": (
                "operator aid only; not a base navigation input and not a globally "
                "registered map"
            ),
        }


def _cmd_heartbeat(args):
    """发送单次或限时持续的心跳。"""
    mailbox = mailbox_for(args.run_dir, args.mailbox)
    if not args.loop:
        payload = write_heartbeat(mailbox, run_id=args.run_id)
        print(json.dumps({"event": "heartbeat", "wall_s": payload["wall_s"]}))
        return 0
    deadline = time.perf_counter() + args.duration
    beats = 0
    while time.perf_counter() < deadline:
        write_heartbeat(mailbox, run_id=args.run_id)
        beats += 1
        time.sleep(max(0.05, args.interval))
    print(json.dumps({"event": "heartbeat_loop_finished", "beats": beats}))
    return 0


def _wait_for_submitted(args, payload):
    """按请求等待动作回执并返回退出码。"""
    if not getattr(args, "wait", False):
        return EXIT_OK
    mailbox = mailbox_for(args.run_dir, args.mailbox)
    result = wait_for_action(mailbox, payload["seq"], args.timeout)
    print(json.dumps(result, sort_keys=True))
    return action_exit_code(result)


def _with_preempt_and_epoch(args, extra, *, allow_preempt=True):
    """附加命令中显式指定的抢占标志和动作代号。"""
    merged = dict(extra)
    if allow_preempt and getattr(args, "preempt", False):
        merged["preempt"] = True
    epoch = getattr(args, "action_epoch", None)
    if epoch is not None:
        merged["action_epoch"] = epoch
    return merged


def _cmd_goto(args):
    """投递交给局部跟随器的航点。"""
    mailbox = mailbox_for(args.run_dir, args.mailbox)
    payload = submit(
        mailbox,
        action="goto",
        goal=[args.x, args.y, args.z],
        extra=_with_preempt_and_epoch(
            args, {"reverse": getattr(args, "reverse", False)}
        ),
        ttl_s=args.ttl,
        pose_source=args.pose_source,
        run_id=args.run_id,
    )
    print(json.dumps(payload, sort_keys=True))
    return _wait_for_submitted(args, payload)


def _cmd_simple(action):
    """生成取消或停止动作的处理函数。"""

    def handler(args):
        mailbox = mailbox_for(args.run_dir, args.mailbox)
        extra = _with_preempt_and_epoch(args, {}, allow_preempt=False)
        payload = submit(
            mailbox,
            action=action,
            run_id=args.run_id,
            extra=extra or None,
        )
        print(json.dumps(payload, sort_keys=True))
        return _wait_for_submitted(args, payload)

    return handler


def _cmd_observe(args):
    """输出观测摘要与最近回执。"""
    mailbox = mailbox_for(args.run_dir, args.mailbox)
    observation = read_observation(mailbox)
    summary = summarize_observation(observation)
    summary["receipts"] = tail_receipts(mailbox, args.receipts)
    summary["sim_frames"] = latest_sim_frame(mailbox.parent)
    if args.full and observation is not None:
        summary["observation"] = observation
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_yaw(args):
    """投递相对或地图绝对航向动作。"""
    mailbox = mailbox_for(args.run_dir, args.mailbox)
    base_extra = (
        {"delta_yaw_rad": math.radians(args.delta_deg)}
        if args.delta_deg is not None
        else {"target_yaw_rad": math.radians(args.target_deg), "frame_id": args.frame_id}
    )
    payload = submit(
        mailbox,
        action="yaw",
        ttl_s=args.ttl,
        pose_source=args.pose_source,
        run_id=args.run_id,
        extra=_with_preempt_and_epoch(args, base_extra),
    )
    print(json.dumps(payload, sort_keys=True))
    return _wait_for_submitted(args, payload)


def _cmd_maneuver(args):
    """投递限幅的机体坐标运动请求。"""
    mailbox = mailbox_for(args.run_dir, args.mailbox)
    payload = submit(
        mailbox,
        action="maneuver",
        ttl_s=args.ttl,
        pose_source=args.pose_source,
        run_id=args.run_id,
        extra=_with_preempt_and_epoch(
            args,
            {
                "body_forward_mps": args.forward,
                "body_lateral_mps": args.lateral,
                "yaw_rate_rps": args.yaw_rate,
                "duration_s": args.duration,
            },
        ),
    )
    print(json.dumps(payload, sort_keys=True))
    return _wait_for_submitted(args, payload)


def _cmd_scan(args):
    """逐次转向并保存各步观测。"""
    mailbox = mailbox_for(args.run_dir, args.mailbox)
    if not 1 <= args.steps <= 12:
        raise ValueError("steps must be within [1, 12]")
    if args.step_deg == 0.0 or abs(args.step_deg) > 180.0:
        raise ValueError("step_deg must be nonzero and within [-180, 180]")
    snapshots = Path(mailbox) / "scan"
    snapshots.mkdir(parents=True, exist_ok=True)
    scan_dir = None
    results = []
    exit_code = EXIT_OK
    for index in range(args.steps):
        if index and args.settle_s > 0:
            time.sleep(args.settle_s)
        payload = submit(
            mailbox,
            action="yaw",
            ttl_s=args.ttl,
            pose_source=args.pose_source,
            run_id=args.run_id,
            extra={"delta_yaw_rad": math.radians(args.step_deg)},
        )
        if scan_dir is None:
            scan_dir = snapshots / ("seq_%04d" % payload["seq"])
            scan_dir.mkdir(parents=True, exist_ok=True)
        outcome = wait_for_action(mailbox, payload["seq"], args.timeout_per_step)
        observation = read_observation(mailbox)
        snapshot_path = None
        if observation:
            step_file = scan_dir / ("observation_%02d.json" % index)
            atomic_write_json(step_file, observation)
            atomic_write_json(snapshots / ("observation_%02d.json" % index), observation)
            snapshot_path = str(step_file)
        step_frames = latest_sim_frame(mailbox.parent)
        terminal = (observation or {}).get("waypoints", {}).get("terminal_reason")
        results.append(
            {
                "step": index,
                "seq": payload["seq"],
                "status": outcome.get("status"),
                "success": outcome.get("success"),
                "outcome": outcome.get("event"),
                "reason": outcome.get("reason"),
                "yaw_error_rad": outcome.get("yaw_error_rad"),
                "terminal_reason": terminal,
                "snapshot": snapshot_path,
                "sim_frame": None if step_frames is None else step_frames.get("latest"),
            }
        )
        if not outcome.get("success"):
            # 已拒绝和超时的转向均不能计作扫描成功。
            exit_code = action_exit_code(outcome)
        elif terminal is not None and exit_code == EXIT_OK:
            exit_code = EXIT_ACTION_FAILED
        if not outcome.get("success") or terminal is not None:
            break
    print(
        json.dumps(
            {
                "event": "scan_finished",
                "status": "completed" if exit_code == EXIT_OK else "incomplete",
                "success": exit_code == EXIT_OK,
                "exit_code": exit_code,
                "steps": results,
                "snapshots": str(snapshots),
                "scan_dir": None if scan_dir is None else str(scan_dir),
                "sim_frames": latest_sim_frame(mailbox.parent),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return exit_code


def message_stamp_s(message):
    """返回消息头时间，单位为秒。"""
    return message.header.stamp.sec + message.header.stamp.nanosec * 1e-9


OPERATOR_CLOUD_MAX_POINTS = 100_000


def cloud_to_xyz(message):
    """完整解码限长点云，超限时拒绝。"""
    import numpy as np

    fields = {field.name: field for field in message.fields}
    for name in ("x", "y", "z"):
        if name not in fields:
            raise ValueError("point cloud lacks field " + name)
        if fields[name].datatype != 7:
            raise ValueError("point cloud field " + name + " is not float32")
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": [np.float32, np.float32, np.float32],
            "offsets": [fields["x"].offset, fields["y"].offset, fields["z"].offset],
            "itemsize": message.point_step,
        }
    )
    count = int(message.width) * int(message.height)
    if count > OPERATOR_CLOUD_MAX_POINTS:
        raise ValueError(
            f"operator cloud exceeds {OPERATOR_CLOUD_MAX_POINTS} points; "
            "refusing the whole cloud, not truncating or resampling"
        )
    if count <= 0:
        return np.zeros((0, 3), dtype=float)
    raw = np.frombuffer(message.data, dtype=dtype, count=count)
    xyz = np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(float)
    return xyz[np.isfinite(xyz).all(axis=1)]



def _native_header_stamp_ns(message):
    """从消息头计算整数纳秒时戳。"""
    header = message.header
    seconds = int(header.stamp.sec)
    nanoseconds = int(header.stamp.nanosec)
    if seconds < 0 or nanoseconds < 0:
        raise ValueError("negative ROS header stamp")
    return seconds * 1000000000 + nanoseconds


def _store_lio_pose(state, message, map_pose, arrival_wall):
    """按精确时戳记录同阶段的激光惯导位姿。"""
    stamp_ns = _native_header_stamp_ns(message)
    poses = state.setdefault("lio_poses", {})
    poses[stamp_ns] = {
        "stamp_ns": stamp_ns,
        "stamp_s": stamp_ns * 1e-9,
        "position": [
            float(message.pose.pose.position.x),
            float(message.pose.pose.position.y),
            float(message.pose.pose.position.z),
        ],
        "quat_xyzw": [
            float(message.pose.pose.orientation.x),
            float(message.pose.pose.orientation.y),
            float(message.pose.pose.orientation.z),
            float(message.pose.pose.orientation.w),
        ],
        "map_pose": map_pose,
        "arrival_wall_s": float(arrival_wall),
        "frame_id": message.header.frame_id,
        "child_frame_id": message.child_frame_id,
    }
    if len(poses) > 512:
        for key in sorted(poses)[:-256]:
            del poses[key]


def _source_binary_identity(prefix):
    """记录消费者使用的原生二进制文件身份。"""
    if not prefix:
        return None
    import hashlib

    root = Path(prefix)
    identity = {"prefix": str(root)}
    for name, relative in (
        ("core_sha256", "install/ros/lib/libfast_livo2_core.so"),
        ("mapping_sha256", "install/ros/lib/fast_livo2_ros/fastlivo_mapping"),
    ):
        path = root / relative
        if path.is_file():
            identity[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return identity


def _deskewed_cloud_admission(message, arrival_wall, state, args, now_wall):
    """按点云内容与同阶段位姿精确配对决定准入。"""
    from embodied_navigation.simulation.dynanav.rtx_deskewed_perception import (
        DeskewedCloudError,
        RAW_WIRE_FIELDS,
        message_stamp_ns,
        state_age_gate,
        verify_cloud_layout,
        verify_same_stage_pair,
    )

    names = [field.name for field in message.fields]
    try:
        verify_cloud_layout(names)
    except DeskewedCloudError as error:
        reason = (
            "raw_wire_cloud_refused"
            if any(name in names for name in RAW_WIRE_FIELDS)
            else "cloud_payload_not_native"
        )
        return "reject", reason, {"error": str(error), "fields": names}
    declared = "" if message.header is None else str(message.header.frame_id)
    expected_map = state.get("odometry_map_frame")
    if not expected_map:
        return "reject", "odometry_map_frame_unknown", {"cloud_frame": declared}
    if declared != expected_map:
        return (
            "reject",
            "cloud_frame_mismatch",
            {"cloud_frame": declared, "odometry_map_frame": expected_map},
        )
    try:
        stamp_ns = message_stamp_ns(message)
    except DeskewedCloudError as error:
        return "reject", "cloud_stamp_invalid", {"error": str(error)}
    try:
        arrival = float(arrival_wall)
        now = float(now_wall)
    except (TypeError, ValueError):
        return "reject", "arrival_invalid", {"arrival_wall_s": arrival_wall}
    if not (math.isfinite(arrival) and math.isfinite(now)):
        return "reject", "arrival_invalid", {"arrival_wall_s": arrival, "now_wall_s": now}
    pose = (state.get("lio_poses") or {}).get(stamp_ns)
    if pose is None:
        wall_age = now - arrival
        if wall_age < min(CLOUD_PENDING_MAX_WALL_S, MAP_CLOUD_MAX_WALL_AGE_S):
            return (
                "wait_pose",
                "awaiting_exact_lio_pose",
                {"cloud_stamp_ns": stamp_ns, "wall_age_s": wall_age},
            )
        return (
            "reject",
            "pose_pair_missing_exact",
            {
                "cloud_stamp_ns": stamp_ns,
                "known_pose_stamps": len(state.get("lio_poses") or {}),
            },
        )
    try:
        pair = verify_same_stage_pair(
            cloud_frame=declared,
            pose_frame=pose["frame_id"],
            child_frame=pose["child_frame_id"],
            cloud_stamp_ns=stamp_ns,
            pose_stamp_ns=pose["stamp_ns"],
            expected_map_frame=expected_map,
            expected_child_frame=args.sensor_frame,
            stage=state.get("deskewed_stage"),
        )
    except DeskewedCloudError as error:
        return "reject", "pair_contract_violation", {"error": str(error)}
    now_sim, clock_note = _authoritative_sim_clock(state)
    if now_sim is None:
        return "reject", "sim_clock_unavailable", {"clock_note": clock_note}
    ok, reason, ages = state_age_gate(
        now_sim_s=now_sim,
        stamp_s=stamp_ns * 1e-9,
        arrival_wall_s=arrival,
        now_wall_s=now,
        max_sim_age_s=MAP_CLOUD_MAX_SIM_AGE_S,
        max_wall_age_s=MAP_CLOUD_MAX_WALL_AGE_S,
    )
    detail = {
        "cloud_stamp_ns": stamp_ns,
        "cloud_stamp_s": stamp_ns * 1e-9,
        "pair": pair,
        "clock_note": clock_note,
        **ages,
    }
    if not ok:
        return "reject", reason, detail
    detail["exact_pair"] = True
    return "ok", None, detail


def _decode_native_deskewed_cloud(message):
    """解码去畸变点云并拒绝原始传输布局。"""
    import numpy as np

    from embodied_navigation.simulation.dynanav.rtx_deskewed_perception import (
        DeskewedCloudError,
        verify_cloud_layout,
        verify_deskew_marker,
    )

    verify_cloud_layout([field.name for field in message.fields])
    fields = {field.name: field for field in message.fields}
    count = int(message.width) * int(message.height)
    if count <= 0:
        raise DeskewedCloudError("empty deskewed cloud")
    if count > OPERATOR_CLOUD_MAX_POINTS:
        raise DeskewedCloudError(
            "operator cloud exceeds %d points; refusing the whole cloud, not resampling"
            % OPERATOR_CLOUD_MAX_POINTS
        )
    dtype = np.dtype(
        {
            "names": ["x", "y", "z", "curvature"],
            "formats": [np.float32, np.float32, np.float32, np.float32],
            "offsets": [
                fields["x"].offset,
                fields["y"].offset,
                fields["z"].offset,
                fields["curvature"].offset,
            ],
            "itemsize": message.point_step,
        }
    )
    raw = np.frombuffer(message.data, dtype=dtype, count=count)
    xyz = np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(float)
    curvature = np.asarray(raw["curvature"], dtype=float)
    finite = np.isfinite(xyz).all(axis=1) & np.isfinite(curvature)
    if not bool(finite.any()):
        raise DeskewedCloudError("deskewed cloud has no finite points")
    marker = verify_deskew_marker(curvature[finite])
    return xyz[finite], int((~finite).sum()), marker


MAP_CALLBACK_PUMP_LIMIT = 8


def _map_clock_snapshot(state, now_wall):
    """描述最近实际收到的时钟样本。"""
    source = state.get("clock")
    arrival = state.get("clock_arrival_wall")
    age = None
    usable = False
    try:
        source, arrival = float(source), float(arrival)
        if math.isfinite(source) and math.isfinite(arrival):
            age = float(now_wall) - arrival
            usable = math.isfinite(age) and 0.0 <= age <= MAP_CLOCK_MAX_WALL_AGE_S
        else:
            source = arrival = None
    except (ValueError, TypeError):
        source = arrival = None
    return {"source_time_s": source, "arrival_wall_s": arrival,
            "clock_wall_age_s": age, "usable": usable,
            "scope": "latest received /clock callback, not physics-now",
            "clock_extrapolated": False}


def _bounded_map_callback_pump(state, *, spin_once, node, clock=None):
    """最多非阻塞轮询八次，将回调数据暂存。"""
    before = int(state.get("callback_count", 0))
    begin = _monotonic_now(clock)
    for _ in range(MAP_CALLBACK_PUMP_LIMIT):
        spin_once(node, timeout_sec=0.0)
    end = _monotonic_now(clock)
    return {"spin_calls": MAP_CALLBACK_PUMP_LIMIT,
            "callback_count": int(state.get("callback_count", 0)) - before,
            "max_spin_calls": MAP_CALLBACK_PUMP_LIMIT, "timeout_sec": 0.0,
            "wall_duration_s": end - begin, "started_wall_s": begin,
            "finished_wall_s": end}


def _consume_fixed_cloud_batch(pending, consume):
    """隔离待消费批次与新到数据。"""
    batch = tuple(pending)
    pending.clear()
    waiting = consume(batch)
    newly_received = len(pending)
    pending[:0] = waiting
    return {"batch_count": len(batch), "waiting_count": len(waiting),
            "received_during_batch": newly_received, "pending_count": len(pending)}


def _operator_map_free_policy(cloud_semantics, requested="auto"):
    """依据点云来源与物理射线原点证据选择自由空间策略。"""
    if requested not in ("auto", "floor", "rays", "both", "none"):
        raise ValueError("unknown operator map free mode: %r" % (requested,))
    if cloud_semantics == "lio_deskewed_map":
        reason = "deskewed_cloud_without_physical_lidar_ray_origin_contract"
        if requested in ("rays", "both"):
            raise ValueError(
                "lio_deskewed_map cannot safely satisfy free mode %r: %s; "
                "use auto, floor or none" % (requested, reason)
            )
        effective = "floor" if requested == "auto" else requested
    else:
        reason = None
        effective = "both" if requested == "auto" else requested
    return {"requested": requested, "effective": effective,
            "ray_carving_disabled_reason": reason}


def _ingest_deskewed_cloud(
    message, arrival_wall, accumulator, state, args, *, count=True, clock=None
):
    """把已准入的地图坐标去畸变点云写入占据图。"""
    from embodied_navigation.simulation.dynanav.rtx_deskewed_perception import (
        DeskewedCloudError,
    )

    free_policy = _operator_map_free_policy(
        "lio_deskewed_map", getattr(args, "free_mode", "auto")
    )
    state["free_space_policy"] = free_policy
    now_write = _monotonic_now(clock)
    verdict, reason, detail = _cloud_admission(
        message, arrival_wall, state, args, now_write, accumulator
    )
    if verdict != "ok":
        return {
            "accepted": False,
            "reasons": [reason],
            "admission_rejected": True,
            "admission_detail": dict(
                detail,
                reason=reason,
                decision_wall_s=now_write,
                admission_stage="pre_add_frame",
            ),
        }
    stamp_ns = int(detail["cloud_stamp_ns"])
    stamp_s = stamp_ns * 1e-9
    pose = state["lio_poses"][stamp_ns]
    try:
        points_map, dropped, marker = _decode_native_deskewed_cloud(message)
    except DeskewedCloudError as error:
        return {
            "accepted": False,
            "reasons": ["cloud_payload_not_native"],
            "admission_detail": {
                "reason": "cloud_payload_not_native",
                "error": str(error),
                "decision_wall_s": now_write,
            },
        }
    sim_age = None if state["clock"] is None else state["clock"] - stamp_s
    wall_age = time.perf_counter() - float(arrival_wall)
    receipt = accumulator.add_frame(
        points_map,
        frame="map",
        cloud_stamp_s=stamp_s,
        pose=pose["map_pose"],
        pose_stamp_s=stamp_s,
        sim_age_s=sim_age,
        wall_age_s=wall_age,
        arrival_wall_s=float(arrival_wall),
        pose_arrival_wall_s=pose["arrival_wall_s"],
        pose_source=args.pose_source,
        cloud_source=args.cloud_topic,
        note="native_deskewed_lio_full_cloud frame=map; same integer stamp pair",
        free_mode=free_policy["effective"],
    )
    receipt["admission"] = dict(
        detail,
        decision_wall_s=now_write,
        admission_stage="pre_add_frame",
        dropped_nonfinite=dropped,
        deskew_marker=marker,
    )
    receipt["pair_contract"] = dict(detail["pair"])
    receipt["free_space_policy"] = dict(free_policy)
    # 每个获准帧保留同阶段精确配对的证据。
    state["last_pair_contract"] = dict(detail["pair"])
    if count:
        state["frames"] = state.get("frames", 0) + 1
        state["last"] = receipt
        if receipt.get("accepted"):
            state["accepted"] = state.get("accepted", 0) + 1
        else:
            state["rejected"] = state.get("rejected", 0) + 1
    return receipt


def verify_cloud_frame(declared_frame, expected_frame):
    """核对声明的坐标系与消息头。"""
    declared = "" if declared_frame is None else str(declared_frame).strip()
    expected = "" if expected_frame is None else str(expected_frame).strip()
    if not expected:
        raise ValueError("expected sensor frame must be given")
    if declared != expected:
        raise ValueError(
            "point cloud frame " + repr(declared) + " does not match the expected "
            "sensor frame " + repr(expected) + "; refusing to relabel it"
        )
    return declared


def _authoritative_sim_clock(state):
    """仅当样本仍新鲜时返回仿真源时钟。"""
    clock = state.get("clock")
    arrival = state.get("clock_arrival_wall")
    if clock is None:
        return None, "no_clock_topic_sample"
    try:
        clock_value = float(clock)
        arrival_value = float(arrival)
    except (TypeError, ValueError):
        return None, "clock_sample_unreadable"
    if not (math.isfinite(clock_value) and math.isfinite(arrival_value)):
        return None, "clock_sample_not_finite"
    age = time.perf_counter() - arrival_value
    if age < 0.0 or age > MAP_CLOCK_MAX_WALL_AGE_S:
        return None, "clock_sample_stale"
    return clock_value, "current_clock_sample"


def _operator_grid_source_contract(args, state, snapshot):
    """独立记录配置话题、观测来源与配对证据。"""
    return {
        "cloud_topic": args.cloud_topic,
        "odometry_topic": args.odometry_topic,
        "pose_source": args.pose_source,
        "snapshot_sources": dict(snapshot.get("sources") or {}),
        "cloud_input_semantics": state.get("cloud_semantics"),
        "deskewed_stage": state.get("deskewed_stage"),
        "free_space_policy": dict(state.get("free_space_policy") or {}),
        "last_pair": (
            None if state.get("last_pair_contract") is None
            else dict(state["last_pair_contract"])
        ),
    }


OPERATOR_GRID_MAX_CELLS = 200000


def _export_operator_grid(
    accumulator,
    level_index,
    level_z,
    export_dir,
    *,
    event,
    written_wall_s,
    map_frame,
    odometry_map_frame,
    source_clock_used,
    source_clock_note,
    frontier,
    partial,
    source_contract=None,
    max_cells=OPERATOR_GRID_MAX_CELLS,
):
    """导出单层的实际观测格与清单。"""
    import hashlib

    import numpy as np

    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    grid = accumulator.grid_for(level_index)
    if grid is None:
        cells = {}
    else:
        occupied_count, free_count = grid.counts()
        total = int(occupied_count) + int(free_count)
        if total > int(max_cells):
            raise ValueError(
                "operator grid export refuses {} cells (limit {}); the export is "
                "bounded instead of allocating an unbounded file".format(
                    total, int(max_cells)
                )
            )
        cells = grid.cells()
    keys = sorted(cells)
    int32_max = 2 ** 31 - 1
    for key in keys:
        if not (-int32_max - 1 <= int(key[0]) <= int32_max and -int32_max - 1 <= int(key[1]) <= int32_max):
            raise ValueError("cell index outside int32 range: %r" % (key,))
        if int(cells[key]) not in (0, 1):
            raise ValueError("unexpected cell code %r at %r" % (cells[key], key))
    ix = np.asarray([key[0] for key in keys], dtype=np.int32)
    iy = np.asarray([key[1] for key in keys], dtype=np.int32)
    code = np.asarray([int(cells[key]) for key in keys], dtype=np.int32)
    base_name = "level_%+.2f_%s" % (float(level_z), event)
    npz_path = export_dir / (base_name + ".npz")
    manifest_path = export_dir / (base_name + ".json")
    import tempfile
    import os

    with tempfile.NamedTemporaryFile(dir=str(export_dir), delete=False) as handle:
        np.savez(handle, ix=ix, iy=iy, code=code)
        temporary = Path(handle.name)
    os.replace(temporary, npz_path)
    digest = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    free = int(np.count_nonzero(code == 0))
    occupied = int(np.count_nonzero(code == 1))
    resolution = float(accumulator.resolution_m)
    sources = dict(source_contract or {})
    if (sources.get("cloud_input_semantics") == "lio_deskewed_map"
            and sources.get("deskewed_stage") == "LIO"):
        source_note = "native deskewed LIO map-frame clouds plus same-stage LIO poses"
    else:
        source_note = "measured point clouds plus estimator poses (modality/stage not inferred)"
    manifest = {
        "schema": "operator_grid_export/v1",
        "event": event,
        "written_wall_s": float(written_wall_s),
        "source_clock_used": source_clock_used,
        "source_clock_note": source_clock_note,
        "map_frame": map_frame,
        "odometry_map_frame": odometry_map_frame,
        "level_index": int(level_index),
        "level_z_m": float(level_z),
        "resolution_m": resolution,
        "classification_floor_z_m": accumulator._level_floor_z.get(level_index),
        "cell_arrays": "ix, iy, code (int32, one row per observed cell)",
        "code_semantics": {"0": "free", "1": "occupied", "-1": "unknown, never written as free"},
        "counts": {"free": free, "occupied": occupied, "total": int(code.size), "unknown": "not_exported"},
        "bounds": {
            "min_ix": int(ix.min()) if ix.size else None,
            "max_ix": int(ix.max()) if ix.size else None,
            "min_iy": int(iy.min()) if iy.size else None,
            "max_iy": int(iy.max()) if iy.size else None,
            "note": "cell indices at resolution_m; the export is not cropped",
        },
        "coverage_area_m2": float(code.size) * resolution * resolution,
        "provenance": (
            "operator occupancy from " + source_note
            + " in the local estimator frame; not a FAST-LIVO Laser_map dump "
            "and not a global loop-closed map"
        ),
        "source_contract": sources,
        "free_space_semantics": {
            "free_mode": sources.get("free_space_policy", {}).get(
                "effective", accumulator.free_mode),
            "policy": dict(sources.get("free_space_policy") or {}),
            "free_is_traversability_certificate": False,
            "note": (
                "FREE may represent a floor return or a projected sensor ray, "
                "depending on free_mode; it does not certify continuous ground "
                "support, robot footprint clearance or a safe path. Unknown "
                "cells remain unobserved. Independent motion gates still apply."
            ),
        },
        "partial": bool(partial),
        "frontier": {
            "actionable": None if frontier is None else frontier.get("actionable"),
            "reasons": None if frontier is None else list(frontier.get("reasons") or []),
        },
        "pose_marker": None,
        "pose_marker_note": "no robot pose marker is drawn; the export contains cells only",
        "npz_sha256": digest,
        "npz_path": str(npz_path),
    }
    atomic_write_json(manifest_path, manifest, indent=2)
    return {"npz": str(npz_path), "manifest": str(manifest_path), "sha256": digest,
            "counts": manifest["counts"], "resolution_m": resolution}


def _write_operator_map_snapshots(accumulator, out_dir, args, state, *, event):
    """写出所有层的快照和清单。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    levels = {}
    now_sim_s, sim_clock_note = _authoritative_sim_clock(state)
    for level_index, level_z in accumulator.levels:
        snapshot = accumulator.snapshot(
            level_index,
            frontier_limit=args.frontier_limit,
            now_sim_s=now_sim_s,
        )
        path = out_dir / ("level_%+.2f.json" % level_z)
        atomic_write_json(path, snapshot)
        frontier = snapshot.get("frontier", {})
        entry = {
            "path": str(path),
            "actionable": frontier.get("actionable"),
            "reasons": frontier.get("reasons"),
            "cells": frontier.get("returned_cells"),
            "level_z_m": snapshot.get("level_z_m"),
            "accumulated_frames": snapshot.get("accumulated_frames"),
        }
        export_dir = getattr(args, "export_grid", None)
        if export_dir is not None:
            try:
                entry["grid_export"] = _export_operator_grid(
                    accumulator,
                    level_index,
                    level_z,
                    export_dir,
                    event=event,
                    written_wall_s=time.time(),
                    map_frame=accumulator.map_frame,
                    odometry_map_frame=state.get("odometry_map_frame"),
                    source_clock_used=now_sim_s,
                    source_clock_note=sim_clock_note,
                    frontier=frontier,
                    partial=event != "operator_map_accumulated",
                    source_contract=_operator_grid_source_contract(args, state, snapshot),
                )
            except Exception as error:  # noqa: BLE001 - diagnostic must not break the map
                entry["grid_export_error"] = str(error)
        levels["%+.2f" % level_z] = entry
    manifest = {
        "event": event,
        "written_wall_s": time.time(),
        "cloud_topic": args.cloud_topic,
        "odometry_topic": args.odometry_topic,
        "sensor_frame": args.sensor_frame,
        "base_frame": args.base_frame,
        "pose_source": args.pose_source,
        "free_space_policy": dict(state.get("free_space_policy") or {}),
        "extrinsic_sha256": accumulator.extrinsic.sha256,
        "source_clock_used": now_sim_s,
        "pose_frame_contract": {
            "base_frame": args.base_frame,
            "accepted": state.get("pose_frame_accepted"),
            "rejected": state.get("pose_frame_rejected"),
            "last_note": state.get("pose_frame_note"),
            "odometry_map_frame": state.get("odometry_map_frame"),
            "frame_rejections": state.get("frame_rejections"),
            "frame_rejection_reason": state.get("frame_rejection_reason"),
            "cloud_input_semantics": state.get("cloud_semantics", "sensor"),
            "pose_wait_rejections": state.get("pose_wait_rejections"),
            "last_pose_wait_rejection": state.get("last_pose_wait_rejection"),
            "pending_overflow_rejections": state.get("pending_overflow_rejections"),
            "admission_rejections": state.get("admission_rejections"),
            "last_cloud_rejection": state.get("last_cloud_rejection"),
        },
        "source_clock_note": sim_clock_note,
        "callback_pump": {"limit": MAP_CALLBACK_PUMP_LIMIT,
                          "latest_main": state.get("last_main_pump"),
                          "latest_fixed_batch": state.get("last_fixed_batch"),
                          "callbacks_only_cache_measurements": True},
        "deskewed_pair_contract": (
            None
            if state.get("cloud_semantics") != "lio_deskewed_map"
            else {
                "stage": state.get("deskewed_stage"),
                "cloud_topic": args.cloud_topic,
                "pose_topic": args.odometry_topic,
                "exact_integer_stamp_pair": True,
                "interpolation_allowed": False,
                "cloud_enters_map_as": "frame=map (no second transform)",
                "pair_transform": "T_map_imu published by FAST-LIVO2; T_map_base = T_map_imu @ inv(T_base_imu) once",
                "last_pair": state.get("last_pair_contract"),
                "source_binary": state.get("source_binary_identity"),
            }
        ),
        "cloud_frame_declared": state["declared_frame"],
        "cloud_frame_mismatch": state["frame_mismatch"],
        "frames": state["frames"],
        "accepted_frames": state["accepted"],
        "rejected_frames": state["rejected"],
        "last_frame": state["last"],
        "levels": levels,
        "output_dir": str(out_dir),
        "ground_truth_used": args.pose_source == "simulation_truth",
        "path_length_is_not_coverage": True,
        "snapshot_is_partial_until_final": event != "operator_map_accumulated",
        "note": (
            "operator aid from the live SLAM point cloud and the measured "
            "estimator pose, with an explicit sensor->base extrinsic and "
            "stamp pairing; never a navigation input for the base"
        ),
    }
    atomic_write_json(out_dir / "latest.json", manifest)
    return manifest


def _map_pose_from_odometry(pose, frame_id, child_frame_id, *, base_frame, imu_mount):
    """校验里程计坐标系并返回基座位姿或拒绝原因。"""
    if not isinstance(frame_id, str) or not frame_id.strip():
        return None, "odometry_map_frame_unlabelled"
    if not isinstance(child_frame_id, str) or not child_frame_id.strip():
        return None, "odometry_child_frame_unlabelled"
    if child_frame_id == base_frame:
        return np.asarray(pose, dtype=float), "child_frame_is_base"
    if child_frame_id != "go2_imu":
        return None, "odometry_child_frame_not_base:" + child_frame_id
    if imu_mount is None:
        return None, "imu_pose_without_measured_imu_mount"
    mount = np.asarray(imu_mount, dtype=float).reshape(-1)
    if mount.shape != (3,) or not np.isfinite(mount).all():
        return None, "imu_mount_invalid"
    pose = np.asarray(pose, dtype=float)
    conversion = np.eye(4)
    conversion[:3, 3] = -mount
    return pose @ conversion, "imu_pose_converted_with_measured_imu_mount"


# 允许迟到的位姿在新鲜度窗口内配对，消费前仍需检查原始时间。
CLOUD_PENDING_MAX_WALL_S = 0.5
MAP_CLOUD_MAX_SIM_AGE_S = 0.25
MAP_CLOUD_MAX_WALL_AGE_S = 0.5
MAP_PAIR_MAX_DT_S = 0.10
CLOUD_PENDING_MAX_COUNT = 64


def _ingest_odometry(message, accumulator, state, args, arrival_wall):
    """校验坐标系后将实测里程计写入地图。"""
    from embodied_navigation.simulation.dynanav.operator_map import (
        transform_from_position_quaternion,
    )

    stamp = message_stamp_s(message)
    pose = transform_from_position_quaternion(
        [
            message.pose.pose.position.x,
            message.pose.pose.position.y,
            message.pose.pose.position.z,
        ],
        [
            message.pose.pose.orientation.x,
            message.pose.pose.orientation.y,
            message.pose.pose.orientation.z,
            message.pose.pose.orientation.w,
        ],
    )
    frame_id = message.header.frame_id
    child_frame_id = message.child_frame_id
    expected = state.get("odometry_map_frame")
    if expected is not None and frame_id != expected:
        state["frame_rejections"] = state.get("frame_rejections", 0) + 1
        state["frame_rejection_reason"] = "odometry_map_frame_changed:" + str(frame_id)
        accumulator.mark_untrusted(
            "odometry_map_frame_changed", source=str(frame_id)
        )
        return False
    map_pose, note = _map_pose_from_odometry(
        pose,
        frame_id,
        child_frame_id,
        base_frame=args.base_frame,
        imu_mount=args.imu_mount,
    )
    state["pose_frame_note"] = note
    if map_pose is None:
        state["pose_frame_rejected"] = state.get("pose_frame_rejected", 0) + 1
        state["frame_rejection_reason"] = note
        accumulator.mark_untrusted(note, source=str(child_frame_id))
        return False
    state["odometry_map_frame"] = frame_id
    if state.get("pair_required"):
        # 去畸变点云只与该精确时戳的同阶段位姿配对。
        _store_lio_pose(state, message, map_pose, arrival_wall)
    stamps = state.setdefault("pose_stamps", [])
    stamps.append(float(stamp))
    del stamps[:-200]
    state["pose_frame_accepted"] = state.get("pose_frame_accepted", 0) + 1
    accumulator.add_pose(
        stamp,
        map_pose,
        pose_source=args.pose_source,
        arrival_wall_s=arrival_wall,
    )
    return True


def _ingest_cloud(
    message, arrival_wall, accumulator, state, args, *, count=True, clock=None
):
    """以传感器坐标系输入原始点云。"""
    if state.get("cloud_semantics") == "lio_deskewed_map":
        return _ingest_deskewed_cloud(
            message, arrival_wall, accumulator, state, args, count=count, clock=clock
        )
    declared_frame = message.header.frame_id
    state["declared_frame"] = declared_frame
    try:
        declared_frame = verify_cloud_frame(declared_frame, args.sensor_frame)
    except ValueError as error:
        state["frame_mismatch"] = str(error)
        state["frames"] = state.get("frames", 0) + 1
        state["rejected"] = state.get("rejected", 0) + 1
        state["frame_rejection_reason"] = "cloud_frame_mismatch"
        accumulator.mark_untrusted("cloud_frame_mismatch", source=str(declared_frame))
        return None
    points = cloud_to_xyz(message)
    # 解码完成后再读时钟；跨过期限的点云不能写入。
    now_write = _monotonic_now(clock)
    verdict, reason, detail = _cloud_admission(
        message, arrival_wall, state, args, now_write, accumulator
    )
    if verdict != "ok":
        return {
            "accepted": False,
            "reasons": [reason],
            "admission_rejected": True,
            "admission_detail": dict(
                detail,
                reason=reason,
                decision_wall_s=now_write,
                admission_stage="post_decode",
            ),
        }
    cloud_stamp = message_stamp_s(message)
    sim_age = None if state["clock"] is None else state["clock"] - cloud_stamp
    receipt = accumulator.add_frame(
        points,
        frame="sensor",
        cloud_stamp_s=cloud_stamp,
        sim_age_s=sim_age,
        wall_age_s=time.perf_counter() - arrival_wall,
        arrival_wall_s=arrival_wall,
        pose_source=args.pose_source,
        cloud_source=args.cloud_topic,
        note="ros_cloud_frame=" + str(declared_frame),
    )
    receipt["admission"] = dict(
        detail, decision_wall_s=now_write, admission_stage="pre_add_frame"
    )
    if count:
        state["frames"] = state.get("frames", 0) + 1
        state["last"] = receipt
        if receipt.get("accepted"):
            state["accepted"] = state.get("accepted", 0) + 1
        else:
            state["rejected"] = state.get("rejected", 0) + 1
    return receipt


def _monotonic_now(clock):
    """读取注入的时钟或系统单调时钟。"""
    return float(clock() if callable(clock) else time.perf_counter())


def _cloud_admission(message, arrival_wall, state, args, now_wall, accumulator=None):
    """写入前给出待处理点云的准入结果和依据。"""
    if state.get("cloud_semantics") == "lio_deskewed_map":
        return _deskewed_cloud_admission(message, arrival_wall, state, args, now_wall)
    declared = None if message.header is None else message.header.frame_id
    try:
        verify_cloud_frame(declared, args.sensor_frame)
    except ValueError as error:
        return "reject", "cloud_frame_mismatch", {"error": str(error), "declared_frame": declared}
    stamp = message_stamp_s(message)
    if not math.isfinite(stamp):
        return "reject", "cloud_stamp_invalid", {"cloud_stamp_s": stamp}
    try:
        arrival = float(arrival_wall)
        now = float(now_wall)
    except (TypeError, ValueError):
        return "reject", "arrival_invalid", {"arrival_wall_s": arrival_wall}
    if not (math.isfinite(arrival) and math.isfinite(now)):
        return "reject", "arrival_invalid", {"arrival_wall_s": arrival, "now_wall_s": now}
    if arrival > now + 2e-6:
        return "reject", "arrival_in_future", {"arrival_wall_s": arrival, "now_wall_s": now}
    wall_age = now - arrival
    if wall_age > MAP_CLOUD_MAX_WALL_AGE_S:
        return "reject", "cloud_wall_expired", {"wall_age_s": wall_age}
    now_sim, clock_note = _authoritative_sim_clock(state)
    if now_sim is None:
        return "reject", "sim_clock_unavailable", {"clock_note": clock_note}
    sim_age = now_sim - stamp
    if sim_age < -2e-6:
        return "reject", "cloud_source_in_future", {"sim_age_s": sim_age, "cloud_stamp_s": stamp}
    if sim_age > MAP_CLOUD_MAX_SIM_AGE_S:
        return "reject", "cloud_sim_expired", {"sim_age_s": sim_age, "cloud_stamp_s": stamp}
    detail = {
        "wall_age_s": wall_age,
        "sim_age_s": sim_age,
        "cloud_stamp_s": stamp,
        "clock_note": clock_note,
    }
    if accumulator is not None:
        pairing = accumulator.preview_pose_pair(stamp)
        detail["pair_ok"] = bool(pairing.ok)
        detail["pair_dt_s"] = pairing.dt_s
        detail["pair_interpolated"] = bool(pairing.interpolated)
        if not pairing.ok:
            if wall_age < min(CLOUD_PENDING_MAX_WALL_S, MAP_CLOUD_MAX_WALL_AGE_S):
                return "wait_pose", "awaiting_pose_pair", detail
            return "reject", "pose_pair_deadline", detail
    return "ok", None, detail


def _sanitize_for_json(value):
    """将非有限数换成空值以供严格 JSON 编码。"""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _sanitize_for_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(item) for item in value]
    return value


def _write_consumption_receipt(path, record):
    """记录一次已完成的点云消费。"""
    if path is None:
        return
    import json as _json

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = _json.dumps(_sanitize_for_json(record), allow_nan=False)
    with open(target, "a", encoding="utf-8") as handle:
        handle.write(payload + "\n")


def _retry_pending_clouds(
    pending, accumulator, state, args, now_wall=None, clock=None, receipt_path=None
):
    """在几何写入前逐条复核点云准入。"""
    # 生产路径逐条读取实际单调时钟。
    if clock is None:
        clock = time.perf_counter
    remaining = []
    for message, arrival_wall in pending:
        # 前一条记录的解码可能耗尽本条记录的有效期。
        now = _monotonic_now(clock)
        verdict, reason, detail = _cloud_admission(
            message, arrival_wall, state, args, now, accumulator
        )
        if verdict == "wait_pose":
            if len(remaining) >= CLOUD_PENDING_MAX_COUNT:
                verdict, reason = "reject", "pending_overflow"
            else:
                remaining.append((message, arrival_wall))
                continue
        if verdict == "reject":
            state["frames"] = state.get("frames", 0) + 1
            state["rejected"] = state.get("rejected", 0) + 1
            if reason == "cloud_frame_mismatch":
                state["frame_rejection_reason"] = "cloud_frame_mismatch"
                accumulator.mark_untrusted(
                    "cloud_frame_mismatch", source=str(detail.get("declared_frame"))
                )
            elif reason == "pose_pair_deadline":
                state["pose_wait_rejections"] = state.get("pose_wait_rejections", 0) + 1
                state["last_pose_wait_rejection"] = dict(
                    detail, reason=reason, arrival_wall_s=float(arrival_wall)
                )
            elif reason == "pending_overflow":
                state["pending_overflow_rejections"] = (
                    state.get("pending_overflow_rejections", 0) + 1
                )
                state["last_pose_wait_rejection"] = dict(
                    detail, reason=reason, arrival_wall_s=float(arrival_wall)
                )
            else:
                state["admission_rejections"] = state.get("admission_rejections", 0) + 1
            state["last_cloud_rejection"] = dict(
                detail, reason=reason, arrival_wall_s=float(arrival_wall)
            )
            _write_consumption_receipt(
                receipt_path,
                {
                    "cloud_source_stamp_s": detail.get("cloud_stamp_s", message_stamp_s(message)),
                    "arrival_wall_s": float(arrival_wall),
                    "decision_wall_s": now,
                    "admission_stage_rejected": True,
                    "reason": reason,
                    "pair_ok": detail.get("pair_ok"),
                    "pair_dt_s": detail.get("pair_dt_s"),
                    "detail": detail,
                },
            )
            state["last_pose_wait_rejection"] = dict(state["last_cloud_rejection"])
            continue
        receipt = _ingest_cloud(
            message,
            arrival_wall,
            accumulator,
            state,
            args,
            count=False,
            clock=clock,
        )
        state["frames"] = state.get("frames", 0) + 1
        state["last"] = receipt
        if receipt is not None and receipt.get("accepted"):
            state["accepted"] = state.get("accepted", 0) + 1
            _write_consumption_receipt(
                receipt_path,
                {
                    "cloud_source_stamp_s": detail.get("cloud_stamp_s"),
                    "arrival_wall_s": float(arrival_wall),
                    "decision_wall_s": (receipt.get("admission") or {}).get("decision_wall_s", now),
                    "admission_stage": (receipt.get("admission") or {}).get("admission_stage"),
                    "admission_stage_rejected": False,
                    "accepted": True,
                    "pair_ok": detail.get("pair_ok"),
                    "pair_dt_s": detail.get("pair_dt_s"),
                    "reasons": [],
                    "floor_evidence": (receipt or {}).get("floor_evidence"),
                    "level_index": (receipt or {}).get("level_index"),
                    "level_z_m": (receipt or {}).get("level_z_m"),
                    "pose_stamp_s": (receipt or {}).get("pose_stamp_s"),
                    "paired_dt_s": (receipt or {}).get("paired_dt_s"),
                    "pairing_interpolated": (receipt or {}).get("pairing_interpolated"),
                    "pairing_bracket": (receipt or {}).get("pairing_bracket"),
                    "classification_floor_z_m": (receipt or {}).get(
                        "classification_floor_z_m"
                    ),
                    "level_floor_anchor_m": (receipt or {}).get("level_floor_anchor_m"),
                },
            )
        else:
            state["rejected"] = state.get("rejected", 0) + 1
            admission_detail = (receipt or {}).get("admission_detail")
            if admission_detail is not None:
                state["last_cloud_rejection"] = dict(admission_detail)
                state["last_pose_wait_rejection"] = dict(admission_detail)
                _write_consumption_receipt(
                    receipt_path,
                    {
                        "cloud_source_stamp_s": admission_detail.get("cloud_stamp_s"),
                        "arrival_wall_s": float(arrival_wall),
                        "decision_wall_s": admission_detail.get("decision_wall_s"),
                        "admission_stage": admission_detail.get("admission_stage"),
                        "admission_stage_rejected": True,
                        "accepted": False,
                        "reason": admission_detail.get("reason"),
                        "pair_ok": admission_detail.get("pair_ok"),
                        "pair_dt_s": admission_detail.get("pair_dt_s"),
                    },
                )
                continue
            state["pose_wait_rejections"] = state.get("pose_wait_rejections", 0) + 1
            state["last_cloud_rejection"] = {
                "cloud_stamp_s": detail.get("cloud_stamp_s"),
                "wall_age_s": detail.get("wall_age_s"),
                "reasons": list((receipt or {}).get("reasons") or []),
                "reason": "pose_pair_rejected",
            }
            _write_consumption_receipt(
                receipt_path,
                {
                    "cloud_source_stamp_s": detail.get("cloud_stamp_s"),
                    "arrival_wall_s": float(arrival_wall),
                    "decision_wall_s": now,
                    "admission_stage_rejected": False,
                    "accepted": False,
                    "pair_ok": detail.get("pair_ok"),
                    "pair_dt_s": detail.get("pair_dt_s"),
                    "reasons": list((receipt or {}).get("reasons") or []),
                    "floor_evidence": (receipt or {}).get("floor_evidence"),
                    "level_index": (receipt or {}).get("level_index"),
                },
            )
    return remaining


def _cmd_map(args):
    """用实时定位点云和实测位姿累计操作端地图。"""
    from embodied_navigation.simulation.dynanav.operator_map import validate_map_cloud_source

    validate_map_cloud_source(args.cloud_topic)
    mailbox = mailbox_for(args.run_dir, args.mailbox)
    run_dir = mailbox.parent
    cloud_semantics = getattr(args, "cloud_semantics", "sensor_imu") or "sensor_imu"
    if cloud_semantics not in ("sensor_imu", "lio_deskewed_map"):
        raise ValueError("unknown cloud semantics: %r" % (cloud_semantics,))
    free_policy = _operator_map_free_policy(
        cloud_semantics, getattr(args, "free_mode", "auto")
    )
    roles = None
    source_identity = _source_binary_identity(getattr(args, "binary_prefix", None))
    if cloud_semantics == "lio_deskewed_map":
        from embodied_navigation.simulation.dynanav.rtx_deskewed_perception import (
            verify_topic_roles,
        )

        # 去畸变全量云须与同阶段激光惯导位姿配对。
        roles = verify_topic_roles(args.cloud_topic, args.odometry_topic)
        if args.imu_mount is None:
            raise ValueError(
                "lio_deskewed_map requires the measured --imu-mount "
                "(IMU origin in the base frame); T_map_base is never guessed"
            )
    if args.extrinsic_translation is None:
        raise ValueError(
            "explicit sensor->base extrinsic is required "
            "(use --extrinsic-translation and --extrinsic-quaternion); "
            "no calibration is guessed"
        )
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import PointCloud2

    from embodied_navigation.simulation.dynanav.operator_map import (
        Extrinsic,
        OccupancyAccumulator,
        transform_from_position_quaternion,
    )

    extrinsic = Extrinsic(
        translation=[float(value) for value in args.extrinsic_translation],
        quaternion_xyzw=[float(value) for value in args.extrinsic_quaternion],
        sensor_frame=args.sensor_frame,
        base_frame=args.base_frame,
    )
    accumulator = OccupancyAccumulator(
        extrinsic=extrinsic,
        resolution_m=args.resolution,
        free_mode=free_policy["effective"],
    )
    state = {
        "free_space_policy": free_policy,
        "cloud_semantics": cloud_semantics,
        "deskewed_stage": None if roles is None else roles["stage"],
        "pair_required": cloud_semantics == "lio_deskewed_map",
        "lio_poses": {},
        "source_binary_identity": source_identity,
        "source_binary_sha256": (
            None if source_identity is None else source_identity.get("core_sha256")
        ),
        "last_pair_contract": None,
        "clock": None,
        "clock_arrival_wall": None,
        "pose_frame_accepted": 0,
        "pose_frame_rejected": 0,
        "pose_frame_note": None,
        "odometry_map_frame": None,
        "frame_rejections": 0,
        "frame_rejection_reason": None,
        "pose_wait_rejections": 0,
        "last_pose_wait_rejection": None,
        "pose_stamps": [],
        "admission_rejections": 0,
        "pending_overflow_rejections": 0,
        "last_cloud_rejection": None,
        "frames": 0,
        "accepted": 0,
        "last": None,
        "rejected": 0,
        "frame_mismatch": None,
        "declared_frame": None,
    }
    pending = []

    def on_odometry(message):
        state["callback_count"] = state.get("callback_count", 0) + 1
        _ingest_odometry(message, accumulator, state, args, time.perf_counter())

    def on_cloud(message):
        state["callback_count"] = state.get("callback_count", 0) + 1
        pending.append((message, time.perf_counter()))

    def on_clock(message):
        state["callback_count"] = state.get("callback_count", 0) + 1
        state["clock"] = message.clock.sec + message.clock.nanosec * 1e-9
        state["clock_arrival_wall"] = time.perf_counter()

    rclpy.init()
    node = rclpy.create_node("dsh_explore_map_accumulator")
    try:
        node.create_subscription(
            Odometry, args.odometry_topic, on_odometry, qos_profile_sensor_data
        )
        node.create_subscription(
            PointCloud2, args.cloud_topic, on_cloud, qos_profile_sensor_data
        )
        node.create_subscription(Clock, args.clock_topic, on_clock, qos_profile_sensor_data)
        deadline = None if args.duration == 0 else time.perf_counter() + args.duration
        out_dir = Path(args.out) if args.out else run_dir / "operator_map"
        # 首次快照前即可能写消费回执，先建立目录。
        out_dir.mkdir(parents=True, exist_ok=True)
        interval = float(getattr(args, "snapshot_interval", 0.0) or 0.0)
        last_snapshot = time.perf_counter()
        state["pump_callbacks"] = lambda: _bounded_map_callback_pump(
            state, spin_once=rclpy.spin_once, node=node, clock=time.perf_counter,
        )
        while deadline is None or time.perf_counter() < deadline:
            state["last_main_pump"] = state["pump_callbacks"]()
            if not pending and not state["last_main_pump"]["callback_count"]:
                # 非阻塞轮询没有数据时才等待。
                rclpy.spin_once(node, timeout_sec=0.05)
            state["last_fixed_batch"] = _consume_fixed_cloud_batch(
                pending,
                lambda batch: _retry_pending_clouds(
                    batch, accumulator, state, args, clock=time.perf_counter,
                    receipt_path=out_dir / "cloud_consumption.jsonl",
                ),
            )
            if interval > 0 and time.perf_counter() - last_snapshot >= interval:
                # 运行期间定期保存地图供操作员选择下一航点。
                _write_operator_map_snapshots(
                    accumulator, out_dir, args, state, event="operator_map_partial"
                )
                last_snapshot = time.perf_counter()
        out_dir = Path(args.out) if args.out else run_dir / "operator_map"
        summary = _write_operator_map_snapshots(
            accumulator, out_dir, args, state, event="operator_map_accumulated"
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    finally:
        # 收到终止信号时，运行上下文可能已经关闭。
        try:
            node.destroy_node()
        finally:
            try:
                rclpy.shutdown()
            except Exception:  # noqa: BLE001 - already shut down by a signal
                pass


def _add_wait_options(parser):
    """配置动作等待参数与退出码说明。"""
    parser.add_argument(
        "--wait",
        action="store_true",
        help=(
            "wait for this action's structured result; exit 0 done, "
            "1 rejected/failed, 2 timeout (see exit codes)"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="seconds to wait with --wait (default: 20)",
    )


def build_parser():
    """构建操作端命令行解析器。"""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--run-dir", type=Path, help="experiment run directory", default=argparse.SUPPRESS
    )
    common.add_argument(
        "--mailbox",
        type=Path,
        help="mailbox directory override",
        default=argparse.SUPPRESS,
    )
    common.add_argument(
        "--run-id",
        help="run id override (defaults to run dir name)",
        default=argparse.SUPPRESS,
    )
    parser = argparse.ArgumentParser(
        description=CLI_DESCRIPTION,
        parents=[common],
        epilog=EXIT_CODE_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    heartbeat = subparsers.add_parser(
        "heartbeat", help="refresh operator liveness", parents=[common]
    )
    heartbeat.add_argument("--loop", action="store_true")
    heartbeat.add_argument("--interval", type=float, default=1.0)
    heartbeat.add_argument("--duration", type=float, default=600.0)
    heartbeat.set_defaults(handler=_cmd_heartbeat)

    goto = subparsers.add_parser("goto", help="submit one waypoint", parents=[common])
    goto.add_argument("--x", type=float, required=True)
    goto.add_argument("--y", type=float, required=True)
    goto.add_argument("--z", type=float, required=True)
    goto.add_argument("--reverse", action="store_true", help="native_route only: follow the segment backwards while facing away from its bearing")
    goto.add_argument("--ttl", type=float, default=30.0)
    goto.add_argument("--pose-source", default="lio_estimate")
    goto.add_argument("--preempt", action="store_true", help="preempt active/queued actions immediately")
    goto.add_argument("--action-epoch", type=int, default=None, help="monotonic action epoch gate")
    _add_wait_options(goto)
    goto.set_defaults(handler=_cmd_goto)

    yaw = subparsers.add_parser(
        "yaw", help="in-place scan turn", parents=[common]
    )
    heading = yaw.add_mutually_exclusive_group(required=True)
    heading.add_argument("--delta-deg", type=float)
    heading.add_argument("--target-deg", type=float)
    yaw.add_argument("--frame-id", help="Required map frame for --target-deg")
    yaw.add_argument("--ttl", type=float, default=30.0)
    yaw.add_argument("--pose-source", default="lio_estimate")
    yaw.add_argument("--preempt", action="store_true", help="preempt active/queued actions immediately")
    yaw.add_argument("--action-epoch", type=int, default=None, help="monotonic action epoch gate")
    _add_wait_options(yaw)
    yaw.set_defaults(handler=_cmd_yaw)

    maneuver = subparsers.add_parser(
        "maneuver", help="short bounded body-frame local move", parents=[common]
    )
    maneuver.add_argument("--forward", type=float, default=0.0)
    maneuver.add_argument("--lateral", type=float, default=0.0)
    maneuver.add_argument("--yaw-rate", type=float, default=0.0)
    maneuver.add_argument("--duration", type=float, required=True)
    maneuver.add_argument("--ttl", type=float, default=15.0)
    maneuver.add_argument("--pose-source", default="lio_estimate")
    maneuver.add_argument("--preempt", action="store_true", help="preempt active/queued actions immediately")
    maneuver.add_argument("--action-epoch", type=int, default=None, help="monotonic action epoch gate")
    _add_wait_options(maneuver)
    maneuver.set_defaults(handler=_cmd_maneuver)

    scan = subparsers.add_parser(
        "scan", help="turn in place and snapshot observations", parents=[common]
    )
    scan.add_argument("--steps", type=int, default=4)
    scan.add_argument("--step-deg", type=float, default=90.0)
    scan.add_argument("--timeout-per-step", type=float, default=20.0)
    scan.add_argument("--settle-s", type=float, default=1.0)
    scan.add_argument("--ttl", type=float, default=30.0)
    scan.add_argument("--pose-source", default="lio_estimate")
    scan.set_defaults(handler=_cmd_scan)

    for action in ("cancel", "stop"):
        simple = subparsers.add_parser(
            action, help=action + " the current waypoints", parents=[common]
        )
        simple.add_argument("--action-epoch", type=int, default=None, help="monotonic action epoch gate")
        _add_wait_options(simple)
        simple.set_defaults(handler=_cmd_simple(action))

    observe = subparsers.add_parser(
        "observe", help="read the observation bundle", parents=[common]
    )
    observe.add_argument("--receipts", type=int, default=8)
    observe.add_argument("--full", action="store_true")
    observe.set_defaults(handler=_cmd_observe)

    mapping = subparsers.add_parser(
        "map", help="operator-side occupancy snapshot", parents=[common]
    )
    mapping.add_argument("--cloud-topic", default="/dynanav/lidar_filtered")
    mapping.add_argument("--odometry-topic", "--odom-topic", dest="odometry_topic", required=True)
    mapping.add_argument("--clock-topic", default="/clock")
    mapping.add_argument("--pose-source", default="lio_estimate")
    mapping.add_argument("--sensor-frame", default="go2_imu")
    mapping.add_argument("--base-frame", default="go2_base")
    mapping.add_argument(
        "--imu-mount",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help=(
            "measured IMU origin in the base frame (metres); required only when "
            "the odometry child frame is go2_imu, so T_map_base is computed once "
            "instead of labelling an IMU pose as the base pose"
        ),
    )
    mapping.add_argument("--extrinsic-translation", type=float, nargs=3)
    mapping.add_argument(
        "--extrinsic-quaternion", type=float, nargs=4, default=[0.0, 0.0, 0.0, 1.0]
    )
    mapping.add_argument(
        "--free-mode", choices=("auto", "floor", "rays", "both", "none"),
        default="auto",
        help="auto uses floor endpoints for lio_deskewed_map and legacy both "
        "for sensor_imu; LIO rays/both are refused without a physical ray-origin contract",
    )
    mapping.add_argument("--resolution", type=float, default=0.05)
    mapping.add_argument("--duration", type=float, default=10.0,
                         help="Wall seconds to collect; 0 runs until launcher cleanup")
    mapping.add_argument(
        "--snapshot-interval",
        type=float,
        default=2.0,
        help="seconds between partial operator-map snapshots; 0 writes only at exit",
    )
    mapping.add_argument("--frontier-limit", type=int, default=200)
    mapping.add_argument(
        "--export-grid",
        type=Path,
        default=None,
        help="optional directory for real operator grid cell exports (.npz plus "
        "JSON manifest); default off, read-only diagnostic",
    )
    mapping.add_argument("--out", type=Path)
    mapping.add_argument(
        "--cloud-semantics",
        choices=("sensor_imu", "lio_deskewed_map"),
        default="sensor_imu",
        help=(
            "sensor_imu keeps the legacy sensor-frame raw-cloud path; "
            "lio_deskewed_map consumes FAST-LIVO2 native deskewed "
            "/cloud_registered_full with the same-stage /aft_mapped_to_init pose "
            "(exact integer stamp pair, no interpolation)"
        ),
    )
    mapping.add_argument(
        "--binary-prefix",
        default=None,
        help="native build prefix whose core/mapping sha256 are recorded in every receipt",
    )
    mapping.set_defaults(handler=_cmd_map)
    return parser


def main(argv=None):
    """执行命令并返回协议约定的退出码。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    # 子命令两侧的可选选择器可能未进入参数对象。
    args.run_dir = getattr(args, "run_dir", None)
    args.mailbox = getattr(args, "mailbox", None)
    args.run_id = getattr(args, "run_id", None)
    if args.mailbox is None and args.run_dir is None:
        parser.error("either --run-dir or --mailbox is required")
    try:
        return args.handler(args)
    except (FileNotFoundError, ValueError, PermissionError) as error:
        print(json.dumps({"error": type(error).__name__, "message": str(error)}))
        return EXIT_USAGE
