"""离线读取原生接触、姿态与到达记录。只供评测使用，不能作为导航端口。"""

from collections import Counter
from pathlib import Path

import numpy as np

from embodied_navigation.common.geometry import quaternion_matrix
from embodied_navigation.common.runtime_io import load_json
from embodied_navigation.simulation.dynanav.experiment_summary import navigation_metrics
from .rtx_audit import source_rows
from .urbanverse import STREET_SURFACES


SUPPORT = (*STREET_SURFACES, "/Root/GroundPlane/CollisionPlane")


def contacts_without_floor(summary):
    """按非地面场景碰撞体归组，不把每个物理步或每条腿计为一次新事故。"""
    contacts = {}
    for pair in summary["pairs"]:
        scene = [path for path in pair["colliders"] if not path.startswith("/World/Go2/")]
        for path in scene:
            if path in SUPPORT:
                continue
            row = contacts.setdefault(path, dict(headers=0, first_s=pair["first_physics_s"],
                                                 last_s=pair["last_physics_s"], max_impulse=0.0, pairs=0))
            row["pairs"] += 1
            row["headers"] += pair["header_count"]
            row["first_s"] = min(row["first_s"], pair["first_physics_s"])
            row["last_s"] = max(row["last_s"], pair["last_physics_s"])
            row["max_impulse"] = max(row["max_impulse"], pair["max_point_impulse_norm"])
    return contacts


def confirmed_observation(request, review):
    """收件箱写入、对应代次的终止接收与原生停车必须同时有证据。"""
    if request is None or review["navigation"]["stopped_and_parked_reported"] is not True:
        return False
    return any(all(row.get(k) == request[k] for k in ("run_id", "seq", "action_epoch"))
               and row.get("run_continues") is False for row in review["stop_receipts"])


def patrol_termination(capture, request, review):
    """区分提前人工停车与到时申请停车。保留最后一段未达的客观结果。"""
    source = "measured_deadline"
    if request is None:
        source = "operator"
        path = capture / "interactive/request.json"
        if path.is_file():
            last = load_json(path)
            # 原生人工终止可以省略动作代次。此时以受理该请求的回执为准。
            if last.get("action") == "stop" and last.get("run_id") == capture.name:
                for ack in review["stop_receipts"]:
                    if ack["seq"] == last["seq"]:
                        request = dict(run_id=last["run_id"], seq=last["seq"],
                                       action_epoch=last.get("action_epoch", ack["action_epoch"]))
    return dict(stop_request=request, stop_source=source if request is not None else None,
                patrol_stop_confirmed=confirmed_observation(request, review))


def review_native_motion(native: Path):
    """分别列出传感器估计、仅在离线评分可见的基座运动以及不可混用的业务结果。"""
    capture = native / "capture"
    result = load_json(capture / "result.json")
    backend = load_json(native / "backend_status.json")
    # 纯等待的有限录制可能从未收到航点，不能补写到达记录。
    log = capture / "interactive/receipts.jsonl"
    receipt = list(source_rows(log)) if log.exists() else []
    submitted = [x["seq"] for x in receipt if x["event"] == "waypoint_accepted"]
    reached = [x["seq"] for x in receipt if x["event"] == "waypoint_reached"]
    failed = {x["seq"]: x.get("reason") for x in receipt if x["event"] == "waypoint_failed"}
    turns = [{k: r[k] for k in ("seq", "event", "action_epoch", "reason", "target_yaw_rad",
                                 "actual_yaw_rad", "yaw_error_rad") if k in r}
             for r in receipt if r["event"] in {"yaw_accepted", "yaw_complete", "yaw_failed"}]
    frames = list(source_rows(capture / "policy_frames.jsonl"))
    state = np.array([row["native_state64"] for row in frames])
    command = np.array([row["actual_command"] for row in frames])
    # 基座速度在本体系。实际平面速度投影到水平面，以免误用竖向落地速度。
    rot = np.array([quaternion_matrix(*q / np.linalg.norm(q)) for q in state[:, 4:8]])
    velocity = np.einsum("ijk,ik->ij", rot, state[:, 8:11])
    speed = np.linalg.norm(velocity[:, :2], axis=1)
    tilt = np.rad2deg(np.arccos(np.clip(rot[:, 2, 2], -1, 1)))
    moved = np.linalg.norm(np.diff(state[:, 1:3], axis=0), axis=1)
    first = last = None
    yaw_holds = Counter()
    for row in source_rows(capture / "interactive_waypoint_control.jsonl"):
        if row.get("phase") == "yaw" and row.get("status") == "hold":
            yaw_holds[row["reason"]] += 1
        if row.get("distinct_measurement") and row.get("aligned_position_xyz_m") is not None:
            last = dict(position_xyz_m=row["aligned_position_xyz_m"], yaw_rad=row["aligned_yaw_rad"],
                        source_s=row["odom_stamp_s"], frame=row["frame_id"])
            if first is None:
                first = last
    pairs = result["contact_pair_summary"]
    surfaces = sorted({path for pair in pairs["pairs"] for path in pair["colliders"] if path in SUPPORT})
    # 用尽运动预算时原生记录可以没有停车字段，保留未知状态并单列失败原因。
    termination = navigation_metrics(result)
    return dict(end_reason=termination["end_reason"], navigation=termination,
                transport_receipts="native/capture/interactive/receipts.jsonl" if receipt else None,
                simulation_s=result["last_imu_clock_check"]["physics_s"], wall_loop_s=result["loop_wall_seconds"],
                accepted=submitted, reached=reached, failed=failed, delivery_proof=None,
                yaw_receipts=turns, yaw_hold_ticks=dict(yaw_holds),
                pose_sources=sorted({row["navigation_pose_source"] for row in frames}),
                stop_ack=any(x["event"] == "stop_accepted" for x in receipt),
                stop_receipts=[x for x in receipt if x["event"] == "stop_accepted"],
                scene_animation=result.get("scene_animation"),
                backend=dict(adopted=backend["adopted"], loops=backend["loops"], keyframes=backend["keyframes"],
                             travel_m=backend["stats"]["travel_m"], last_error=backend.get("last_error")),
                first_estimate=first, last_estimate=last,
                estimated_xy_displacement_m=float(np.linalg.norm(
                    np.subtract(last["position_xyz_m"][:2], first["position_xyz_m"][:2]))) if last else None,
                physics=dict(
                    measured_horizontal_peak_mps=float(speed.max()), forward_command_peak_mps=float(abs(command[:, 0]).max()),
                    base_xy_path_m=float(moved.sum()), max_tilt_deg=float(tilt.max()),
                    min_base_z_m=float(state[:, 3].min()), max_abs_yaw_rate_rad_s=float(abs(state[:, 13]).max()),
                    pair_evictions=pairs["pair_evictions"], non_floor_colliders=contacts_without_floor(pairs),
                    support_colliders=surfaces,
                    contact_contract_validated=result["contact_contract_validated"],
                    report_only=result["contact_observation"]["body_contact_report_only"]))
