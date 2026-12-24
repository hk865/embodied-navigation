"""只在终端停车后评分。分别核对源时间轨迹、控制实际读到的位姿、指令和物理结果。"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from embodied_navigation.common.geometry.rigid import pose_from_xyz_yaw, wrap_angle
from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from embodied_navigation.localization_mapping.backend.evaluation import load_truth_stream
from physical_audit import rows
from pose_eval import trajectory
from score_feedback import position_mm


def summary(values):
    """汇总指定样本集合的误差分布。"""
    if not len(values):
        return None
    x = np.asarray(values, dtype=float)
    return dict(count=len(x), mean=float(x.mean()), rms=float(np.sqrt((x*x).mean())),
                p50=float(np.median(x)), p95=float(np.percentile(x, 95)), peak=float(x.max()))


def measured_positions(stamps, poses, times, positions):
    """按整数纳秒核实控制器实际消费，禁止用最近邻解释掉帧或跨话题错配。"""
    indices = np.searchsorted(stamps, times)
    if np.any(indices >= len(stamps)) or not np.array_equal(stamps[indices], times):
        raise ValueError("控制日志中的时间戳不属于该估计流")
    np.testing.assert_allclose(poses[indices, :3, 3], positions, rtol=0., atol=1.e-9)
    return indices


def yaw(poses):
    """从位姿序列提取偏航角。"""
    return np.arctan2(poses[:, 1, 0], poses[:, 0, 0])


def heading_errors(states, actual):
    """按同一个主值区间计算偏航差的绝对值，避免跨越正负半周时误报。"""
    return np.abs(np.degrees(np.angle(np.exp(1j*(yaw(states)-yaw(actual))))))


def paired_stats(stream, state, actual, times, moving, turning):
    """只使用原封不动的同戳伴随估计，不重新选取可见样本，也不模拟另一个控制器。"""
    idx = np.searchsorted(stream["stamp_ns"], times)
    np.testing.assert_array_equal(stream["stamp_ns"][idx], times)
    other = stream["poses"][idx]
    now = position_mm(state, actual)
    peer = position_mm(other, actual)
    return dict(moving_mm=summary(peer[moving]), control_time_mm=summary(peer),
                moving_heading_deg=summary(heading_errors(other[moving], actual[moving])),
                turning_heading_deg=summary(heading_errors(other[turning], actual[turning])),
                fraction_lower_moving=float(np.mean(peer[moving] < now[moving])))


def moving_selection(actual, sim, task):
    """只统计相邻控制记录间水平速度大于每秒十分之一米的航点动作。"""
    moved = np.linalg.norm(np.diff(actual[:, :2, 3], axis=0), axis=1) > .1*np.diff(sim)
    return np.r_[False, moved] & task


def control_stats(records, stream, truth, anchor, lever, peer=None):
    """按控制实际消费的位姿与时间戳统计误差和时效。"""
    sim = np.array([q["current_sim_s"] for q in records])
    times = np.rint([q["odom_stamp_s"]*1.e9 for q in records]).astype(np.int64)
    pos = np.asarray([q["aligned_position_xyz_m"] for q in records])
    indices = measured_positions(stream["stamp_ns"], stream["poses"], times, pos)
    state = stream["poses"][indices]
    actual_yaw = np.asarray([q["aligned_yaw_rad"] for q in records])
    np.testing.assert_allclose(np.angle(np.exp(1j*(actual_yaw-yaw(state)))), 0., rtol=0., atol=1.e-9)
    actual = anchor @ truth.interpolate(sim) @ lever
    fix = anchor @ truth.interpolate(times*1.e-9) @ lever
    errors = position_mm(state, actual)
    age = (sim-times*1.e-9)*1000
    phase = np.asarray([q["phase"] for q in records])
    task = np.isin(phase, ("cruise", "brake", "planning"))
    moving = moving_selection(actual, sim, task)
    turning = phase == "yaw"
    degrees = heading_errors(state, actual)
    reasons = Counter(q["reason"] for q in records)
    info = dict(estimated_age_ms=summary(age), control_time_mm=summary(errors),
                stamp_time_mm=summary(position_mm(state, fix)),
                moving_mm=summary(errors[moving]), moving_age_ms=summary(age[moving]),
                moving_heading_deg=summary(degrees[moving]), turning_heading_deg=summary(degrees[turning]),
                goals_mm=summary(errors[task]), goals_age_ms=summary(age[task]),
                yaw_age_ms=summary(age[turning]), reasons=dict(reasons))
    if peer is not None:
        info["peer"] = paired_stats(peer, state, actual, times, moving, turning)
    return info


def intervals(trace, state):
    """提取指定状态连续出现的区间，保留中途断点。"""
    matches = np.flatnonzero(trace["state"] == state)
    if not len(matches):
        return []
    blocks = np.split(matches, np.flatnonzero(np.diff(matches)>1)+1)
    return [dict(first=float(trace["stamp"][g[0]]*1.e-9), last=float(trace["stamp"][g[-1]]*1.e-9),
                 count=len(g)) for g in blocks]


def segment_times(records):
    """逐段时间以原生控制器实际进入、退出对应阶段为准，人工选择下一目标的时间不计。"""
    spans = []
    active = None
    for q in records:
        key = ("yaw" if q["phase"] == "yaw" else "goto" if q["phase"] in ("cruise", "planning", "brake") else None)
        if active != key:
            if active:
                spans[-1]["elapsed_s"] = q["current_sim_s"]-spans[-1]["begin"]
                spans[-1]["end_reason"] = q["reason"]
                spans[-1]["end"] = q["current_sim_s"]
            if key:
                spans.append(dict(task=key, begin=q["current_sim_s"], stage=q["stage"], stale=0))
            active = key
        if active:
            spans[-1]["stale"] += int("stale" in str(q["reason"]))
    return spans


def describe_actions(segments, events, records):
    """按原生回执拆出转向有效区间和每个航点的指令耗时。"""
    end = [r for r in events if r["event"] in (
        "waypoint_reached", "waypoint_failed", "yaw_complete", "yaw_failed", "action_cancelled")]
    params = {r["seq"]:r["completion"] for r in events if r["event"] == "yaw_accepted"}
    stamps = np.array([r["current_sim_s"] for r in records])
    if len(segments) != len(end):
        raise ValueError("动作时间和原生结束收据数量不同")
    for seg, event in zip(segments, end):
        seq = seg["seq"] = event["seq"]
        i, j = np.searchsorted(stamps, [seg["begin"], seg["end"]])
        group = records[i:j]
        dt = np.diff(stamps[i:j+1])
        cancel = event["event"] == "action_cancelled"
        if cancel:
            seg.update(result=event["event"], failure=event["reason"])
        if seg["task"] == "goto":
            if not event["event"].startswith("waypoint_") and not (cancel and event["action"] == "goto"):
                raise ValueError("动作时间和航点收据顺序不一致")
            cmd = np.array([r["command"] for r in group])
            # 移动与旋转可能重叠。下列五项按先规划、再制动、再行进的优先级互斥计时。
            phase = np.array([r["phase"] for r in group])
            part = np.select([phase == "planning", phase == "brake", cmd[:, 0] > 0.,
                              np.abs(cmd[:, 2]) > .01], [0, 1, 2, 3], default=4)
            seg["seconds"] = dict(zip(("planning", "brake", "forward", "turn", "other"),
                                      np.bincount(part, weights=dt, minlength=5).tolist()))
            if event["event"] == "waypoint_failed":
                seg["failure"] = event["reason"]
                if event.get("position_xyz_m") is not None:
                    delta = np.subtract(event["position_xyz_m"], event["goal_xyz_m"])
                    seg["last_xy_m"] = float(np.linalg.norm(delta[:2]))
                    seg["last_height_m"] = float(abs(delta[2]))
            continue
        settings = params[seq]
        clear = np.array([r.get("rotation_space", {}).get("status") == "clear" for r in group])
        errors = np.array([abs(wrap_angle(r["target_yaw_rad"]-r["aligned_yaw_rad"]))
                           if r.get("target_yaw_rad") is not None else np.inf for r in group])
        eligible = clear & (errors <= settings["yaw_completion_tolerance_rad"])
        # 此处只能从原生记录计算满足两个必要条件的最长时间。陀螺和独立样本仍以控制回执为准。
        spans = np.diff(np.r_[0, eligible.astype(int), 0])
        durations = stamps[i+np.flatnonzero(spans == -1)]-stamps[i+np.flatnonzero(spans == 1)]
        angle = event.get("yaw_error_rad")
        seg.update(clear_fraction=float(clear.mean()), close_clear_s=float(durations.max(initial=0.)),
                   result=event["event"], dwell_s=event.get("valid_sim_s"),
                   error_deg=None if angle is None else float(np.degrees(abs(angle))))


def endpoint_errors(segments, receipts, truth, origin, lever):
    """在每段动作回执时刻核对真实机身到目标的距离。"""
    goals = [q for q in receipts if q["event"] == "waypoint_reached"]
    reached = [s for s in segments if s["task"] == "goto" and s.get("end_reason") == "waypoint_reached"]
    if len(reached) != len(goals):
        raise ValueError("控制终止时刻和成功收据不一致")
    for leg, event in zip(reached, goals):
        t = leg["begin"]+leg["elapsed_s"]
        actual = (origin @ truth.interpolate([t])[0] @ lever)[:3, 3]
        leg["seq"] = event["seq"]
        leg["xy_mm"] = float(np.linalg.norm(actual[:2]-event["goal_xyz_m"][:2])*1000.)
    return summary([s["xy_mm"] for s in reached])


def rate_accuracy(mission, sensors, feedback, truth, origin, lever):
    """两条预测流以实际发布的同一 IMU 戳评分，单独保留校正年龄。"""
    clocks = np.load(mission/"surface"/"indices.npy")
    t = clocks[:, 0]
    np.testing.assert_array_equal(clocks[:, 1], clocks[:, 2])
    latest = feedback[clocks[:, 1]]
    age = t-latest["stamp"]
    if np.any(age <= -2_500_000) or np.any(age > 250_000_000) or np.any(latest["published"] > clocks[:, 3]):
        raise ValueError("惯性传播使用了未来或过期的锚点")
    actual = origin @ truth.interpolate(t*1.e-9) @ lever
    results = dict(anchor_age_ms=summary(age*1.e-6))
    for name in ("tracking", "inertial"):
        with np.load(sensors/(name+".npz")) as stream:
            np.testing.assert_array_equal(stream["stamp_ns"], t)
            results[name] = summary(position_mm(stream["poses"], actual))
    return results


def scoring(mission, out):
    """停车后独立评估原生轨迹、控制读数、指令及动作结果。"""
    capture = mission/"capture"
    settings = load_json(mission/"configuration"/"surface.json")
    control = settings["control"]
    topic = "post_vio_odometry" if control == "native" else control
    saved = out/"sensors"
    sensor = load_json(saved/"mount.json")
    lever = pose_from_xyz_yaw(sensor["imu_translation_in_base"])
    results = load_json(capture/"result.json")
    records = list(rows(capture/"interactive_waypoint_control.jsonl"))
    if results["ground_truth_navigation"] or not all(q["no_gt_pose_used"] for q in records):
        raise ValueError("混入真值控制")
    events = list(rows(capture/"interactive"/"receipts.jsonl"))
    feedback = np.load(mission/"surface"/"feedback.npz")["trace"]
    data = dict(np.load(out/"survey"/"stream.npz"))
    audit = load_json(out/"scoring"/"audit.json")
    truth = load_truth_stream(capture/"truth_scoring_stream.jsonl")
    target = np.load(out/"scoring"/"truth.npz")["body"]
    origin = np.asarray(audit["anchor"])
    # 另报历史先验本身的坐标系，核查第一帧初始差异影响。
    history = np.load(Path(settings["source"])/"replication"/"evaluation"/"truth.npz")["anchor"]
    in_history = history @ np.linalg.inv(origin) @ target
    exact = [q for q in records if q.get("aligned_position_xyz_m") is not None]
    peer = dict(native="anchor", anchor="post_vio_odometry", inertial="tracking", tracking="inertial")[control]
    with np.load(saved/(topic+".npz")) as stream, np.load(saved/(peer+".npz")) as shadow:
        metrics = control_stats(exact, stream, truth, origin, lever, shadow)
        metrics["peer"].update(topic=peer)
    metrics["frames"] = sorted({(r["frame_id"], r["child_frame_id"]) for r in exact})

    steps = segment_times(records)
    describe_actions(steps, events, records)
    goal_time = sum(s["elapsed_s"] for s in steps if s["task"] == "goto")
    yaw_time = sum(s["elapsed_s"] for s in steps if s["task"] == "yaw")
    endpoint = endpoint_errors(steps, events, truth, origin, lever)
    cmd = np.asarray([q["command"] for q in records])
    stats = load_json(mission/"backend_status.json")
    pauses = [e for e in rows(capture/"simulation_pause.jsonl") if e["event"] == "pause_exit"] if (
        capture/"simulation_pause.jsonl").is_file() else []
    support = intervals(feedback, "support")
    weak = feedback["state"] == "support"
    measured = np.linalg.norm(np.diff(target[:, :2, 3], axis=0), axis=1)
    walking = np.r_[False, measured > .1*np.diff(data["stamp_ns"])*1.e-9]
    errors = {}
    for stage in ("post", "anchor", "final"):
        estimate = data[stage]
        deviations = position_mm(estimate, target)
        errors[stage] = dict(first=trajectory(estimate, target), historical=trajectory(estimate, in_history),
                             walking=summary(deviations[walking]), weak=summary(deviations[weak]))
    shutdown = load_json(mission/"observer"/"shutdown.json")
    lifecycle = (mission/"lifecycle.log").read_text()
    closed = dict(launcher=lifecycle.strip().splitlines()[-1], frontend=shutdown["exit_code"],
                  capture=int((mission/"capture_exit.txt").read_text()),
                  recorder=int((mission.parent/(mission.name+"-input")/"bag.rc").read_text()))
    # 启动器正常收尾也会向观察器发送 SIGTERM。前端是否完成提交要看原生流水线的独立回执。
    pipeline = load_json(mission/"observer"/"fastlivo_debug"/"pipeline_v19_summary.json")
    closed["drained"] = (pipeline["normal_completed"] and not pipeline["pending"] and
                         pipeline["committed"] == pipeline["accepted"])
    closed["clean"] = (closed["launcher"].endswith(" status=0") and closed["drained"] and
                       closed["capture"] == closed["recorder"] == 0 and
                       any(e["event"] == "stop_accepted" for e in events))
    result = dict(mission=mission.name, control=control, input=topic, timing=metrics, segments=steps, exit=closed,
                  prediction=rate_accuracy(mission, saved, feedback, truth, origin, lever),
                  goal_s=goal_time, yaw_s=yaw_time, sim_s=records[-1]["current_sim_s"],
                  by_phase=dict(Counter(q["phase"] for q in records)), checks=dict(Counter(q["reason"] for q in records)),
                  receipts=dict(Counter(q["event"] for q in events)), endpoint_xy_mm=endpoint,
                  max_command=np.abs(cmd).max(axis=0).tolist(), physical=audit["physical"],
                  travel_per_active_s=audit["physical"]["travel_xy_m"]/goal_time,
                  contact_validated=results["contact_contract_validated"], terminal=results["navigation_terminal_request"],
                  backend={k:stats[k] for k in ("loops", "keyframes", "last_error")},
                  pauses=len(pauses), paused_s=sum(q["paused_wall_s"] for q in pauses),
                  frozen=all(q["before"] == q["after"] for q in pauses), pose=errors, support=support,
                  observed=dict(Counter(feedback["state"].tolist())), publish_ms=summary(
                      (feedback["published"]-feedback["arrived"])*1.e-6))
    atomic_write_json(out/"navigation.json", result, indent=2)
    print(mission.name, result["receipts"], round(goal_time, 3), result["frozen"], endpoint)
    print("实际控制采样", len(exact), "行走厘米", round(metrics["moving_mm"]["rms"]/10., 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mission", type=Path)
    parser.add_argument("out", type=Path)
    scoring(**vars(parser.parse_args()))
