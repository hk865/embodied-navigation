"""社区的两个独立入口。回放只读同步观测，在线运动复用原生 Go2 邮箱。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from embodied_navigation.agent.adapters.dynanav_adapter import DynaNavAdapter
from embodied_navigation.agent.contracts.world import LocomotionActuatorPort, SensorPerceptionPort
from embodied_navigation.perception.street import StreetMeasurement, lio_measurement, local_slice, street_measurement
from embodied_navigation.planning.exploration import waypoint_mailbox
from embodied_navigation.visualization.street_bev import observation_packet

__all__ = [
    "StreetMeasurement", "StreetView", "StreetGo2", "lio_measurement", "local_slice", "street_measurement",
    "stop_after_observation",
]


class StreetView:
    """相机和同帧点云的只读端口，不持有场景、路径、目标表或运动接口。"""

    def __init__(self, receive: Callable[[], StreetMeasurement | None]):
        self._receive = receive

    def read_observation(self):
        measurement = self._receive()
        if measurement is None:
            return None
        return observation_packet(measurement)


class _LegReceipts(waypoint_mailbox.ReceiptCursor):
    """每次轮询都核对回执位置，包括正在等待定向撤销确认时。"""

    def poll(self):
        if self.path.parent.is_symlink() or self.path.is_symlink():
            raise ValueError("回执不能重定向")
        return super().poll() if self.path.is_file() else []


class _StreetSession(DynaNavAdapter):
    """同一入口检查读观测和发动作前的邮箱快照，拒绝的数据不能推进动作代次。"""

    def __init__(self, capture: Path, backend_pose: bool):
        if capture.is_symlink():
            raise ValueError("场次目录不能指向另一场采集")
        source, self._frame = ("backend_corrected", "map") if backend_pose else ("livo_post_vio", "dynanav_lio_map")
        super().__init__(capture.resolve(), pose_source=source)
        self._last_stamp = None
        self.leg = self.hold_seq = None
        self.cursor = _LegReceipts(self.mailbox)

    def _sync_leg(self, obs, pose):
        """暂停时只记住独占归属，不复用上条速度，也不将其暴露给普通观测。"""
        self._sync_epoch_from_obs(obs)
        seq = waypoint_mailbox.exclusive_goto(obs, run_id=self.run_id, pose_source=self.pose_source,
                                              action_epoch=self.action_epoch)
        if seq is None:
            return
        if obs["status"] == "hold" and pose.get("fresh") is False:
            self.hold_seq = seq
            return
        command = obs.get("command")
        values = command.get("last_request") if isinstance(command, dict) else None
        if (obs["status"] == "tracking" and pose.get("fresh") is True
                and isinstance(values, list) and len(values) == 3
                and all(type(n) in (int, float) and np.isfinite(n) for n in values)
                and all(abs(v) <= cap for v, cap in zip(values, (1., .05, .15)))):
            self.leg = dict(seq=seq, stamp_ns=pose["stamp_ns"], requested=tuple(values))

    def confirm_cancel(self, seq, cancel_seq, before, timeout_s):
        """只在本次投递后的回执中核对原航点已关闭，而且撤销请求本身已由控制器接受。"""
        answer = self._wait_control_receipt(self.cursor, cancel_seq, {"cancel_accepted"},
                                            since_index=before, timeout_s=timeout_s)

        def matches(row, number):
            return (_local_receipt(row, self.run_id) and type(row.get("seq")) is int and row["seq"] == number
                    and type(row.get("action_epoch")) is int and row["action_epoch"] == self.action_epoch)

        closed = False
        for row in self.cursor.receipts[before:]:
            if (row.get("event") == "action_cancelled" and matches(row, seq) and row.get("action") == "goto"
                    and type(row.get("cancelled_by_seq")) is int and row["cancelled_by_seq"] == cancel_seq):
                closed = True
            if row is answer:
                return closed, row.get("event") == "cancel_accepted" and matches(row, cancel_seq)
        return closed, False

    def read_observation(self) -> dict[str, Any] | None:
        self.leg = self.hold_seq = None
        if self.mailbox.is_symlink() or (self.mailbox / "observation.json").is_symlink():
            raise ValueError("观测邮箱不能重定向")
        obs = waypoint_mailbox.read_observation(self.mailbox)
        if obs is None:
            return None
        # 旧版精简观测没有外层声明。原生邮箱如有声明，必须与绑定场次和内层观测一致。
        if (not isinstance(obs, dict) or obs.get("run_id", self.run_id) != self.run_id
                or obs.get("no_gt_pose_used", True) is not True
                or obs.get("pose_source", self.pose_source) != self.pose_source):
            raise ValueError("拒绝场次、估计来源或真值隔离声明不符的观测")
        if "protocol_version" in obs and not {"run_id", "pose_source", "no_gt_pose_used", "source_ns"} <= obs.keys():
            raise ValueError("原生观测缺少场次、来源或隔离声明")
        pose = obs.get("pose")
        if pose is None:
            return None
        if not isinstance(pose, dict) or pose.get("source") != self.pose_source:
            raise ValueError("只接收本场次指定的估计位姿")
        # 预热、停车及终止阶段允许原生控制器没有可用估计，仍须同步合法动作代次。
        empty = pose.get("position_xyz_m") is None and pose.get("yaw_rad") is None and not pose.get("fresh")
        frames = ((pose.get("map_frame"), self._frame), (pose.get("sensor_frame"), "go2_imu"),
                  (obs.get("frame_id", self._frame), self._frame), (obs.get("child_frame_id", "go2_imu"), "go2_imu"))
        if any(value != expected and not (empty and value is None) for value, expected in frames):
            raise ValueError("当前观测坐标系与原生惯导不符")
        stamp = pose.get("stamp_ns")
        source = obs.get("source_ns", stamp)
        if stamp is None:
            if not empty or source is not None or pose.get("stamp_s") is not None or obs.get("odom_stamp_s") is not None:
                raise ValueError("缺失时戳的观测夹带位姿或来源")
        else:
            if (type(stamp) is not int or stamp < 0 or type(source) is not int or source != stamp
                    or not empty and self._last_stamp is not None and stamp < self._last_stamp):
                raise ValueError("估计时戳倒退或与来源不符")
            for data, key in ((pose, "stamp_s"), (obs, "odom_stamp_s")):
                if key in data:
                    seconds = data[key]
                    if type(seconds) not in (float, int) or not np.isfinite(seconds) or round(seconds*1e9) != stamp:
                        raise ValueError("估计秒数与纳秒时戳不符")
        if empty:
            self._sync_leg(obs, pose)
            return None
        position = np.asarray(pose.get("position_xyz_m"), dtype=float)
        yaw = pose.get("yaw_rad")
        if (position.shape != (3,) or not np.isfinite(position).all()
                or type(yaw) not in (float, int) or not np.isfinite(yaw)):
            raise ValueError("原生位姿必须给出有限三维坐标及航向")
        self._sync_leg(obs, pose)
        self._last_stamp = stamp
        return dict(pose=dict(position_xyz_m=position.tolist(), yaw_rad=float(yaw), fresh=pose.get("fresh") is True,
                              source=self.pose_source, map_frame=self._frame, sensor_frame="go2_imu",
                              stamp_ns=stamp), action_epoch=self.action_epoch)


def _local_receipt(row, run_id):
    return (row.get("run_id") == run_id and type(row.get("protocol_version")) is int
            and row["protocol_version"] == waypoint_mailbox.PROTOCOL_VERSION)


def _leg_outcome(rows, seq, session):
    """仅按同场同代的航点接收和后继回执结算。转向、停车及其它指令的完成不算到达。"""
    epoch = None
    for row in rows:
        if not _local_receipt(row, session.run_id):
            continue
        kind = row.get("event")
        if kind == "terminal":
            return "terminal"
        if type(row.get("seq")) is not int or row["seq"] != seq:
            continue
        current = row.get("action_epoch")
        if kind == "waypoint_accepted":
            if (epoch is not None or row.get("pose_source") != session.pose_source
                    or type(current) is not int or current < 0):
                return "unconfirmed"
            epoch = current
            continue
        if epoch is None:
            continue
        if kind == "action_preempted":
            current = row.get("preempted_action_epoch")
        if type(current) is not int or current != epoch:
            continue
        if kind == "waypoint_reached":
            return "completed"
        if kind in ("action_preempted", "action_cancelled"):
            by = row.get("preempted_by_seq" if kind == "action_preempted" else "cancelled_by_seq")
            if row.get("action") != "goto" or type(by) is not int or by <= seq:
                continue
        elif kind not in ("waypoint_failed", "waypoint_dropped", "waypoint_expired"):
            continue
        return waypoint_mailbox.ACTION_FAILURE_STATUS[kind]
    if epoch is None:
        return "unconfirmed"
    return None if epoch == session.action_epoch else "inactive"


class StreetGo2:
    """仅绑定原生在线邮箱。预占、取消、停机都走原有序列号和动作代次。"""

    def __init__(self, capture: Path, *, backend_pose: bool = False):
        self._native = _StreetSession(Path(capture), backend_pose)
        self._sensors: SensorPerceptionPort = self._native
        self._motion: LocomotionActuatorPort = self._native

    def read_observation(self) -> dict[str, Any] | None:
        return self._sensors.read_observation()

    def submit_goto(self, goal_xyz: Sequence[float], *, preempt=False):
        if preempt:
            return self._native.submit_goto(goal_xyz, preempt=True)
        return self._motion.submit_goto(goal_xyz)

    def submit_turn(self, action: str, *, step_rad: float, preempt=False):
        """由上层固定动作表给出步角，仅委托相对航向请求，旋转净空仍由原生规划器判断。"""
        if action not in ("TURN_LEFT", "TURN_RIGHT") or not 0 < step_rad <= np.pi:
            raise ValueError("转向需要左右动作名和不超过半圈的正步角")
        delta = step_rad if action == "TURN_LEFT" else -step_rad
        return self._native.submit_yaw(delta_yaw_rad=delta, preempt=preempt)

    def submit_cancel(self):
        return self._native.submit_cancel()

    def leg_status(self, seq: int):
        """只给出指定航点的执行状态和本体运动请求，不暴露回执原文。"""
        if type(seq) is not int or seq <= 0:
            raise ValueError("需要已接收的正整数航点序号")
        session = self._native
        session.read_observation()
        outcome = _leg_outcome(session.cursor.poll(), seq, session)
        if outcome:
            return outcome, None
        if session.hold_seq == seq:
            return "holding", None
        if session.leg is None or session.leg["seq"] != seq:
            return "inactive", None
        return "tracking", session.leg

    def cancel_leg(self, seq: int, *, timeout_s: float = 12.):
        """只撤销仍独占邮箱的本段，沿用操作者动作代次。投递、撤销旧段、接收新请求分开核实。"""
        if type(timeout_s) not in (int, float) or not np.isfinite(timeout_s) or timeout_s <= 0.:
            raise ValueError("撤销确认须有有限正数等待时间")
        session = self._native
        status, leg = self.leg_status(seq)
        if leg is None and status != "holding":
            return dict(status=status)
        before = len(session.cursor.receipts)
        try:
            sent = waypoint_mailbox.submit(session.mailbox, action="cancel", run_id=session.run_id,
                                           pose_source=session.pose_source, cancel_if_last=seq,
                                           extra={"action_epoch": session.action_epoch})
        except waypoint_mailbox.LegSuperseded:
            return dict(status="superseded")
        closed, accepted = session.confirm_cancel(seq, sent["seq"], before, timeout_s)
        confirmed = accepted and closed
        return dict(status="cancelled" if confirmed else "unconfirmed", cancel_seq=sent["seq"],
                    stamp_ns=leg["stamp_ns"] if leg else None, accepted=accepted, closed=closed)

    def submit_stop(self):
        return self._native.submit_stop()

    def close(self):
        self._native.close()


def stop_after_observation(capture: Path, *, until_s: float, backend_pose: bool = False):
    """驻足或巡查只按新鲜估计的传感器时间申请终止。提交后由外层停止轮询并独立核对回执。"""
    port = StreetGo2(capture, backend_pose=backend_pose)
    try:
        obs = port.read_observation()
        if not obs or not obs["pose"]["fresh"] or obs["pose"]["stamp_ns"] < round(until_s * 1e9):
            return None
        sent = port.submit_stop()
        return dict(run_id=sent["run_id"], seq=sent["seq"], action_epoch=sent["action_epoch"],
                    observation_ns=obs["pose"]["stamp_ns"])
    finally:
        port.close()
