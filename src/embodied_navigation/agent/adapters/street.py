"""社区的两个独立入口。回放只读同步观测，在线运动复用原生 Go2 邮箱。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from embodied_navigation.agent.adapters.dynanav_adapter import DynaNavAdapter
from embodied_navigation.agent.contracts.world import LocomotionActuatorPort, SensorPerceptionPort
from embodied_navigation.perception.street import StreetMeasurement, lio_measurement, local_slice, street_measurement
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


class StreetGo2:
    """仅绑定原生在线邮箱。预占、取消、停机都走原有序列号和动作代次。"""

    def __init__(self, capture: Path, *, backend_pose: bool = False):
        self._source, self._frame = ("backend_corrected", "map") if backend_pose else ("livo_post_vio", "dynanav_lio_map")
        self._native = DynaNavAdapter(capture, pose_source=self._source)
        self._sensors: SensorPerceptionPort = self._native
        self._motion: LocomotionActuatorPort = self._native

    def read_observation(self) -> dict[str, Any] | None:
        obs = self._sensors.read_observation()
        if not obs or not obs.get("pose"):
            return None
        pose = obs["pose"]
        if pose.get("source") != self._source or obs.get("pose_source", self._source) != self._source:
            raise ValueError("只接收本场次指定的估计位姿")
        if pose.get("position_xyz_m") is None or pose.get("yaw_rad") is None:
            return None
        if pose.get("map_frame") != self._frame or pose.get("sensor_frame") != "go2_imu":
            raise ValueError("当前观测坐标系与原生惯导不符")
        position = np.asarray(pose["position_xyz_m"], dtype=float)
        yaw = float(pose["yaw_rad"])
        if position.shape != (3,) or not np.isfinite(position).all() or not np.isfinite(yaw):
            raise ValueError("原生位姿必须给出有限三维坐标及航向")
        return dict(pose=dict(position_xyz_m=position.tolist(), yaw_rad=yaw, fresh=pose.get("fresh") is True,
                              source=self._source, map_frame=self._frame, sensor_frame="go2_imu",
                              stamp_ns=int(pose["stamp_ns"])), action_epoch=self._native.action_epoch)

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

    def submit_stop(self):
        return self._native.submit_stop()

    def close(self):
        self._native.close()


def stop_after_observation(capture: Path, *, until_s: float, backend_pose: bool = False):
    """驻足采集只按新鲜估计的传感器时间申请终止。提交后由外层停止轮询并独立核对回执。"""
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
