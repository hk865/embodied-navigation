"""按原生视觉后里程计到达时刻触发。传给求解器的窗口只含已经收到的实测量。"""

from __future__ import annotations

import numpy as np

from embodied_navigation.common.geometry.rigid import inverse_transform
from embodied_navigation.common.runtime_io import load_json

from embodied_navigation.localization_mapping.continuous_surface.observations import (
    PHASE,
    Rays,
    Observation,
    recent_ticks,
    causal_knots,
    sample_scan,
    installation,
    exposure_pose,
)

from visits import VISITS

__all__ = (
    "Observation", "PHASE", "Rays", "RecordedStream", "causal_knots", "installation",
    "packet_before", "recent_ticks", "sample_scan",
)


def packet_before(events, stamp, cutoff):
    """仅关联已抵达的同戳数据。时钟浮点秒往返可能差一纳秒。"""
    prefix = events[:np.searchsorted(events[:, 2], cutoff, side="right")]
    j = np.searchsorted(prefix[:, 0], stamp-1)
    if j < len(prefix) and abs(int(prefix[j, 0])-stamp) <= 1:
        return prefix[j]
    return None


class RecordedStream:
    """文件只存储输入流。求解器每次调用只收到单个 Observation。"""

    def __init__(self, source, run, visit):
        self.root = source/VISITS[visit]/"sensors"
        self.clock = dict(np.load(run/"streams"/visit/"arrivals.npz"))
        for rows in self.clock.values():
            if np.any(np.diff(rows[:, [0, 2]], axis=0) <= 0):
                raise ValueError("输入 topic 内出现乱序或重复，先恢复记录端事件顺序")
        with np.load(self.root/"post_vio_odometry.npz") as native:
            np.testing.assert_array_equal(native["stamp_ns"], self.clock["post"][:, 0])
            self.body = native["poses"]
        with np.load(self.root/"imu.npz") as imu:
            np.testing.assert_array_equal(imu["stamp_ns"], self.clock["imu"][:, 0])
            self.imu = imu["samples"]
        mount = load_json(self.root/"mount.json")
        self.T_body_camera, self.lever, self.intrinsics = installation(mount)

    def frame(self, i, budget):
        """按事件到达次序构造指定帧的观测，并限制参与求解的光束数。"""
        stamp, _, event = map(int, self.clock["post"][i])
        native = self.body[i]
        empty = Observation(stamp, native, self.T_body_camera, None, None, None, "initial", -1, event)
        if i < 3:
            return empty
        span = slice(i-3, i+1)
        times = recent_ticks(self.clock["post"][span, 0])
        if times is None:
            return Observation(stamp, native, self.T_body_camera, None, None, None, "gap", -1, event)
        knots, latest = causal_knots(times, self.body[span], self.clock["imu"], self.imu, event)
        if knots is None:
            return Observation(stamp, native, self.T_body_camera, None, None, None, "imu", -1, event)
        end = int(times[-1])
        optical = exposure_pose(knots @ self.T_body_camera, 3)
        extrinsic = inverse_transform(native) @ optical
        photo = packet_before(self.clock["camera"], end, event)
        image = None
        if photo is not None:
            latest = max(latest, int(photo[2]))
            image = self.root/"rgb"/f"{photo[0]}.png"
        if not budget:
            return Observation(stamp, native, extrinsic, image, None, None, "prediction", latest, event)
        scan = packet_before(self.clock["laser"], end, event)
        if scan is None:
            return Observation(stamp, native, extrinsic, image, None, None, "scan", latest, event)
        latest = max(latest, int(scan[2]))
        with np.load(self.root/"raw"/f"{end}.npz") as packet:
            fit, check = sample_scan(packet, times, knots, native, self.lever, i, budget)
        return Observation(stamp, native, extrinsic, image, fit, check, "ready", latest, event)
