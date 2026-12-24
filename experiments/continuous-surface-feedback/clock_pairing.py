"""把三路事件的回执与同采样时刻的 IMU 匹配。两套时钟均按各自的计划时刻求差。"""

import numpy as np
from inertial_support import IMU_PERIOD_NS


def align_events(stream, ns, scheme):
    """按原始序号去掉地图与里程计消息，保留同接收时刻的实际次序。"""
    raw = np.vstack([stream[k] for k in ("imu", "laser", "camera")])
    raw = raw[np.argsort(raw[:, 2])]
    inertial = np.searchsorted(raw[:, 2], stream["imu"][:, 2])
    expected = raw[:, 1]-raw[0, 1]
    if scheme == "imu":
        flag = np.zeros(len(raw), np.int64)
        flag[inertial] = 1
        expected = (np.cumsum(flag)-flag[0])*IMU_PERIOD_NS
    np.testing.assert_array_equal(ns[:, 0], expected)
    return inertial


def sample_times(stamps, targets):
    """舍入到最邻近的物理步，超过半步的缺口保持为空。"""
    index = np.searchsorted(stamps, targets-IMU_PERIOD_NS//2)
    distance = abs(stamps[np.minimum(index, len(stamps)-1)]-targets)
    return np.where(distance < IMU_PERIOD_NS//2, index, -1)


def freshness(stream, ns, raw, scheme):
    """按选定时钟匹配同采样时刻的惯性事件，统计交付时效。"""
    inertial = align_events(stream, ns, scheme)
    anchor = sample_times(stream["imu"][:, 0], raw[:, 0].astype(np.int64))
    keep = anchor >= 0
    ref = ns[inertial[anchor[keep]], 0]
    due, _, done = ns[raw[keep, 1].astype(int)-1].T

    def stats(values):
        return np.percentile(values/1.e6, [50, 95, 99, 100]).tolist()

    return dict(comparable=int(keep.sum()), simultaneous=int((np.diff(due)==0).sum()),
                queued_two=int((done[:-2] > due[2:]).sum()), before_trigger_ms=stats(due-ref),
                from_inertial_ms=stats(done-ref), older_than_period=int((done-ref > 100_000_000).sum()))
