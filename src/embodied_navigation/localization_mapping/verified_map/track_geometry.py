"""共享前端掩码、局部规划与动态净空使用的世界系轨迹几何。"""

import numpy as np

from .spatial_index import transform_bounds


def track_knots(track, anchor):
    """实测框在锚点系，预测上下界已经在世界系。"""
    bounds = transform_bounds(track.local_box, getattr(anchor, "T_W_K", anchor))
    knots = [(track.measured_ns, *map(np.asarray, bounds))]
    for tick, lower, upper in track.forecast:
        if tick > knots[-1][0]:
            knots.append((tick, np.asarray(lower), np.asarray(upper)))
    return tuple(knots)


def track_box(knots, velocity, stamp):
    """在预测节点间线性插值，超过最后一个节点后沿世界系速度外推。"""
    last, lower, upper = knots[0]
    for tick, lo, hi in knots[1:]:
        if stamp <= tick:
            ratio = (stamp - last) / (tick - last)
            return lower + ratio * (lo - lower), upper + ratio * (hi - upper)
        last, lower, upper = tick, lo, hi
    offset = np.asarray(velocity) * ((stamp - last) * 1e-9)
    return lower + offset, upper + offset


def live_tracks(snapshot):
    """只传输当前时刻已经观测、尚未过期且未被逐出的物体。"""
    now = snapshot.key.as_of_ns
    for track in snapshot.dynamic_tracks:
        if (track.state == "evicted" or track.measured_ns > now or track.available_ns > now
                or (track.valid_until_ns is not None and 0 <= track.valid_until_ns < now)):
            continue
        # 旧的无锚点平面快照使用世界系；已有锚点表时不得错配未解析的局部框。
        anchor = snapshot.anchors.get(track.anchor_id) if snapshot.anchors else np.eye(4)
        if anchor is not None:
            yield track, track_knots(track, anchor)
