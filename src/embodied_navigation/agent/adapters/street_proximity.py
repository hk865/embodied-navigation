"""已接收航点的单段避险策略。只凭本体观测撤销，不代选目标、发速度或判定通行。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from io import BytesIO
import json
import logging
import math
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import label

from embodied_navigation.agent.adapters.street import StreetGo2
from embodied_navigation.common.runtime_io import load_json
from embodied_navigation.perception.street_observer import NS, observation_folder, read_latest
from embodied_navigation.planning.exploration.visual_map_overlay import GO2_LENGTH_M, GO2_WIDTH_M


@dataclass
class Arc:
    """按当前请求外推短时机身轨迹。激光盲区和未知格始终没有自由空间证明。"""

    requested: tuple[float, float, float]

    def offsets(self, seconds):
        f, l, yaw = self.requested
        angle = yaw * seconds
        # 以区间中点方向和弦长积分平面转弯，直行用同一极限。
        mid = angle / 2
        d = seconds * np.sinc(mid / np.pi)
        x = d * (f * np.cos(mid) - l * np.sin(mid))
        y = d * (f * np.sin(mid) + l * np.cos(mid))
        return x, y, angle

    def intersects(self, xy, velocity, times, extra):
        x, y, angle = self.offsets(times)
        rx = xy[:, :1] + velocity[:, :1] * times - x
        ry = xy[:, 1:] + velocity[:, 1:] * times - y
        a, b = np.cos(angle), np.sin(angle)
        # 雷达量化半格、足部摆动和停车余量合入外廓。只响应运动方向，不因后方静止点阻止向前脱困。
        fore = GO2_LENGTH_M / 2 + .13 + extra
        side = GO2_WIDTH_M / 2 + .145 + extra + .12 * abs(self.requested[0])
        inside = (np.abs(a * rx + b * ry) <= fore) & (np.abs(a * ry - b * rx) <= side)
        if abs(self.requested[0]) > .12:
            direction = np.sign(self.requested[0])
            ahead = xy[:, :1] * direction >= -.08
            primary = inside & ahead
            if not primary.any():
                # 仅补入从背后追过机身再横切到前半区的动点。静止后方点和既有命中不变。
                overtaking = (velocity[:, :1] * direction > abs(self.requested[0])) & ~ahead
                if overtaking.any():
                    primary = inside & overtaking & ((a * rx + b * ry) * direction >= 0.)
            inside = primary
        candidates = np.where(inside)
        if candidates[0].size:
            first = np.argmin(candidates[1])
            i, j = candidates[0][first], candidates[1][first]
            return dict(cell_xy_m=xy[i].tolist(), horizon_s=float(times[j]),
                        relative_speed_mps=float(np.linalg.norm(velocity[i] - self.requested[:2])))
        return None


def groups(points, indices):
    """八邻域局部点团。只跟踪能在相邻测量切片稳定分离的小体积回波。"""
    if not len(points):
        return np.empty((0, 2))
    local = indices - indices.min(axis=0)
    mask = np.zeros(local.max(axis=0) + 1, dtype=bool)
    mask[tuple(local.T)] = True
    ids, count = label(mask, np.ones((3, 3)))
    seen = ids[tuple(local.T)]
    centers = []
    for n in range(1, count + 1):
        part = points[seen == n]
        if len(part) >= 3 and np.max(np.ptp(part, axis=0)) < .95:
            centers.append(np.mean(part, axis=0))
    return np.array(centers).reshape(-1, 2)


def _prior_basis(theta):
    """将上一机身系的行向量转到当前机身系。点先减机身位移，速度只换轴。"""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


def associate(previous, centers, arc, dt):
    """只采用互为近邻且时间相隔足够短的估计。相对速度包含实际步态与请求差，不能作为人的身份或真值速度。"""
    if not .075 < dt < .25 or not len(previous) or not len(centers):
        return {}
    x, y, theta = arc.offsets(dt)
    expected = (previous - (x, y)) @ _prior_basis(theta)
    residuals = centers[:, None] - expected
    distance = np.linalg.norm(residuals, axis=-1)
    back = np.argmin(distance, axis=0)
    return {i: (j, residuals[i, j] / dt) for i, j in enumerate(np.argmin(distance, axis=1))
            if back[j] == i and distance[i, j] < 2.7 * dt}


class ProximityPolicy:
    """回波命中短行程扫掠区域即建议取消，三帧方向一致时也考虑横穿。未知格不参与外推。"""

    def __init__(self):
        self.stamp = None
        self.centers = np.empty((0, 2))
        self.recent = {}
        self.associations = {}

    def evaluate(self, view, requested):
        stamp = view["stamp_ns"]
        if self.stamp is not None and self.stamp >= stamp:
            return None
        grid, step = view["local_occupancy"], view["resolution_m"]
        indices = np.argwhere(grid == 1)
        points = ((np.array(grid.shape) - 1) / 2 - indices) * step
        local = (np.abs(points) < 3.6).all(axis=1)
        xy = points[local]
        arc = Arc(requested)
        centers = groups(xy, indices[local])
        dt = (stamp-(self.stamp or stamp))/NS
        matches = associate(self.centers, centers, arc, dt)
        moving, velocity = [], []
        basis = _prior_basis(requested[2]*dt)
        for i, (j, v) in matches.items():
            if j not in self.recent:
                continue
            # v 已经在当前机身系。只旋转历史速度一次，保持关联存档和下一轮历史的原值。
            prior = self.recent[j] @ basis
            if v @ prior > .21 and np.linalg.norm(v-prior) < 1.25:
                moving.append(centers[i])
                velocity.append((v+prior)/2)
        self.centers, self.stamp = centers, stamp
        self.recent = {i: v for i, (_, v) in matches.items()}
        self.associations = matches
        f, l, yaw = requested
        if math.hypot(f, l) < .025 and abs(yaw) < .02:
            return None
        hit = arc.intersects(xy, np.zeros_like(xy), np.arange(0., 1.401, .05), .08)
        if hit:
            return dict(reason="swept_return", **hit)
        if moving:
            hit = arc.intersects(np.array(moving), np.array(velocity), np.arange(0., 1.251, .05), .31)
            if hit:
                return dict(reason="converging_returns", **hit)
        return None


def _write_trigger(path, samples):
    """每段至多一份测量窗。只在定向撤销完成后编码，关联保持策略当时选中的原值。"""
    measured, control, commands, scale, grids, centers, links = zip(*samples)
    offsets = np.cumsum([0] + [len(row) for row in centers], dtype=np.int32)
    previous = np.full(offsets[-1], -1, dtype=np.int32)
    velocities = np.zeros((offsets[-1], 2), dtype=np.float64)
    for frame, pairs in enumerate(links):
        for i, (j, v) in pairs.items():
            # 前驱是上一帧内的序号。负一表示未关联，负二表示前驱在保留窗外。
            pos = offsets[frame] + i
            previous[pos] = j if frame else -2
            velocities[pos] = v

    # 只存三态原格、双戳、请求与点团证据。以同名逐项收据为判定与撤销结果的唯一来源。
    buffer = BytesIO()
    np.savez(buffer, stamp_ns=measured, control_stamp_ns=control, requested=commands,
             resolution_m=scale, local_occupancy=np.stack(grids), center_offsets=offsets,
             centers_xy_m=np.concatenate(centers), previous_index=previous, velocity_xy_mps=velocities)
    if buffer.tell() > 512 * 1024:
        raise ValueError("单段测量证据超出 512 KiB")
    with path.open("xb") as stream:
        stream.write(buffer.getbuffer())


def watch_leg(run: Path, seq: int, *, wall_s: float = 180., backend_pose=False, archive_trigger=False):
    """仅绑定启动时已接收的一条 goto，返回结果由操作者决定是否继续。"""
    if type(seq) is not int or seq <= 0:
        raise ValueError("需要已接收的正整数航点序号")
    if not math.isfinite(wall_s) or wall_s <= 0:
        raise ValueError("单段墙钟预算须为正")
    folder = observation_folder(run / "measured/egoview")
    summary = folder / "summary.json"
    if summary.is_symlink() or (run / "native").is_symlink():
        raise ValueError("禁止跨场重定向")
    source = load_json(summary)
    if source.get("status") != "observing":
        raise ValueError("本轮只读观测器未在运行")
    started = source.get("started_monotonic_ns")
    if type(started) is not int or started <= 0:
        raise ValueError("观测器启动时戳无效")
    policy = ProximityPolicy()
    go2 = StreetGo2(run / "native/capture", backend_pose=backend_pose)
    began = last_view = time.monotonic()
    receipt = folder.parent / f"proximity-{seq:06d}-{time.monotonic_ns()}.jsonl"
    sample_count = 0
    window = deque(maxlen=5) if archive_trigger else None
    with receipt.open("x", encoding="utf-8") as log:
        def record(**fields):
            log.write(json.dumps(fields, allow_nan=False) + "\n")
            log.flush()
            return fields

        def cancel(**evidence):
            result = go2.cancel_leg(seq)
            if result["status"] == "superseded":
                # 后续序号可能已被拒绝。不能重发并清掉新请求，也不能把写入冲突当作完成。
                after, _ = go2.leg_status(seq)
                result = dict(status=after if after in ("completed", "cancelled", "preempted") else "unconfirmed",
                              status_after_conflict=after)
            final = record(**result, **evidence, samples=sample_count)
            if window:
                try:
                    _write_trigger(receipt.with_suffix(".npz"), window)
                except Exception as exc:
                    # 诊断写入失败不得重发撤销、改判拒绝或覆盖已有收据。
                    logging.getLogger(__name__).warning("未写入单段测量证据 %s，%s", receipt.name, exc)
            return final

        try:
            record(seq=seq, started_monotonic_ns=started, wall_s=wall_s, backend_pose=backend_pose)
            while True:
                state, leg = go2.leg_status(seq)
                elapsed = time.monotonic() - began
                if elapsed >= wall_s:
                    return record(status="expired", samples=sample_count)
                if leg is None and state != "holding":
                    if state != "inactive" or elapsed > 1.:
                        return record(status=state, samples=sample_count)
                    time.sleep(.035)
                    continue
                # 暂停时航点仍可恢复。只等新配对，不使用暂停前的运动请求外推。
                view = read_latest(folder, started_monotonic_ns=started) if leg is not None else None
                # 三路观测内部严格同戳，较新的导航回执仅用于监测时效与读取当前命令。
                if (view and abs(leg["stamp_ns"] - view["stamp_ns"]) <= .30 * NS
                        and (policy.stamp is None or view["stamp_ns"] > policy.stamp)):
                    last_view = time.monotonic()
                    sample_count += 1
                    decision = policy.evaluate(view, leg["requested"])
                    record(**leg, measured_ns=policy.stamp, decision=decision)
                    if window is not None:
                        # 每轮读取独立原格，策略也逐帧替换点团和关联。撤销前只保留测量白名单引用。
                        window.append((policy.stamp, leg["stamp_ns"], leg["requested"], view["resolution_m"],
                                       view["local_occupancy"], policy.centers, policy.associations))
                    if decision:
                        return cancel(decision=decision, measured_ns=policy.stamp, requested=leg["requested"])
                if time.monotonic() - last_view > 2.:
                    # 同步观测丢失时放弃本段并交还操作者，不授权替代目标。
                    return cancel(decision=dict(reason="lost_view"), last_measured_ns=policy.stamp)
                time.sleep(.035)
        finally:
            go2.close()
