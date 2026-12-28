"""已接收航点的单段避险策略。只凭本体观测撤销，不代选目标、发速度或判定通行。"""

from __future__ import annotations

from dataclasses import dataclass
import json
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
            inside &= xy[:, :1] * np.sign(self.requested[0]) >= -.08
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


def associate(previous, centers, arc, dt):
    """只采用互为近邻且时间相隔足够短的估计。相对速度包含实际步态与请求差，不能作为人的身份或真值速度。"""
    if not .075 < dt < .25 or not len(previous) or not len(centers):
        return {}
    x, y, theta = arc.offsets(dt)
    c, s = math.cos(theta), math.sin(theta)
    expected = (previous - (x, y)) @ np.array([[c, -s], [s, c]])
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
        matches = associate(self.centers, centers, arc, (stamp-(self.stamp or stamp))/NS)
        moving, velocity = [], []
        for i, (j, v) in matches.items():
            if j in self.recent and v @ self.recent[j] > .21 and np.linalg.norm(v-self.recent[j]) < 1.25:
                moving.append(centers[i])
                velocity.append((v+self.recent[j])/2)
        self.centers, self.stamp = centers, stamp
        self.recent = {i: v for i, (_, v) in matches.items()}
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


def watch_leg(run: Path, seq: int, *, wall_s: float = 180., backend_pose=False):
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
            return record(**result, **evidence, samples=sample_count)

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
                    if decision:
                        return cancel(decision=decision, measured_ns=policy.stamp, requested=leg["requested"])
                if time.monotonic() - last_view > 2.:
                    # 同步观测丢失时放弃本段并交还操作者，不授权替代目标。
                    return cancel(decision=dict(reason="lost_view"), last_measured_ns=policy.stamp)
                time.sleep(.035)
        finally:
            go2.close()
