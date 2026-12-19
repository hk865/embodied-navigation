"""Wave 2A-2：可插拔中端动态目标聚类、IMM(CV+CTRV) 滤波与 trimmed ICP 跟踪器。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .types import DynamicCluster, DynamicTrackSnapshot


@dataclass
class DynamicTrackerConfig:
    """中端动态目标跟踪器配置。"""

    enabled: bool = True
    read_only: bool = True
    cluster_eps_m: float = 0.45
    min_cluster_points: int = 6
    max_mahalanobis: float = 9.0
    size_weight: float = 0.5
    confirm_hits: int = 3
    min_cumulative_disp_m: float = 0.35
    max_coast_frames: int = 3
    icp_max_iters: int = 8
    icp_trim_ratio: float = 0.8
    stationary_speed_thresh: float = 0.15
    stationary_handoff_s: float = 5.0


class _UnionFind:
    """轻量路径压缩并查集，用于网格哈希欧氏聚类连通分量合并。"""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _cluster_dynamic_indices(
    points_submap: np.ndarray,
    dynamic_mask: np.ndarray,
    support_mask: np.ndarray,
    eps_m: float,
    min_points: int,
) -> list[np.ndarray]:
    """网格哈希加速欧氏连通分量聚类，返回原始点云索引数组列表。"""
    pts = np.asarray(points_submap, dtype=np.float64)
    dyn = np.asarray(dynamic_mask, dtype=bool)
    sup = np.asarray(support_mask, dtype=bool)
    if pts.shape[0] == 0:
        return []

    # 硬排除静态支撑面（地面/斜坡/楼梯），避免把整片地板连通为一个伪动态簇。
    keep = dyn & (~sup) & np.isfinite(pts).all(axis=1)
    idx = np.flatnonzero(keep)
    if idx.size < min_points:
        return []

    p = pts[idx]
    # 取单元边长 eps / sqrt(3)，保证同格内任意两点欧氏距离必 <= eps_m，彻底消除簇内 O(N^2)。
    cell_size = max(float(eps_m) / math.sqrt(3.0), 1e-4)
    coords = np.floor(p / cell_size).astype(np.int64)
    buckets: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for local_i in range(p.shape[0]):
        key = (int(coords[local_i, 0]), int(coords[local_i, 1]), int(coords[local_i, 2]))
        buckets[key].append(local_i)

    uf = _UnionFind(p.shape[0])
    eps_sq = float(eps_m) * float(eps_m)
    for key, members in buckets.items():
        first = members[0]
        for other in members[1:]:
            uf.union(first, other)

    # 覆盖半径 eps 对应的整数邻格偏移（含对角邻域）。
    keys = list(buckets.keys())
    bucket_pts = {k: p[np.asarray(v, dtype=np.int64)] for k, v in buckets.items()}
    offsets = [
        (dx, dy, dz)
        for dx in range(-2, 3)
        for dy in range(-2, 3)
        for dz in range(-2, 3)
        if (dx, dy, dz) > (0, 0, 0)
    ]
    for key in keys:
        cx, cy, cz = key
        ra = buckets[key][0]
        pa = bucket_pts[key]
        for dx, dy, dz in offsets:
            nkey = (cx + dx, cy + dy, cz + dz)
            if nkey not in buckets:
                continue
            rb = buckets[nkey][0]
            if uf.find(ra) == uf.find(rb):
                continue
            pb = bucket_pts[nkey]
            # 先用格内包围盒快速下界剔除，再做精确点对距离检查。
            lo_a, hi_a = pa.min(axis=0), pa.max(axis=0)
            lo_b, hi_b = pb.min(axis=0), pb.max(axis=0)
            gap = np.maximum(np.maximum(lo_a - hi_b, lo_b - hi_a), 0.0)
            if float(np.dot(gap, gap)) > eps_sq:
                continue
            diff = pa[:, None, :] - pb[None, :, :]
            if float(np.min(np.sum(diff * diff, axis=2))) <= eps_sq:
                uf.union(ra, rb)

    groups: dict[int, list[int]] = defaultdict(list)
    for local_i in range(p.shape[0]):
        groups[uf.find(local_i)].append(int(idx[local_i]))

    clusters = [np.asarray(v, dtype=np.int64) for v in groups.values() if len(v) >= min_points]
    clusters.sort(key=lambda arr: (-arr.size, int(arr[0])))
    return clusters


def cluster_dynamic_points(
    points_submap: np.ndarray,
    dynamic_mask: np.ndarray,
    support_mask: np.ndarray,
    eps_m: float = 0.45,
    min_points: int = 6,
) -> list[np.ndarray]:
    """网格哈希加速欧氏连通分量聚类，返回动态目标点云数组列表（硬排除 support_mask）。"""
    pts = np.asarray(points_submap, dtype=np.float64)
    return [
        pts[cidx]
        for cidx in _cluster_dynamic_indices(pts, dynamic_mask, support_mask, eps_m, min_points)
    ]


def deskew_dynamic_cluster_points(
    pts: np.ndarray,
    offsets_ns: np.ndarray | None,
    velocity: np.ndarray,
) -> np.ndarray:
    """按目标估计速度与逐点束时偏移对动态簇点云做帧内运动去畸变。"""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.shape[0] == 0 or offsets_ns is None:
        return arr.copy()
    off = np.asarray(offsets_ns, dtype=np.float64)
    vel = np.asarray(velocity, dtype=np.float64)
    return arr - (off[:, None] * 1e-9) * vel[None, :]


def estimate_cluster_velocity_icp(
    prev_pts: np.ndarray,
    curr_pts: np.ndarray,
    dt_s: float,
    init_delta: np.ndarray | None = None,
    *,
    max_iters: int = 8,
    trim_ratio: float = 0.8,
) -> tuple[np.ndarray, float]:
    """基于 trimmed 平移 ICP 估计动态目标簇的帧间三维速度与配准 RMSE。"""
    p_prev = np.asarray(prev_pts, dtype=np.float64)
    p_curr = np.asarray(curr_pts, dtype=np.float64)
    if p_prev.shape[0] < 3 or p_curr.shape[0] < 3 or not math.isfinite(dt_s) or dt_s <= 1e-6:
        return np.zeros(3, dtype=np.float64), math.inf

    delta = (
        np.zeros(3, dtype=np.float64)
        if init_delta is None
        else np.asarray(init_delta, dtype=np.float64).copy()
    )
    tree = cKDTree(p_curr)
    keep_ratio = float(np.clip(trim_ratio, 0.2, 1.0))
    rmse = math.inf
    for _ in range(max(1, int(max_iters))):
        shifted = p_prev + delta[None, :]
        dists, nn_idx = tree.query(shifted)
        k = max(3, int(math.ceil(dists.size * keep_ratio)))
        k = min(k, dists.size)
        if k < dists.size:
            sel = np.argpartition(dists, k - 1)[:k]
        else:
            sel = np.arange(dists.size)
        step_delta = np.mean(p_curr[nn_idx[sel]] - shifted[sel], axis=0)
        delta += step_delta
        rmse = float(np.sqrt(np.mean(dists[sel] ** 2)))
        if float(np.linalg.norm(step_delta)) < 1e-4:
            break
    return delta / float(dt_s), rmse


class IMMTrackFilter:
    """轻量化双模型（CV + CTRV）交互多模型滤波，兼容低速行人与高速弯道车辆。"""

    def __init__(self, init_pos: np.ndarray, init_vel: np.ndarray | None = None) -> None:
        pos = np.asarray(init_pos, dtype=np.float64).reshape(3)
        vel = np.zeros(3, dtype=np.float64) if init_vel is None else np.asarray(init_vel, dtype=np.float64).reshape(3)
        state0 = np.concatenate((pos, vel))
        # 初帧允许较大速度先验不确定度，使 15 m/s 高速车首帧跳变即可在无 IoU 时完成关联。
        cov0 = np.diag([0.08**2, 0.08**2, 0.08**2, 10.0**2, 10.0**2, 2.0**2])

        self._x = [state0.copy(), state0.copy()]
        self._P = [cov0.copy(), cov0.copy()]
        self._mu = np.array([0.5, 0.5], dtype=np.float64)
        self._PI = np.array([[0.90, 0.10], [0.15, 0.85]], dtype=np.float64)
        self._yaw_rate = 0.0
        self._prev_yaw: float | None = None
        self._H_pos = np.zeros((3, 6), dtype=np.float64)
        self._H_pos[:, :3] = np.eye(3)
        self._R_pos = np.eye(3, dtype=np.float64) * (0.12**2)

    @property
    def state(self) -> np.ndarray:
        return self._mu[0] * self._x[0] + self._mu[1] * self._x[1]

    @property
    def covariance(self) -> np.ndarray:
        mean = self.state
        cov = np.zeros((6, 6), dtype=np.float64)
        for m in range(2):
            diff = self._x[m] - mean
            cov += self._mu[m] * (self._P[m] + np.outer(diff, diff))
        return cov

    @property
    def position(self) -> np.ndarray:
        return self.state[:3].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.state[3:].copy()

    @property
    def mode_probs(self) -> np.ndarray:
        return self._mu.copy()

    def transform_frame(self, rot: np.ndarray, trans: np.ndarray) -> None:
        """将滤波器状态与协方差从上一帧坐标系补偿变换到当前帧坐标系。"""
        R6 = np.zeros((6, 6), dtype=np.float64)
        R6[:3, :3] = rot
        R6[3:, 3:] = rot
        for j in range(2):
            pos_new = rot @ self._x[j][:3] + trans
            vel_new = rot @ self._x[j][3:]
            self._x[j] = np.concatenate((pos_new, vel_new))
            self._P[j] = R6 @ self._P[j] @ R6.T
        if self._prev_yaw is not None:
            yaw_vec = np.array([math.cos(self._prev_yaw), math.sin(self._prev_yaw), 0.0], dtype=np.float64)
            yaw_rot = rot @ yaw_vec
            self._prev_yaw = math.atan2(float(yaw_rot[1]), float(yaw_rot[0]))

    def _ctrv_step(self, x: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """在统一 6D 笛卡尔状态上执行恒定转率弧线外推与线性化雅可比。"""
        px, py, pz, vx, vy, vz = x
        omega = self._yaw_rate
        F = np.eye(6, dtype=np.float64)
        if abs(omega * dt) < 1e-4:
            x_next = np.array([px + vx * dt, py + vy * dt, pz + vz * dt, vx, vy, vz], dtype=np.float64)
            F[0, 3] = dt
            F[1, 4] = dt
            F[2, 5] = dt
            return x_next, F

        s = math.sin(omega * dt)
        c = math.cos(omega * dt)
        nvx = c * vx - s * vy
        nvy = s * vx + c * vy
        inv_w = 1.0 / omega
        npx = px + inv_w * (s * vx - (1.0 - c) * vy)
        npy = py + inv_w * ((1.0 - c) * vx + s * vy)
        npz = pz + vz * dt
        x_next = np.array([npx, npy, npz, nvx, nvy, vz], dtype=np.float64)

        F[0, 3] = s * inv_w
        F[0, 4] = -(1.0 - c) * inv_w
        F[1, 3] = (1.0 - c) * inv_w
        F[1, 4] = s * inv_w
        F[2, 5] = dt
        F[3, 3] = c
        F[3, 4] = -s
        F[4, 3] = s
        F[4, 4] = c
        return x_next, F

    def predict(self, dt_s: float) -> None:
        """执行 IMM 交互混合与双模型状态/协方差预测。"""
        dt = float(dt_s)
        if not math.isfinite(dt) or dt <= 1e-6:
            return

        # 1. 模型概率转移与状态混合。
        c_bar = self._PI.T @ self._mu
        c_bar = np.maximum(c_bar, 1e-9)
        x_mix: list[np.ndarray] = []
        P_mix: list[np.ndarray] = []
        for j in range(2):
            w = (self._PI[:, j] * self._mu) / c_bar[j]
            xm = w[0] * self._x[0] + w[1] * self._x[1]
            Pm = np.zeros((6, 6), dtype=np.float64)
            for i in range(2):
                d = self._x[i] - xm
                Pm += w[i] * (self._P[i] + np.outer(d, d))
            x_mix.append(xm)
            P_mix.append(Pm)

        # 2. CV 模型预测。
        F_cv = np.eye(6, dtype=np.float64)
        F_cv[0, 3] = dt
        F_cv[1, 4] = dt
        F_cv[2, 5] = dt
        q_cv_p = 0.08 * dt * dt
        q_cv_v = 0.45 * dt
        Q_cv = np.diag([q_cv_p, q_cv_p, 0.5 * q_cv_p, q_cv_v, q_cv_v, 0.25 * q_cv_v])
        self._x[0] = F_cv @ x_mix[0]
        self._P[0] = F_cv @ P_mix[0] @ F_cv.T + Q_cv

        # 3. CTRV 模型预测。
        x_ctrv, F_ctrv = self._ctrv_step(x_mix[1], dt)
        q_ct_p = 0.12 * dt * dt
        q_ct_v = 1.6 * dt
        Q_ctrv = np.diag([q_ct_p, q_ct_p, 0.5 * q_ct_p, q_ct_v, q_ct_v, 0.3 * q_ct_v])
        self._x[1] = x_ctrv
        self._P[1] = F_ctrv @ P_mix[1] @ F_ctrv.T + Q_ctrv
        self._mu = c_bar / float(c_bar.sum())

    def mahalanobis_distance(self, pos: np.ndarray) -> float:
        """计算三维位置观测相对当前 IMM 混合预测分布的马氏距离。"""
        z = np.asarray(pos, dtype=np.float64).reshape(3)
        y = z - self.position
        S = self.covariance[:3, :3] + self._R_pos
        try:
            d2 = float(y @ np.linalg.solve(S, y))
        except np.linalg.LinAlgError:
            return math.inf
        return math.sqrt(max(0.0, d2))

    def update(
        self,
        pos: np.ndarray,
        *,
        dt_s: float | None = None,
        vel_obs: np.ndarray | None = None,
        vel_std: float = 0.35,
    ) -> np.ndarray:
        """使用三维质心观测（及可选 ICP 速度观测）更新双模型并刷新模型权重。"""
        z = np.asarray(pos, dtype=np.float64).reshape(3)
        if vel_obs is not None:
            v_z = np.asarray(vel_obs, dtype=np.float64).reshape(3)
            H = np.eye(6, dtype=np.float64)
            meas = np.concatenate((z, v_z))
            R = np.diag([0.12**2, 0.12**2, 0.12**2, vel_std**2, vel_std**2, vel_std**2])
        else:
            H = self._H_pos
            meas = z
            R = self._R_pos

        likelihoods = np.zeros(2, dtype=np.float64)
        for j in range(2):
            y = meas - H @ self._x[j]
            S = H @ self._P[j] @ H.T + R
            sign, logdet = np.linalg.slogdet(S)
            if sign <= 0:
                likelihoods[j] = 1e-12
                continue
            inv_Sy = np.linalg.solve(S, y)
            m2 = float(y @ inv_Sy)
            k = meas.size
            log_l = -0.5 * (m2 + logdet + k * math.log(2.0 * math.pi))
            likelihoods[j] = max(math.exp(max(log_l, -60.0)), 1e-12)
            K = np.linalg.solve(S, H @ self._P[j]).T
            self._x[j] = self._x[j] + K @ y
            I_KH = np.eye(6, dtype=np.float64) - K @ H
            self._P[j] = I_KH @ self._P[j] @ I_KH.T + K @ R @ K.T

        w = self._mu * likelihoods
        total = float(w.sum())
        if total > 0.0 and math.isfinite(total):
            self._mu = w / total

        # 用更新后的水平速度航向平滑估计转率 omega，供下一帧 CTRV 弧线预测。
        vel = self.velocity
        speed_xy = math.hypot(float(vel[0]), float(vel[1]))
        if speed_xy > 0.4 and dt_s is not None and dt_s > 1e-4:
            yaw = math.atan2(float(vel[1]), float(vel[0]))
            if self._prev_yaw is not None:
                dyaw = math.atan2(math.sin(yaw - self._prev_yaw), math.cos(yaw - self._prev_yaw))
                inst_w = float(np.clip(dyaw / dt_s, -2.5, 2.5))
                self._yaw_rate = 0.55 * inst_w + 0.45 * self._yaw_rate
            self._prev_yaw = yaw
        else:
            self._yaw_rate *= 0.8
        return self.state


@dataclass
class _TrackRecord:
    """内部动态轨迹状态记录。"""

    track_id: int
    imm: IMMTrackFilter
    extent_xyz: np.ndarray
    prev_pts: np.ndarray
    birth_center: np.ndarray
    last_stamp_ns: int
    hits: int = 1
    coast_frames: int = 0
    cumulative_disp_m: float = 0.0
    confirmed: bool = False
    stationary_since_ns: int | None = None
    handoff_to_backend_4d: bool = False


class MidtermDynamicTracker:
    """可插拔中端动态目标跟踪器（匈牙利关联 + IMM + trimmed ICP）。"""

    def __init__(self, config: DynamicTrackerConfig | None = None) -> None:
        self.config = config if config is not None else DynamicTrackerConfig()
        self._tracks: dict[int, _TrackRecord] = {}
        self._next_track_id: int = 1
        self._last_stamp_ns: int | None = None

    @property
    def handed_off_track_ids(self) -> tuple[int, ...]:
        """返回已长时间静止并标记移交后端 4D 处理的目标 ID 列表。"""
        return tuple(
            sorted(tid for tid, rec in self._tracks.items() if rec.handoff_to_backend_4d)
        )

    def predict_prior_mask(self, points_submap: np.ndarray, stamp_ns: int) -> np.ndarray:
        """按已确认活跃动态目标的预测包围盒生成当前帧动态先验掩码。"""
        pts = np.asarray(points_submap, dtype=np.float64)
        mask = np.zeros(pts.shape[0], dtype=bool)
        if not self.config.enabled or self.config.read_only or pts.shape[0] == 0 or not self._tracks:
            return mask

        finite = np.isfinite(pts).all(axis=1)
        if not np.any(finite):
            return mask
        fp = pts[finite]
        hit = np.zeros(fp.shape[0], dtype=bool)
        for rec in self._tracks.values():
            if not rec.confirmed or rec.handoff_to_backend_4d:
                continue
            speed = float(np.linalg.norm(rec.imm.velocity))
            # 仅对已确认且确有运动的动态目标输出先验，避免静止误检簇逐帧膨胀吞噬静态墙面。
            if speed < self.config.stationary_speed_thresh:
                continue
            dt_s = max(0.0, (int(stamp_ns) - rec.last_stamp_ns) * 1e-9)
            pred_center = rec.imm.position + rec.imm.velocity * dt_s
            margin = min(0.20, 0.05 + 0.02 * speed)
            half = 0.5 * rec.extent_xyz + margin
            inside = np.all(np.abs(fp - pred_center[None, :]) <= half[None, :], axis=1)
            hit |= inside
        mask[finite] = hit
        return mask

    def update_from_clusters(
        self,
        clusters: Sequence[DynamicCluster],
        stamp_ns: int,
        *,
        T_curr_prev: np.ndarray | None = None,
    ) -> tuple[DynamicTrackSnapshot, ...]:
        """直接消费几何切簇投票产出的完整动态簇，消除二次聚类与残缺边缘质心抖动。"""
        if not self.config.enabled:
            return ()
        cl_pts = [np.asarray(c.points, dtype=np.float64) for c in clusters if c.point_count >= self.config.min_cluster_points]
        cl_off = [c.point_time_offsets_ns for c in clusters if c.point_count >= self.config.min_cluster_points]
        return self._update_with_clusters(cl_pts, cl_off, int(stamp_ns), T_curr_prev=T_curr_prev)

    def update(
        self,
        points_submap: np.ndarray,
        dynamic_mask: np.ndarray,
        support_mask: np.ndarray,
        stamp_ns: int,
        *,
        point_time_offsets_ns: np.ndarray | None = None,
        T_curr_prev: np.ndarray | None = None,
    ) -> tuple[DynamicTrackSnapshot, ...]:
        """执行聚类、运动补偿预测、匈牙利关联、ICP 速度融合与轨迹生命周期更新。"""
        if not self.config.enabled:
            return ()
        pts = np.asarray(points_submap, dtype=np.float64)
        cluster_indices = _cluster_dynamic_indices(
            pts,
            dynamic_mask,
            support_mask,
            eps_m=self.config.cluster_eps_m,
            min_points=self.config.min_cluster_points,
        )
        cl_pts = [pts[cidx] for cidx in cluster_indices]
        cl_off = [
            point_time_offsets_ns[cidx] if point_time_offsets_ns is not None else None
            for cidx in cluster_indices
        ]
        return self._update_with_clusters(cl_pts, cl_off, int(stamp_ns), T_curr_prev=T_curr_prev)

    def _update_with_clusters(
        self,
        clusters: list[np.ndarray],
        cluster_offsets: list[np.ndarray | None],
        ts: int,
        *,
        T_curr_prev: np.ndarray | None = None,
    ) -> tuple[DynamicTrackSnapshot, ...]:
        """共享跟踪主循环：自车运动补偿、IMM 预测、匈牙利关联与 trimmed ICP 融合。"""
        if T_curr_prev is not None and self._tracks:
            T_cp = np.asarray(T_curr_prev, dtype=np.float64)
            rot_cp, trans_cp = T_cp[:3, :3], T_cp[:3, 3]
            for rec in self._tracks.values():
                rec.imm.transform_frame(rot_cp, trans_cp)
                rec.birth_center = rot_cp @ rec.birth_center + trans_cp
                rec.prev_pts = rec.prev_pts @ rot_cp.T + trans_cp

        centers = [c.mean(axis=0) for c in clusters]
        extents = [np.maximum(c.max(axis=0) - c.min(axis=0), 0.15) for c in clusters]

        # 预测所有既有轨迹到当前帧时刻。
        track_ids = sorted(self._tracks.keys())
        for tid in track_ids:
            rec = self._tracks[tid]
            dt_s = (ts - rec.last_stamp_ns) * 1e-9
            if dt_s > 0.0:
                rec.imm.predict(dt_s)

        matched_tracks: set[int] = set()
        matched_clusters: set[int] = set()
        unmatched_sentinel = 1e6

        if track_ids and clusters:
            cost = np.full((len(track_ids), len(clusters)), unmatched_sentinel, dtype=np.float64)
            for ti, tid in enumerate(track_ids):
                rec = self._tracks[tid]
                norm_ext = max(0.5, float(np.linalg.norm(rec.extent_xyz)))
                for ci in range(len(clusters)):
                    m_dist = rec.imm.mahalanobis_distance(centers[ci])
                    if m_dist > self.config.max_mahalanobis:
                        continue
                    size_diff = float(np.linalg.norm(rec.extent_xyz - extents[ci])) / norm_ext
                    cost[ti, ci] = m_dist + self.config.size_weight * size_diff

            row_ind, col_ind = linear_sum_assignment(cost)
            for ti, ci in zip(row_ind.tolist(), col_ind.tolist()):
                if cost[ti, ci] >= unmatched_sentinel * 0.5:
                    continue
                tid = track_ids[ti]
                rec = self._tracks[tid]
                dt_s = max(0.0, (ts - rec.last_stamp_ns) * 1e-9)
                curr_pts = clusters[ci]
                c_off = cluster_offsets[ci]
                # 若提供束时偏移且已有速度估计，先对当前簇去畸变再与历史去畸变簇做 ICP，消除系统偏置。
                curr_for_icp = (
                    deskew_dynamic_cluster_points(curr_pts, c_off, rec.imm.velocity)
                    if c_off is not None and rec.hits >= 2
                    else curr_pts
                )
                init_delta = (
                    rec.imm.velocity * dt_s
                    if rec.hits >= 2 and dt_s > 0.0
                    else curr_for_icp.mean(axis=0) - rec.prev_pts.mean(axis=0)
                )
                vel_obs: np.ndarray | None = None
                if dt_s > 1e-4 and rec.prev_pts.shape[0] >= 3 and curr_for_icp.shape[0] >= 3:
                    v_icp, rmse = estimate_cluster_velocity_icp(
                        rec.prev_pts,
                        curr_for_icp,
                        dt_s,
                        init_delta=init_delta,
                        max_iters=self.config.icp_max_iters,
                        trim_ratio=self.config.icp_trim_ratio,
                    )
                    if math.isfinite(rmse) and rmse < 0.8 and float(np.linalg.norm(v_icp)) <= 35.0:
                        vel_obs = v_icp

                rec.imm.update(centers[ci], dt_s=dt_s, vel_obs=vel_obs, vel_std=0.25)
                if c_off is not None:
                    rec.prev_pts = deskew_dynamic_cluster_points(curr_pts, c_off, rec.imm.velocity)
                else:
                    rec.prev_pts = curr_pts.copy()

                rec.extent_xyz = 0.7 * rec.extent_xyz + 0.3 * extents[ci]
                rec.last_stamp_ns = ts
                rec.hits += 1
                rec.coast_frames = 0
                disp = float(np.linalg.norm(centers[ci] - rec.birth_center))
                rec.cumulative_disp_m = max(rec.cumulative_disp_m, disp)
                if (
                    rec.hits >= self.config.confirm_hits
                    and rec.cumulative_disp_m >= self.config.min_cumulative_disp_m
                ):
                    rec.confirmed = True

                speed = float(np.linalg.norm(rec.imm.velocity))
                if speed < self.config.stationary_speed_thresh:
                    if rec.stationary_since_ns is None:
                        rec.stationary_since_ns = ts
                    elif (ts - rec.stationary_since_ns) * 1e-9 >= self.config.stationary_handoff_s:
                        rec.handoff_to_backend_4d = True
                else:
                    rec.stationary_since_ns = None
                    rec.handoff_to_backend_4d = False

                matched_tracks.add(tid)
                matched_clusters.add(ci)

        # 未匹配旧轨迹滑行或删除。
        for tid in track_ids:
            if tid in matched_tracks:
                continue
            rec = self._tracks[tid]
            rec.coast_frames += 1
            if rec.coast_frames > self.config.max_coast_frames:
                del self._tracks[tid]

        # 未匹配新簇初始化为候选轨迹。
        for ci in range(len(clusters)):
            if ci in matched_clusters:
                continue
            tid = self._next_track_id
            self._next_track_id += 1
            rec = _TrackRecord(
                track_id=tid,
                imm=IMMTrackFilter(centers[ci]),
                extent_xyz=extents[ci].copy(),
                prev_pts=clusters[ci].copy(),
                birth_center=centers[ci].copy(),
                last_stamp_ns=ts,
                hits=1,
                coast_frames=0,
                cumulative_disp_m=0.0,
                confirmed=(
                    self.config.confirm_hits <= 1 and self.config.min_cumulative_disp_m <= 0.0
                ),
            )
            self._tracks[tid] = rec

        self._last_stamp_ns = ts
        return self.export_snapshots(ts)

    def export_snapshots(self, stamp_ns: int) -> tuple[DynamicTrackSnapshot, ...]:
        """导出已确认且未移交后端的动态目标只读快照。"""
        ts = int(stamp_ns)
        snapshots: list[DynamicTrackSnapshot] = []
        for tid in sorted(self._tracks.keys()):
            rec = self._tracks[tid]
            if not rec.confirmed or rec.handoff_to_backend_4d:
                continue
            pos = rec.imm.position
            vel = rec.imm.velocity
            ext = rec.extent_xyz
            conf = float(np.clip(0.5 + 0.1 * rec.hits - 0.15 * rec.coast_frames, 0.05, 0.99))
            snapshots.append(
                DynamicTrackSnapshot(
                    track_id=tid,
                    stamp_ns=ts,
                    center_odom=(float(pos[0]), float(pos[1]), float(pos[2])),
                    velocity_odom=(float(vel[0]), float(vel[1]), float(vel[2])),
                    extent_xyz=(float(ext[0]), float(ext[1]), float(ext[2])),
                    confidence=conf,
                )
            )
        return tuple(snapshots)
