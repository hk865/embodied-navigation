"""增量体素去重点云维护，为百米级连续实时规划提供毫秒级局部支撑查询。"""
from __future__ import annotations

import threading
import numpy as np

_AXIS_OFFSET = 1 << 20
_AXIS_MIN = -_AXIS_OFFSET + 1
_AXIS_MAX = _AXIS_OFFSET - 1


def _pack_voxel_keys(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
    """将三维整数体素坐标压缩为 63 位无符号/非负 int64 哈希键。"""
    cx = np.clip(ix, _AXIS_MIN, _AXIS_MAX) + _AXIS_OFFSET
    cy = np.clip(iy, _AXIS_MIN, _AXIS_MAX) + _AXIS_OFFSET
    cz = np.clip(iz, _AXIS_MIN, _AXIS_MAX) + _AXIS_OFFSET
    return (cx << 42) | (cy << 21) | cz


class IncrementalVoxelPointCloud:
    """按体素增量维护实测点云并支持局部 ROI 快速提取与刚体微调。"""

    def __init__(
        self,
        voxel_m: float = 0.15,
        max_voxels: int = 250_000,
        local_radius_m: float = 0.0,
        local_window_s: float = 0.0,
    ) -> None:
        if voxel_m <= 0:
            raise ValueError("voxel_m must be positive")
        if max_voxels <= 0:
            raise ValueError("max_voxels must be positive")
        self.voxel_m = float(voxel_m)
        self.max_voxels = int(max_voxels)
        self.local_radius_m = float(local_radius_m)
        self.local_window_s = float(local_window_s)
        self._lock = threading.RLock()
        self._cap = 4096
        self._count = 0
        self._xyz = np.empty((self._cap, 3), dtype=np.float64)
        self._stamps = np.empty((self._cap,), dtype=np.float64)
        self._keys = np.empty((self._cap,), dtype=np.int64)
        self._key_to_idx: dict[int, int] = {}

    def __len__(self) -> int:
        with self._lock:
            return self._count

    def clear(self) -> None:
        """清空全部缓存体素，释放内存并重置键映射。"""
        with self._lock:
            self._count = 0
            self._key_to_idx.clear()

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self._cap:
            return
        new_cap = self._cap
        while new_cap < needed:
            new_cap *= 2
        new_xyz = np.empty((new_cap, 3), dtype=np.float64)
        new_stamps = np.empty((new_cap,), dtype=np.float64)
        new_keys = np.empty((new_cap,), dtype=np.int64)
        if self._count:
            new_xyz[: self._count] = self._xyz[: self._count]
            new_stamps[: self._count] = self._stamps[: self._count]
            new_keys[: self._count] = self._keys[: self._count]
        self._xyz = new_xyz
        self._stamps = new_stamps
        self._keys = new_keys
        self._cap = new_cap

    def _compact_mask(self, keep: np.ndarray) -> None:
        kept_xyz = self._xyz[: self._count][keep]
        kept_stamps = self._stamps[: self._count][keep]
        kept_keys = self._keys[: self._count][keep]
        n = len(kept_keys)
        self._xyz[:n] = kept_xyz
        self._stamps[:n] = kept_stamps
        self._keys[:n] = kept_keys
        self._count = n
        self._key_to_idx = {int(k): i for i, k in enumerate(kept_keys)}

    def insert(
        self,
        points_xyz,
        stamp_s: float = 0.0,
        robot_xyz=None,
    ) -> int:
        """插入一帧三维点并按体素去重，返回当前保留体素总数。"""
        pts = np.asarray(points_xyz, dtype=np.float64)
        if pts.size == 0:
            return len(self)
        pts = pts.reshape(-1, 3)
        finite = np.isfinite(pts).all(axis=1)
        if not np.all(finite):
            pts = pts[finite]
        if len(pts) == 0:
            return len(self)

        inv_v = 1.0 / self.voxel_m
        q = np.floor(pts * inv_v).astype(np.int64)
        keys = _pack_voxel_keys(q[:, 0], q[:, 1], q[:, 2])
        # 先在单帧内部做 C 级去重，大幅减少字典查找次数。
        u_keys, u_idx = np.unique(keys, return_index=True)
        u_pts = pts[u_idx]
        stamp = float(stamp_s)

        with self._lock:
            existing_indices = []
            new_rows = []
            key_to_idx = self._key_to_idx
            for pos, k_np in enumerate(u_keys):
                k = int(k_np)
                old_idx = key_to_idx.get(k)
                if old_idx is not None:
                    existing_indices.append((old_idx, pos))
                else:
                    new_rows.append((k, pos))

            if existing_indices:
                ex_idx = np.fromiter((e[0] for e in existing_indices), dtype=np.int64, count=len(existing_indices))
                ex_pos = np.fromiter((e[1] for e in existing_indices), dtype=np.int64, count=len(existing_indices))
                self._xyz[ex_idx] = u_pts[ex_pos]
                self._stamps[ex_idx] = stamp

            if new_rows:
                add_n = len(new_rows)
                self._ensure_capacity(self._count + add_n)
                base = self._count
                new_pos = np.fromiter((r[1] for r in new_rows), dtype=np.int64, count=add_n)
                new_keys_arr = np.fromiter((r[0] for r in new_rows), dtype=np.int64, count=add_n)
                self._xyz[base : base + add_n] = u_pts[new_pos]
                self._stamps[base : base + add_n] = stamp
                self._keys[base : base + add_n] = new_keys_arr
                for offset, k in enumerate(new_keys_arr):
                    key_to_idx[int(k)] = base + offset
                self._count += add_n

            if self._count > 0 and (self.local_window_s > 0.0 or (self.local_radius_m > 0.0 and robot_xyz is not None)):
                keep = np.ones(self._count, dtype=bool)
                if self.local_window_s > 0.0:
                    keep &= self._stamps[: self._count] >= (stamp - self.local_window_s)
                if self.local_radius_m > 0.0 and robot_xyz is not None:
                    rx, ry = float(robot_xyz[0]), float(robot_xyz[1])
                    dx = self._xyz[: self._count, 0] - rx
                    dy = self._xyz[: self._count, 1] - ry
                    keep &= (dx * dx + dy * dy) <= (self.local_radius_m * self.local_radius_m)
                if not np.all(keep):
                    self._compact_mask(keep)

            if self._count > self.max_voxels:
                # 超出容量上限时优先裁剪最早时间戳的体素。
                drop_n = self._count - self.max_voxels
                order = np.argpartition(self._stamps[: self._count], drop_n)[drop_n:]
                keep = np.zeros(self._count, dtype=bool)
                keep[order] = True
                self._compact_mask(keep)

            return self._count

    def apply_delta_transform(self, delta_4x4) -> None:
        """当后端位姿修正发生显著变化时，对保留体素执行增量刚体变换并重建键表。"""
        delta = np.asarray(delta_4x4, dtype=np.float64).reshape(4, 4)
        with self._lock:
            if self._count == 0:
                return
            pts = (self._xyz[: self._count] @ delta[:3, :3].T) + delta[:3, 3]
            stamps = self._stamps[: self._count]
            q = np.floor(pts / self.voxel_m).astype(np.int64)
            keys = _pack_voxel_keys(q[:, 0], q[:, 1], q[:, 2])
            # 反向排序后去重，同一新体素保留较新时间戳。
            order = np.argsort(stamps, kind="mergesort")[::-1]
            pts = pts[order]
            stamps = stamps[order]
            keys = keys[order]
            u_keys, u_idx = np.unique(keys, return_index=True)
            n = len(u_idx)
            self._xyz[:n] = pts[u_idx]
            self._stamps[:n] = stamps[u_idx]
            self._keys[:n] = u_keys
            self._count = n
            self._key_to_idx = {int(k): i for i, k in enumerate(u_keys)}

    def query_roi(
        self,
        start_xyz,
        goal_xyz,
        pad_m: float = 10.0,
        max_points: int = 60_000,
    ) -> np.ndarray:
        """提取包含起点与目标点的局部包络框体素点云（拷贝返回以保证线程安全）。"""
        sx, sy, sz = map(float, start_xyz)
        gx, gy, gz = map(float, goal_xyz)
        pad = float(pad_m)
        min_x, max_x = min(sx, gx) - pad, max(sx, gx) + pad
        min_y, max_y = min(sy, gy) - pad, max(sy, gy) + pad
        min_z, max_z = min(sz, gz) - max(4.0, pad * 0.5), max(sz, gz) + max(4.0, pad * 0.5)

        with self._lock:
            if self._count == 0:
                return np.empty((0, 3), dtype=np.float64)
            pts = self._xyz[: self._count]
            mask = (
                (pts[:, 0] >= min_x)
                & (pts[:, 0] <= max_x)
                & (pts[:, 1] >= min_y)
                & (pts[:, 1] <= max_y)
                & (pts[:, 2] >= min_z)
                & (pts[:, 2] <= max_z)
            )
            roi = pts[mask]
            if max_points > 0 and len(roi) > max_points:
                # 向上取整步长以均匀采样全 ROI，避免 [max_points, 2*max_points) 区间截断最新尾部点云。
                stride = max(1, (len(roi) + max_points - 1) // max_points)
                roi = roi[::stride][:max_points]
            return np.array(roi, dtype=np.float64, copy=True)

    def points_array(self) -> np.ndarray:
        """返回当前全部体素坐标副本。"""
        with self._lock:
            if self._count == 0:
                return np.empty((0, 3), dtype=np.float64)
            return np.array(self._xyz[: self._count], dtype=np.float64, copy=True)
