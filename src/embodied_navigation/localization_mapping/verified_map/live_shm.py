"""与 C++17 live_map_shm.hpp 对齐的共享内存单写多读双缓冲。"""

from __future__ import annotations

import ctypes
import math
import mmap
import os
from pathlib import Path
from typing import Any

import numpy as np

ABI_VERSION = 1
FLAG_REPROJECT_REQUIRED = 1 << 0
HEALTH_COVARIANCE_VALID = 1 << 0
HEALTH_DEGRADED_VIO = 1 << 1
HEALTH_DEGRADED_LIDAR = 1 << 2


def _align8(n: int) -> int:
    return (n + 7) & ~7


def planner_esdf_offset(max_cells: int) -> int:
    """返回局部规划共享内存中 2.5D ESDF 浮点数组的槽位字节偏移。"""
    return _align8(int(max_cells) * 2)


def planner_tracks_offset(max_cells: int) -> int:
    """返回局部规划共享内存中动态轨迹记录数组的槽位字节偏移。"""
    return planner_esdf_offset(max_cells) + _align8(int(max_cells) * 4)


class DynamicTrackShmRecord(ctypes.LittleEndianStructure):
    """对齐 C++ DynamicTrackShmRecord (208 B) 的紧凑动态轨迹槽。"""

    _pack_ = 8
    _fields_ = [
        ("track_id", ctypes.c_uint64),
        ("valid_until_ns", ctypes.c_int64),
        ("pos_xyz", ctypes.c_double * 3),
        ("vel_xyz", ctypes.c_double * 3),
        ("half_axes", ctypes.c_double * 3),
        ("forecast_xyz", ctypes.c_double * 15),
    ]


class LivePlannerShmHeader(ctypes.LittleEndianStructure):
    """对齐 C++ LivePlannerShmHeader (320 B) 的双缓冲局部规划头。"""

    _pack_ = 8
    _fields_ = [
        ("magic", ctypes.c_char * 4),
        ("version", ctypes.c_uint32),
        ("generation", ctypes.c_uint64),
        ("seq_lock", ctypes.c_uint64),
        ("pose_revision", ctypes.c_uint64),
        ("as_of_ns", ctypes.c_int64),
        ("origin_xyz", ctypes.c_double * 3),
        ("voxel_m", ctypes.c_double),
        ("shape", ctypes.c_uint32 * 3),
        ("flags", ctypes.c_uint32),
        ("active_slot", ctypes.c_uint32),
        ("max_tracks", ctypes.c_uint32),
        ("max_cells", ctypes.c_uint32),
        ("slot_bytes", ctypes.c_uint32),
        ("slot_track_count", ctypes.c_uint32 * 2),
        ("slot_generation", ctypes.c_uint64 * 2),
        ("slot_shape", (ctypes.c_uint32 * 4) * 2),
        ("slot_origin_xyz", (ctypes.c_double * 3) * 2),
        ("slot_voxel_m", ctypes.c_double * 2),
        ("slot_flags", ctypes.c_uint32 * 2),
        ("slot_pose_revision", ctypes.c_uint64 * 2),
        ("slot_as_of_ns", ctypes.c_int64 * 2),
        ("reserved", ctypes.c_uint64 * 7),  # 前 32 字节存放切片 SHA256，旧发布端为全零。
    ]


class VerifiedSurfaceShmRecord(ctypes.LittleEndianStructure):
    """对齐 C++ VerifiedSurfaceShmRecord (208 B) 的已验证平面记录。"""

    _pack_ = 8
    _fields_ = [
        ("physical_group_hash", ctypes.c_uint64),
        ("anchor_hash", ctypes.c_uint64),
        ("center_xyz", ctypes.c_double * 3),
        ("normal_xyz", ctypes.c_double * 3),
        ("offset_W", ctypes.c_double),
        ("static_prior", ctypes.c_double),
        ("bounds_min", ctypes.c_double * 3),
        ("bounds_max", ctypes.c_double * 3),
        ("plane_cov", ctypes.c_double * 9),
        ("capture_watermark", ctypes.c_uint64),
    ]


class RefinedTextureAnchorShmRecord(ctypes.LittleEndianStructure):
    """对齐 C++ RefinedTextureAnchorShmRecord (272 B) 的高梯度细化纹理锚点。"""

    _pack_ = 8
    _fields_ = [
        ("pos_xyz", ctypes.c_double * 3),
        ("normal_xyz", ctypes.c_double * 3),
        ("gradient_norm", ctypes.c_double),
        ("voxel_m", ctypes.c_double),
        ("anchor_hash", ctypes.c_uint64),
        ("patch_7x7", ctypes.c_float * 49),
        ("reserved", ctypes.c_uint32),
    ]


class DynamicExclusionBoxShmRecord(ctypes.LittleEndianStructure):
    """对齐 C++ DynamicExclusionBoxShmRecord (80 B) 的动态剔除包围盒。"""

    _pack_ = 8
    _fields_ = [
        ("bounds_min", ctypes.c_double * 3),
        ("bounds_max", ctypes.c_double * 3),
        ("vel_xyz", ctypes.c_double * 3),
        ("valid_until_ns", ctypes.c_int64),
    ]


class LiveFrontendFeaturesHeader(ctypes.LittleEndianStructure):
    """对齐 C++ LiveFrontendFeaturesHeader (656 B) 的前端验证特征双缓冲头。"""

    _pack_ = 8
    _fields_ = [
        ("magic", ctypes.c_char * 4),
        ("version", ctypes.c_uint32),
        ("generation", ctypes.c_uint64),
        ("seq_lock", ctypes.c_uint64),
        ("pose_revision", ctypes.c_uint64),
        ("as_of_ns", ctypes.c_int64),
        ("T_world_odom", ctypes.c_double * 16),
        ("center_xyz", ctypes.c_double * 3),
        ("radius_m", ctypes.c_double),
        ("active_slot", ctypes.c_uint32),
        ("health_flags", ctypes.c_uint32),
        ("max_surfaces", ctypes.c_uint32),
        ("max_anchors", ctypes.c_uint32),
        ("max_dynamic_boxes", ctypes.c_uint32),
        ("slot_bytes", ctypes.c_uint32),
        ("slot_surface_count", ctypes.c_uint32 * 2),
        ("slot_anchor_count", ctypes.c_uint32 * 2),
        ("slot_dynamic_box_count", ctypes.c_uint32 * 2),
        ("slot_health_flags", ctypes.c_uint32 * 2),
        ("slot_generation", ctypes.c_uint64 * 2),
        ("slot_pose_revision", ctypes.c_uint64 * 2),
        ("slot_as_of_ns", ctypes.c_int64 * 2),
        ("slot_T_world_odom", (ctypes.c_double * 16) * 2),
        ("slot_center_xyz", (ctypes.c_double * 3) * 2),
        ("slot_radius_m", ctypes.c_double * 2),
        ("reserved", ctypes.c_uint64 * 4),
    ]


assert ctypes.sizeof(DynamicTrackShmRecord) == 208
assert ctypes.sizeof(LivePlannerShmHeader) == 320
assert ctypes.sizeof(VerifiedSurfaceShmRecord) == 208
assert ctypes.sizeof(RefinedTextureAnchorShmRecord) == 272
assert ctypes.sizeof(DynamicExclusionBoxShmRecord) == 80
assert ctypes.sizeof(LiveFrontendFeaturesHeader) == 656


# Linux 下直接复用编译器的原子原语。普通 ctypes 字段读写无法提供跨进程内存序。
_RELAXED, _ACQUIRE, _RELEASE = 0, 2, 3
_atomic = ctypes.CDLL("libatomic.so.1")
_load = _atomic.__atomic_load_8
_load.argtypes = [ctypes.c_void_p, ctypes.c_int]
_load.restype = ctypes.c_uint64
_store = _atomic.__atomic_store_8
_store.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
_store.restype = None
_fence = _atomic.atomic_thread_fence
_fence.argtypes = [ctypes.c_int]
_fence.restype = None


def _sequence_address(mm, header):
    """取 mmap 对齐序列号的原地址，兼容只读映射。"""
    return np.frombuffer(mm, dtype=np.uint64, count=1, offset=header.seq_lock.offset).ctypes.data


def _publish_header(mm, hdr):
    """备用槽和本地头均完整后才提交，输入转换异常不会留下奇数序号。"""
    header = type(hdr)
    seq = _sequence_address(mm, header)
    odd = hdr.seq_lock | 1
    data = bytes(hdr)
    _store(seq, odd, _RELAXED)
    _fence(_RELEASE)
    # 切勿通过结构体整体拷贝覆盖原子序号。
    mm[header.pose_revision.offset : len(data)] = data[header.pose_revision.offset :]
    mm[header.generation.offset : header.seq_lock.offset] = data[header.generation.offset : header.seq_lock.offset]
    _store(seq, odd + 1, _RELEASE)


def _unchanged(seq, before):
    """禁止序号复核被重排到载荷拷贝之前。"""
    _fence(_ACQUIRE)
    return _load(seq, _RELAXED) == before


def compute_pose_jump_requires_reproject(
    prev_T: Any,
    curr_T: Any,
    *,
    pos_thresh_m: float = 0.15,
    yaw_thresh_deg: float = 3.0,
) -> bool:
    """判断两次位姿校正之间的平移或航向跳变是否大到需要规划器强制重投影。"""
    if prev_T is None or curr_T is None:
        return False
    a = np.asarray(prev_T, dtype=np.float64)
    b = np.asarray(curr_T, dtype=np.float64)
    if a.shape != (4, 4) or b.shape != (4, 4):
        return True
    pos_jump = float(np.linalg.norm(b[:3, 3] - a[:3, 3]))
    if not math.isfinite(pos_jump) or pos_jump > float(pos_thresh_m):
        return True
    yaw_a = math.atan2(float(a[1, 0]), float(a[0, 0]))
    yaw_b = math.atan2(float(b[1, 0]), float(b[0, 0]))
    dyaw = abs(math.atan2(math.sin(yaw_b - yaw_a), math.cos(yaw_b - yaw_a)))
    return math.degrees(dyaw) > float(yaw_thresh_deg)


def stable_hash64(value: str) -> int:
    """为字符串组名或锚点 ID 生成确定性 64 位无符号哈希，供 C++ 与 Python 共享比较。"""
    h = 14695981039346656037
    for byte in value.encode("utf-8"):
        h ^= byte
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


class LivePlannerShm:
    """局部规划三态体素、2.5D ESDF 与动态轨迹预测的双缓冲共享内存视图。"""

    def __init__(
        self,
        path: str | Path,
        *,
        max_cells: int = 320_000,
        max_tracks: int = 64,
        readonly: bool = False,
    ) -> None:
        self.path = Path(path)
        self.max_cells = int(max_cells)
        self.max_tracks = int(max_tracks)
        self.readonly = bool(readonly)
        self._fd: int | None = None
        self._mmap: mmap.mmap | None = None
        self._hdr_size = ctypes.sizeof(LivePlannerShmHeader)

    def _slot_bytes(self, max_cells: int, max_tracks: int) -> int:
        return planner_tracks_offset(max_cells) + max_tracks * ctypes.sizeof(DynamicTrackShmRecord)

    def _valid_layout(self, hdr, size: int) -> bool:
        slot = self._slot_bytes(hdr.max_cells, hdr.max_tracks)
        return hdr.slot_bytes == slot and self._hdr_size + 2 * slot <= size

    def _open_rw(self) -> mmap.mmap:
        if self._mmap is not None:
            return self._mmap
        self.path.parent.mkdir(parents=True, exist_ok=True)
        slot_bytes = self._slot_bytes(self.max_cells, self.max_tracks)
        if not 0 <= slot_bytes <= 0xFFFFFFFF:
            raise ValueError("slot size exceeds ABI range")
        total = self._hdr_size + 2 * slot_bytes
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o666)
        st = os.fstat(fd)
        if st.st_size != total:
            os.ftruncate(fd, total)
        mm = mmap.mmap(fd, total, access=mmap.ACCESS_WRITE)
        hdr = LivePlannerShmHeader.from_buffer(mm)
        if (hdr.magic != b"LVPL" or hdr.version != ABI_VERSION or hdr.max_cells != self.max_cells
                or hdr.max_tracks != self.max_tracks or hdr.slot_bytes != slot_bytes):
            mm[:] = b"\x00" * total
            hdr.magic = b"LVPL"
            hdr.version = ABI_VERSION
            hdr.max_cells = self.max_cells
            hdr.max_tracks = self.max_tracks
            hdr.slot_bytes = slot_bytes
        self._fd = fd
        self._mmap = mm
        return mm

    def _open_ro(self) -> mmap.mmap | None:
        if self._mmap is not None:
            return self._mmap
        if not self.path.is_file():
            return None
        fd = os.open(self.path, os.O_RDONLY)
        st = os.fstat(fd)
        if st.st_size < self._hdr_size:
            os.close(fd)
            return None
        mm = mmap.mmap(fd, st.st_size, access=mmap.ACCESS_READ)
        hdr = LivePlannerShmHeader.from_buffer_copy(mm[: self._hdr_size])
        if hdr.magic != b"LVPL" or hdr.version != ABI_VERSION or not self._valid_layout(hdr, st.st_size):
            mm.close()
            os.close(fd)
            return None
        self._fd = fd
        self._mmap = mm
        return mm

    def write_slot(
        self,
        *,
        pose_revision: int,
        as_of_ns: int,
        origin_xyz: tuple[float, float, float] | np.ndarray,
        voxel_m: float,
        raw: np.ndarray,
        inflated: np.ndarray,
        esdf: np.ndarray,
        tracks: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        reproject_required: bool = False,
        map_token: str = "",
    ) -> int:
        """发布局部三态体素、逐层 ESDF、预测轨迹和可选切片摘要。"""
        token = bytes.fromhex(map_token) if map_token else bytes(32)
        if map_token and (len(token) != 32 or token.hex() != map_token):
            raise ValueError("map_token must be a lowercase SHA256 hex digest")
        mm = self._open_rw()
        hdr = LivePlannerShmHeader.from_buffer_copy(mm)
        raw_arr = np.ascontiguousarray(raw, dtype=np.int8)
        inf_arr = np.ascontiguousarray(inflated, dtype=np.int8)
        esdf_arr = np.ascontiguousarray(esdf, dtype=np.float32)
        if raw_arr.shape != inf_arr.shape or raw_arr.shape != esdf_arr.shape or raw_arr.ndim != 3:
            raise ValueError("raw/inflated/esdf must have matching 3D shapes")
        sx, sy, sz = map(int, raw_arr.shape)
        n_cells = sx * sy * sz
        if not n_cells:
            raise ValueError("planner grid is empty")
        if n_cells > hdr.max_cells:
            raise ValueError(f"planner shm cell count {n_cells} exceeds max_cells {hdr.max_cells}")
        n_tracks = min(len(tracks), hdr.max_tracks)
        next_slot = 1 if hdr.active_slot == 0 else 0
        slot_off = self._hdr_size + next_slot * hdr.slot_bytes

        # 先把数组字节与轨迹记录写进备用槽位，全程不阻塞读端读取 active_slot。
        mv = memoryview(mm)
        mv[slot_off : slot_off + n_cells] = memoryview(raw_arr).cast("B")
        inf_off = slot_off + hdr.max_cells
        mv[inf_off : inf_off + n_cells] = memoryview(inf_arr).cast("B")
        esdf_off = slot_off + planner_esdf_offset(hdr.max_cells)
        mv[esdf_off : esdf_off + n_cells * 4] = memoryview(esdf_arr).cast("B")

        if n_tracks > 0:
            tr_off = slot_off + planner_tracks_offset(hdr.max_cells)
            rec_sz = ctypes.sizeof(DynamicTrackShmRecord)
            for idx in range(n_tracks):
                item = tracks[idx]
                rec = DynamicTrackShmRecord.from_buffer(mm, tr_off + idx * rec_sz)
                rec.track_id = stable_hash64(str(item.get("instance_id", idx)))
                val_ns = item.get("valid_until_ns")
                rec.valid_until_ns = int(val_ns) if val_ns is not None else -1
                pos = item.get("pos_xyz", (0.0, 0.0, 0.0))
                vel = item.get("velocity_W", item.get("vel_xyz", (0.0, 0.0, 0.0)))
                half = item.get("half_axes", (0.35, 0.35, 0.85))
                for k in range(3):
                    rec.pos_xyz[k] = float(pos[k])
                    rec.vel_xyz[k] = float(vel[k])
                    rec.half_axes[k] = float(half[k])
                fc = item.get("forecast_xyz")
                for step in range(5):
                    pt = fc[min(step, len(fc) - 1)] if fc is not None and len(fc) else pos
                    for k in range(3):
                        rec.forecast_xyz[step * 3 + k] = float(pt[k])

        flags = FLAG_REPROJECT_REQUIRED if reproject_required else 0
        next_gen = int(hdr.generation) + 1
        ctypes.memmove(ctypes.addressof(hdr.reserved), token, len(token))
        hdr.slot_track_count[next_slot] = n_tracks
        hdr.slot_generation[next_slot] = next_gen
        hdr.slot_shape[next_slot][0] = sx
        hdr.slot_shape[next_slot][1] = sy
        hdr.slot_shape[next_slot][2] = sz
        hdr.slot_shape[next_slot][3] = n_cells
        for k in range(3):
            hdr.slot_origin_xyz[next_slot][k] = float(origin_xyz[k])
            hdr.origin_xyz[k] = float(origin_xyz[k])
            hdr.shape[k] = (sx, sy, sz)[k]
        hdr.slot_voxel_m[next_slot] = float(voxel_m)
        hdr.slot_flags[next_slot] = flags
        hdr.slot_pose_revision[next_slot] = int(pose_revision)
        hdr.slot_as_of_ns[next_slot] = int(as_of_ns)
        hdr.voxel_m = float(voxel_m)
        hdr.flags = flags
        hdr.pose_revision = int(pose_revision)
        hdr.as_of_ns = int(as_of_ns)
        hdr.active_slot = next_slot
        hdr.generation = next_gen
        _publish_header(mm, hdr)
        return next_gen

    def read_latest(self) -> dict[str, Any] | None:
        """无锁自旋读取当前稳定槽位，返回 numpy 视图拷贝。"""
        mm = self._open_ro() if self.readonly else self._open_rw()
        if mm is None:
            return None
        seq = _sequence_address(mm, LivePlannerShmHeader)
        for _ in range(8):
            before = _load(seq, _ACQUIRE)
            if before & 1:
                continue
            hdr = LivePlannerShmHeader.from_buffer_copy(mm)
            if hdr.seq_lock != before:
                continue
            slot_idx = int(hdr.active_slot)
            if slot_idx not in (0, 1):
                continue
            gen = int(hdr.slot_generation[slot_idx])
            if gen == 0:
                return None
            if gen != hdr.generation or not self._valid_layout(hdr, len(mm)):
                continue
            sx = int(hdr.slot_shape[slot_idx][0])
            sy = int(hdr.slot_shape[slot_idx][1])
            sz = int(hdr.slot_shape[slot_idx][2])
            n_cells = sx * sy * sz
            n_tracks = int(hdr.slot_track_count[slot_idx])
            if (not 0 < n_cells <= hdr.max_cells or n_cells != hdr.slot_shape[slot_idx][3]
                    or n_tracks > hdr.max_tracks or not math.isfinite(hdr.slot_voxel_m[slot_idx])
                    or hdr.slot_voxel_m[slot_idx] <= 0 or not all(map(math.isfinite, hdr.slot_origin_xyz[slot_idx]))):
                continue
            slot_off = self._hdr_size + slot_idx * int(hdr.slot_bytes)
            raw = np.frombuffer(mm, dtype=np.int8, count=n_cells, offset=slot_off).reshape((sx, sy, sz)).copy()
            inflated = (
                np.frombuffer(mm, dtype=np.int8, count=n_cells, offset=slot_off + int(hdr.max_cells))
                .reshape((sx, sy, sz))
                .copy()
            )
            esdf_off = slot_off + planner_esdf_offset(int(hdr.max_cells))
            esdf = np.frombuffer(mm, dtype=np.float32, count=n_cells, offset=esdf_off).reshape((sx, sy, sz)).copy()
            tr_off = slot_off + planner_tracks_offset(int(hdr.max_cells))
            rec_sz = ctypes.sizeof(DynamicTrackShmRecord)
            tracks = []
            for idx in range(n_tracks):
                rec = DynamicTrackShmRecord.from_buffer_copy(mm[tr_off + idx * rec_sz : tr_off + (idx + 1) * rec_sz])
                tracks.append(
                    {
                        "track_id": int(rec.track_id),
                        "valid_until_ns": int(rec.valid_until_ns),
                        "pos_xyz": tuple(float(rec.pos_xyz[k]) for k in range(3)),
                        "vel_xyz": tuple(float(rec.vel_xyz[k]) for k in range(3)),
                        "half_axes": tuple(float(rec.half_axes[k]) for k in range(3)),
                        "forecast_xyz": [
                            tuple(float(rec.forecast_xyz[s * 3 + k]) for k in range(3)) for s in range(5)
                        ],
                    }
                )
            if _unchanged(seq, before):
                token = bytes(hdr.reserved)[:32]
                return {
                    "generation": gen,
                    "map_token": token.hex() if any(token) else "",
                    "pose_revision": int(hdr.slot_pose_revision[slot_idx]),
                    "as_of_ns": int(hdr.slot_as_of_ns[slot_idx]),
                    "origin_xyz": tuple(float(hdr.slot_origin_xyz[slot_idx][k]) for k in range(3)),
                    "voxel_m": float(hdr.slot_voxel_m[slot_idx]),
                    "shape": (sx, sy, sz),
                    "flags": int(hdr.slot_flags[slot_idx]),
                    "reproject_required": bool(int(hdr.slot_flags[slot_idx]) & FLAG_REPROJECT_REQUIRED),
                    "raw": raw,
                    "inflated": inflated,
                    "esdf": esdf,
                    "tracks": tracks,
                }
        return None

    def close(self) -> None:
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


class LiveFrontendFeaturesShm:
    """前端验证平面块、细化纹理锚点与动态剔除盒的双缓冲共享内存视图。"""

    def __init__(
        self,
        path: str | Path,
        *,
        max_surfaces: int = 512,
        max_anchors: int = 512,
        max_dynamic_boxes: int = 64,
        readonly: bool = False,
    ) -> None:
        self.path = Path(path)
        self.max_surfaces = int(max_surfaces)
        self.max_anchors = int(max_anchors)
        self.max_dynamic_boxes = int(max_dynamic_boxes)
        self.readonly = bool(readonly)
        self._fd: int | None = None
        self._mmap: mmap.mmap | None = None
        self._hdr_size = ctypes.sizeof(LiveFrontendFeaturesHeader)

    def _slot_bytes(self, max_surfaces: int, max_anchors: int, max_dynamic_boxes: int) -> int:
        return (
            max_surfaces * ctypes.sizeof(VerifiedSurfaceShmRecord)
            + max_anchors * ctypes.sizeof(RefinedTextureAnchorShmRecord)
            + max_dynamic_boxes * ctypes.sizeof(DynamicExclusionBoxShmRecord)
        )

    def _valid_layout(self, hdr, size: int) -> bool:
        slot = self._slot_bytes(hdr.max_surfaces, hdr.max_anchors, hdr.max_dynamic_boxes)
        return hdr.slot_bytes == slot and self._hdr_size + 2 * slot <= size

    def _open_rw(self) -> mmap.mmap:
        if self._mmap is not None:
            return self._mmap
        self.path.parent.mkdir(parents=True, exist_ok=True)
        slot_bytes = self._slot_bytes(self.max_surfaces, self.max_anchors, self.max_dynamic_boxes)
        if not 0 <= slot_bytes <= 0xFFFFFFFF:
            raise ValueError("slot size exceeds ABI range")
        total = self._hdr_size + 2 * slot_bytes
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o666)
        st = os.fstat(fd)
        if st.st_size != total:
            os.ftruncate(fd, total)
        mm = mmap.mmap(fd, total, access=mmap.ACCESS_WRITE)
        hdr = LiveFrontendFeaturesHeader.from_buffer(mm)
        if (hdr.magic != b"LVFT" or hdr.version != ABI_VERSION or hdr.max_surfaces != self.max_surfaces
                or hdr.max_anchors != self.max_anchors or hdr.max_dynamic_boxes != self.max_dynamic_boxes
                or hdr.slot_bytes != slot_bytes):
            mm[:] = b"\x00" * total
            hdr.magic = b"LVFT"
            hdr.version = ABI_VERSION
            hdr.max_surfaces = self.max_surfaces
            hdr.max_anchors = self.max_anchors
            hdr.max_dynamic_boxes = self.max_dynamic_boxes
            hdr.slot_bytes = slot_bytes
        self._fd = fd
        self._mmap = mm
        return mm

    def _open_ro(self) -> mmap.mmap | None:
        if self._mmap is not None:
            return self._mmap
        if not self.path.is_file():
            return None
        fd = os.open(self.path, os.O_RDONLY)
        st = os.fstat(fd)
        if st.st_size < self._hdr_size:
            os.close(fd)
            return None
        mm = mmap.mmap(fd, st.st_size, access=mmap.ACCESS_READ)
        hdr = LiveFrontendFeaturesHeader.from_buffer_copy(mm[: self._hdr_size])
        if hdr.magic != b"LVFT" or hdr.version != ABI_VERSION or not self._valid_layout(hdr, st.st_size):
            mm.close()
            os.close(fd)
            return None
        self._fd = fd
        self._mmap = mm
        return mm

    def write_slot(
        self,
        *,
        pose_revision: int,
        as_of_ns: int,
        T_world_odom: Any,
        center_xyz: tuple[float, float, float],
        radius_m: float,
        health_flags: int = 0,
        surfaces: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        anchors: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        dynamic_boxes: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    ) -> int:
        """写入备用槽位验证平面、纹理锚点与动态剔除盒，并原子翻转 active_slot。"""
        mm = self._open_rw()
        hdr = LiveFrontendFeaturesHeader.from_buffer_copy(mm)
        next_slot = 1 if hdr.active_slot == 0 else 0
        slot_off = self._hdr_size + next_slot * int(hdr.slot_bytes)
        surf_sz = ctypes.sizeof(VerifiedSurfaceShmRecord)
        anch_sz = ctypes.sizeof(RefinedTextureAnchorShmRecord)
        dyn_sz = ctypes.sizeof(DynamicExclusionBoxShmRecord)
        surf_off = slot_off
        anch_off = surf_off + int(hdr.max_surfaces) * surf_sz
        dyn_off = anch_off + int(hdr.max_anchors) * anch_sz

        n_surf = min(len(surfaces), int(hdr.max_surfaces))
        for idx in range(n_surf):
            row = surfaces[idx]
            rec = VerifiedSurfaceShmRecord.from_buffer(mm, surf_off + idx * surf_sz)
            rec.physical_group_hash = stable_hash64(str(row.get("physical_group_id", "")))
            rec.anchor_hash = stable_hash64(str(row.get("anchor_id", "")))
            ctr = row.get("center_W", (0.0, 0.0, 0.0))
            nrm = row.get("normal_W", (0.0, 0.0, 1.0))
            bds = row.get("support_bounds_W", ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
            for k in range(3):
                rec.center_xyz[k] = float(ctr[k])
                rec.normal_xyz[k] = float(nrm[k])
                rec.bounds_min[k] = float(bds[0][k])
                rec.bounds_max[k] = float(bds[1][k])
            rec.offset_W = float(row.get("offset_W", 0.0))
            rec.static_prior = float(row.get("static_prior", 1.0))
            cov = row.get("plane_cov") or (0.0,) * 9
            for k in range(9):
                rec.plane_cov[k] = float(cov[k])
            rec.capture_watermark = int(row.get("capture_watermark", 0))

        n_anch = min(len(anchors), int(hdr.max_anchors))
        for idx in range(n_anch):
            row = anchors[idx]
            rec = RefinedTextureAnchorShmRecord.from_buffer(mm, anch_off + idx * anch_sz)
            pos = row.get("pos_xyz", (0.0, 0.0, 0.0))
            nrm = row.get("normal_xyz", (0.0, 0.0, 1.0))
            for k in range(3):
                rec.pos_xyz[k] = float(pos[k])
                rec.normal_xyz[k] = float(nrm[k])
            rec.gradient_norm = float(row.get("gradient_norm", 0.0))
            rec.voxel_m = float(row.get("voxel_m", 0.05))
            rec.anchor_hash = stable_hash64(str(row.get("anchor_id", "")))
            patch = row.get("patch_7x7") or (0.0,) * 49
            for k in range(49):
                rec.patch_7x7[k] = float(patch[k])

        n_dyn = min(len(dynamic_boxes), int(hdr.max_dynamic_boxes))
        for idx in range(n_dyn):
            row = dynamic_boxes[idx]
            rec = DynamicExclusionBoxShmRecord.from_buffer(mm, dyn_off + idx * dyn_sz)
            bmin = row.get("bounds_min", (0.0, 0.0, 0.0))
            bmax = row.get("bounds_max", (0.0, 0.0, 0.0))
            vel = row.get("vel_xyz", (0.0, 0.0, 0.0))
            for k in range(3):
                rec.bounds_min[k] = float(bmin[k])
                rec.bounds_max[k] = float(bmax[k])
                rec.vel_xyz[k] = float(vel[k])
            rec.valid_until_ns = int(row.get("valid_until_ns", -1))

        mat = np.asarray(T_world_odom, dtype=np.float64).reshape(16)
        next_gen = int(hdr.generation) + 1
        hdr.slot_surface_count[next_slot] = n_surf
        hdr.slot_anchor_count[next_slot] = n_anch
        hdr.slot_dynamic_box_count[next_slot] = n_dyn
        hdr.slot_health_flags[next_slot] = int(health_flags)
        hdr.slot_generation[next_slot] = next_gen
        hdr.slot_pose_revision[next_slot] = int(pose_revision)
        hdr.slot_as_of_ns[next_slot] = int(as_of_ns)
        for k in range(16):
            hdr.slot_T_world_odom[next_slot][k] = float(mat[k])
            hdr.T_world_odom[k] = float(mat[k])
        for k in range(3):
            hdr.slot_center_xyz[next_slot][k] = float(center_xyz[k])
            hdr.center_xyz[k] = float(center_xyz[k])
        hdr.slot_radius_m[next_slot] = float(radius_m)
        hdr.radius_m = float(radius_m)
        hdr.pose_revision = int(pose_revision)
        hdr.as_of_ns = int(as_of_ns)
        hdr.health_flags = int(health_flags)
        hdr.active_slot = next_slot
        hdr.generation = next_gen
        _publish_header(mm, hdr)
        return next_gen

    def read_latest(self) -> dict[str, Any] | None:
        """读取当前稳定的前端验证平面、细化纹理锚点与动态剔除盒。"""
        mm = self._open_ro() if self.readonly else self._open_rw()
        if mm is None:
            return None
        seq = _sequence_address(mm, LiveFrontendFeaturesHeader)
        for _ in range(8):
            before = _load(seq, _ACQUIRE)
            if before & 1:
                continue
            hdr = LiveFrontendFeaturesHeader.from_buffer_copy(mm)
            if hdr.seq_lock != before:
                continue
            slot_idx = int(hdr.active_slot)
            if slot_idx not in (0, 1):
                continue
            gen = int(hdr.slot_generation[slot_idx])
            if gen == 0:
                return None
            if gen != hdr.generation or not self._valid_layout(hdr, len(mm)):
                continue
            if (hdr.slot_surface_count[slot_idx] > hdr.max_surfaces
                    or hdr.slot_anchor_count[slot_idx] > hdr.max_anchors
                    or hdr.slot_dynamic_box_count[slot_idx] > hdr.max_dynamic_boxes):
                continue
            slot_off = self._hdr_size + slot_idx * int(hdr.slot_bytes)
            surf_sz = ctypes.sizeof(VerifiedSurfaceShmRecord)
            anch_sz = ctypes.sizeof(RefinedTextureAnchorShmRecord)
            dyn_sz = ctypes.sizeof(DynamicExclusionBoxShmRecord)
            surf_off = slot_off
            anch_off = surf_off + int(hdr.max_surfaces) * surf_sz
            dyn_off = anch_off + int(hdr.max_anchors) * anch_sz

            surfaces = []
            for idx in range(int(hdr.slot_surface_count[slot_idx])):
                rec = VerifiedSurfaceShmRecord.from_buffer_copy(
                    mm[surf_off + idx * surf_sz : surf_off + (idx + 1) * surf_sz]
                )
                surfaces.append(
                    {
                        "physical_group_hash": int(rec.physical_group_hash),
                        "anchor_hash": int(rec.anchor_hash),
                        "center_xyz": tuple(float(rec.center_xyz[k]) for k in range(3)),
                        "normal_xyz": tuple(float(rec.normal_xyz[k]) for k in range(3)),
                        "offset_W": float(rec.offset_W),
                        "static_prior": float(rec.static_prior),
                        "bounds_min": tuple(float(rec.bounds_min[k]) for k in range(3)),
                        "bounds_max": tuple(float(rec.bounds_max[k]) for k in range(3)),
                        "plane_cov": tuple(float(rec.plane_cov[k]) for k in range(9)),
                        "capture_watermark": int(rec.capture_watermark),
                    }
                )
            anchors = []
            for idx in range(int(hdr.slot_anchor_count[slot_idx])):
                rec = RefinedTextureAnchorShmRecord.from_buffer_copy(
                    mm[anch_off + idx * anch_sz : anch_off + (idx + 1) * anch_sz]
                )
                anchors.append(
                    {
                        "pos_xyz": tuple(float(rec.pos_xyz[k]) for k in range(3)),
                        "normal_xyz": tuple(float(rec.normal_xyz[k]) for k in range(3)),
                        "gradient_norm": float(rec.gradient_norm),
                        "voxel_m": float(rec.voxel_m),
                        "anchor_hash": int(rec.anchor_hash),
                        "patch_7x7": tuple(float(rec.patch_7x7[k]) for k in range(49)),
                    }
                )
            dynamic_boxes = []
            for idx in range(int(hdr.slot_dynamic_box_count[slot_idx])):
                rec = DynamicExclusionBoxShmRecord.from_buffer_copy(
                    mm[dyn_off + idx * dyn_sz : dyn_off + (idx + 1) * dyn_sz]
                )
                dynamic_boxes.append(
                    {
                        "bounds_min": tuple(float(rec.bounds_min[k]) for k in range(3)),
                        "bounds_max": tuple(float(rec.bounds_max[k]) for k in range(3)),
                        "vel_xyz": tuple(float(rec.vel_xyz[k]) for k in range(3)),
                        "valid_until_ns": int(rec.valid_until_ns),
                    }
                )
            if _unchanged(seq, before):
                return {
                    "generation": gen,
                    "pose_revision": int(hdr.slot_pose_revision[slot_idx]),
                    "as_of_ns": int(hdr.slot_as_of_ns[slot_idx]),
                    "T_world_odom": np.asarray(
                        [float(hdr.slot_T_world_odom[slot_idx][k]) for k in range(16)],
                        dtype=np.float64,
                    ).reshape(4, 4),
                    "center_xyz": tuple(float(hdr.slot_center_xyz[slot_idx][k]) for k in range(3)),
                    "radius_m": float(hdr.slot_radius_m[slot_idx]),
                    "health_flags": int(hdr.slot_health_flags[slot_idx]),
                    "surfaces": surfaces,
                    "anchors": anchors,
                    "dynamic_boxes": dynamic_boxes,
                }
        return None

    def close(self) -> None:
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
