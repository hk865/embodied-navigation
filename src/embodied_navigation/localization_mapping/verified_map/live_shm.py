"""与 C++17 live_map_shm.hpp 严格对齐的双缓冲零拷贝 /dev/shm 共享内存读写封装。"""

from __future__ import annotations

import ctypes
import math
import mmap
import os
import stat
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from embodied_navigation.common.geometry.rigid import as_transform, pose_difference, validate_rotation

ABI_VERSION = 1
FLAG_REPROJECT_REQUIRED = 1 << 0
HEALTH_COVARIANCE_VALID = 1 << 0
HEALTH_DEGRADED_VIO = 1 << 1
HEALTH_DEGRADED_LIDAR = 1 << 2
HEALTH_TRANSFORM_INVALID = 1 << 3

if sys.byteorder != "little" or ctypes.sizeof(ctypes.c_void_p) != 8:
    raise RuntimeError("live map ABI requires a 64-bit little-endian host")

# Linux 与 C++ __atomic 内建函数使用相同的内存序和对齐原子字。GIL 不能同步其他进程。
_atomic = ctypes.PyDLL("libatomic.so.1")
_lock_free = _atomic.__atomic_is_lock_free
_lock_free.argtypes = [ctypes.c_size_t, ctypes.c_void_p]
_lock_free.restype = ctypes.c_bool
if not _lock_free(8, None):
    raise RuntimeError("live map ABI requires lock-free 64-bit atomics")
_load = _atomic.__atomic_load_8
_load.argtypes = [ctypes.c_void_p, ctypes.c_int]
_load.restype = ctypes.c_uint64
_store = _atomic.__atomic_store_8
_store.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
_store.restype = None
_claim = _atomic.__atomic_compare_exchange_8
_claim.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64,
                   ctypes.c_bool, ctypes.c_int, ctypes.c_int]
_claim.restype = ctypes.c_bool
_fence = _atomic.atomic_thread_fence
_fence.argtypes = [ctypes.c_int]
_fence.restype = None
_RELAXED, _ACQUIRE, _RELEASE, _ACQ_REL = 0, 2, 3, 4
_UINT32_MAX = (1 << 32) - 1
_UINT64_MAX = (1 << 64) - 1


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
        # 前四字存快照摘要，第五字存最近一次强制重投影的世代。
        ("reserved", ctypes.c_uint64 * 7),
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


def compute_pose_jump_requires_reproject(
    prev_T: Any,
    curr_T: Any,
    *,
    pos_thresh_m: float = 0.15,
    yaw_thresh_deg: float = 3.0,
) -> bool:
    """检测三维平移与整体旋转跳变，拒绝损坏的外部刚体变换。"""
    if prev_T is None or curr_T is None:
        return prev_T is not curr_T
    try:
        a, b = (as_transform(np.asarray(t, dtype=np.float64)) for t in (prev_T, curr_T))
        for matrix in (a, b):
            validate_rotation(matrix[:3, :3], "T_world_odom")
    except (TypeError, ValueError, OverflowError):
        return True
    pos_jump, angle = pose_difference(a, b)
    # 消除由 arccos 舍入引起的恰好 3° 边界误判。
    return pos_jump > pos_thresh_m or math.degrees(angle) > yaw_thresh_deg + 1e-10


def stable_hash64(value: str) -> int:
    """为字符串组名或锚点 ID 生成确定性 64 位无符号哈希，供 C++ 与 Python 共享比较。"""
    h = 14695981039346656037
    for byte in value.encode("utf-8"):
        h ^= byte
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


class _Mapping:
    """双槽的单写者协议。文件换代使用新 inode，读取只接纳未被替换的完整快照。"""

    def __init__(self, path, readonly):
        self.path = Path(path)
        self.readonly = bool(readonly)
        self._mmap: mmap.mmap | None = None
        self._hdr_size = ctypes.sizeof(self._header)
        self._writable = False
        self._identity = None
        self._published_seq = None

    def close(self) -> None:
        """关闭映射及其托管的文件描述符，可重复调用。"""
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
            self._identity = None
            self._published_seq = None

    def publication_current(self):
        """同键去重前核对原文件、长度和已完成写入的序号。"""
        if self._published_seq is None or not self._current():
            return False
        hdr = self._header_copy(self._mmap)
        return hdr is not None and hdr.seq_lock == self._published_seq

    @staticmethod
    def _file_key(st):
        return st.st_dev, st.st_ino, st.st_size

    def _current(self):
        try:
            return self._mmap is not None and self._identity == self._file_key(self.path.stat())
        except OSError:
            return False

    def _map_existing(self, *, write=False):
        if self._current() and (not write or self._writable):
            return self._mmap
        self.close()
        try:
            fd = os.open(self.path, os.O_NONBLOCK | (os.O_RDWR if write else os.O_RDONLY))
            try:
                st = os.fstat(fd)
                if (not stat.S_ISREG(st.st_mode) or st.st_size < self._hdr_size
                        or st.st_size > self._hdr_size + 2 * _UINT32_MAX):
                    return None
                access = mmap.ACCESS_WRITE if write else mmap.ACCESS_READ
                self._mmap = mmap.mmap(fd, st.st_size, access=access)
                self._identity = self._file_key(st)
                self._writable = write
            finally:
                # mmap 自身持有描述符副本，不再保留第二个 fd。
                os.close(fd)
        except FileNotFoundError:
            return None
        except (OSError, ValueError, OverflowError):
            if write:
                raise
            return None
        return self._mmap

    def _replace(self, hdr):
        self.close()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        total = self._hdr_size + 2 * hdr.slot_bytes
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name + ".")
        try:
            # 在发布前确认空间可用，避免 tmpfs 空间耗尽后首次写页触发 SIGBUS。
            os.posix_fallocate(fd, 0, total)
            if os.pwrite(fd, bytes(hdr), 0) != self._hdr_size:
                raise OSError("short live map header write")
            mm = mmap.mmap(fd, total, access=mmap.ACCESS_WRITE)
            try:
                self._identity = self._file_key(os.fstat(fd))
                os.replace(tmp, self.path)
            except BaseException:
                mm.close()
                raise
            self._mmap = mm
            self._writable = True
        finally:
            os.close(fd)
            Path(tmp).unlink(missing_ok=True)

    def _capacities(self, obj):
        return tuple(getattr(obj, name) for name in self._capacity_fields)

    def _header_copy(self, mm):
        if not self._current():
            return None
        address = np.frombuffer(mm, np.uint64, 1).ctypes.data + self._header.seq_lock.offset
        seq = _load(address, _ACQUIRE)
        if seq & 1:
            return None
        hdr = self._header.from_buffer_copy(mm)
        if (hdr.seq_lock != seq or hdr.magic != self._magic or hdr.version != ABI_VERSION
                or hdr.active_slot > 1 or hdr.slot_bytes != self._slot_bytes(*self._capacities(hdr))
                or len(mm) != self._hdr_size + 2 * hdr.slot_bytes):
            return None
        return hdr if self._unchanged(mm, seq) else None

    def _unchanged(self, mm, seq):
        if not self._current():
            return False
        address = np.frombuffer(mm, np.uint64, 1).ctypes.data + self._header.seq_lock.offset
        _fence(_ACQUIRE)
        return _load(address, _RELAXED) == seq and self._current()

    def _prepare(self, pose_revision, as_of_ns):
        # ctypes 对越界整数会静默截断，可能把未来或错误的位姿水印变成已知代。
        if not 0 <= int(pose_revision) <= _UINT64_MAX or not 0 <= int(as_of_ns) < 1 << 63:
            raise ValueError("invalid live map timestamps")
        if self.readonly:
            raise PermissionError("read-only live map")
        capacities = self._capacities(self)
        slot_bytes = self._slot_bytes(*capacities)
        if any(n < 0 or n > _UINT32_MAX for n in capacities) or slot_bytes > _UINT32_MAX:
            raise ValueError("invalid live map capacities")
        mm = self._map_existing(write=True)
        old = self._header_copy(mm) if mm is not None else None
        if old is not None and self._capacities(old) == capacities:
            hdr = old
        else:
            hdr = self._header(magic=self._magic, version=ABI_VERSION, slot_bytes=slot_bytes)
            for field, n in zip(self._capacity_fields, capacities):
                setattr(hdr, field, n)
            if old is not None:
                hdr.generation = old.generation
                if self._magic == b"LVPL":
                    hdr.reserved[4] = old.reserved[4]
            self._replace(hdr)
        if hdr.generation == _UINT64_MAX:
            raise OverflowError("live map generation exhausted")
        return hdr, 1 - hdr.active_slot

    def _publish(self, hdr, slot, chunks):
        # 所有可能因输入格式而失败的序列化都在本地完成，奇数窗内只搬运字节。
        mm = self._mmap
        base = np.frombuffer(mm, np.uint64, 1).ctypes.data
        seq_address = base + self._header.seq_lock.offset
        payload = [(offset, memoryview(chunk).cast("B")) for offset, chunk in chunks]
        slot_start = self._hdr_size + slot * hdr.slot_bytes
        hdr.active_slot = slot
        hdr.generation = hdr.slot_generation[slot]
        words = (ctypes.c_uint64 * (self._hdr_size // 8)).from_buffer(hdr)
        expected = ctypes.c_uint64(hdr.seq_lock)
        if not self._current() or not _claim(seq_address, expected, expected.value + 1, False, _ACQ_REL, _RELAXED):
            raise RuntimeError("concurrent live map replacement or write")
        for offset, chunk in payload:
            start = slot_start + offset
            mm[start:start + len(chunk)] = chunk
        for i, word in enumerate(words):
            if base + 8 * i != seq_address:
                _store(base + 8 * i, word, _RELAXED)
        _store(seq_address, hdr.seq_lock + 2, _RELEASE)
        if not self._current():
            raise RuntimeError("live map replaced during write")
        self._published_seq = hdr.seq_lock + 2
        return int(hdr.generation)

    def _latest(self, metadata_only=False):
        for _ in range(8):
            mm = self._map_existing()
            if mm is None:
                return None
            hdr = self._header_copy(mm)
            if hdr is None:
                time.sleep(0)
                continue
            i = hdr.active_slot
            if (not hdr.generation or hdr.as_of_ns < 0 or hdr.slot_generation[i] != hdr.generation
                    or hdr.pose_revision != hdr.slot_pose_revision[i] or hdr.as_of_ns != hdr.slot_as_of_ns[i]):
                return None
            result = self._copy_slot(mm, hdr, i, metadata_only)
            if self._unchanged(mm, hdr.seq_lock):
                return result
        return None


class LivePlannerShm(_Mapping):
    """局部规划三态体素、2.5D ESDF 与动态轨迹预测的双缓冲共享内存视图。"""

    _header = LivePlannerShmHeader
    _magic = b"LVPL"
    _capacity_fields = ("max_cells", "max_tracks")

    def __init__(
        self,
        path: str | Path,
        *,
        max_cells: int = 320_000,
        max_tracks: int = 64,
        readonly: bool = False,
    ) -> None:
        super().__init__(path, readonly)
        self.max_cells = int(max_cells)
        self.max_tracks = int(max_tracks)

    def _slot_bytes(self, max_cells: int, max_tracks: int) -> int:
        return planner_tracks_offset(max_cells) + max_tracks * ctypes.sizeof(DynamicTrackShmRecord)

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
        """向备用槽位零拷贝写入局部三态体素、2.5D ESDF 与预测轨迹并原子翻转世代号。"""
        raw_arr = np.ascontiguousarray(raw, dtype=np.int8)
        inf_arr = np.ascontiguousarray(inflated, dtype=np.int8)
        esdf_arr = np.ascontiguousarray(esdf, dtype=np.float32)
        if raw_arr.shape != inf_arr.shape or raw_arr.shape != esdf_arr.shape or raw_arr.ndim != 3:
            raise ValueError("raw/inflated/esdf must have matching 3D shapes")
        sx, sy, sz = map(int, raw_arr.shape)
        n_cells = sx * sy * sz
        n_tracks = len(tracks)
        if not n_cells or n_cells > self.max_cells or n_tracks > self.max_tracks:
            raise ValueError("invalid planner cell or track count")
        origin = np.asarray(origin_xyz, dtype=float).reshape(3)
        if not np.isfinite(origin).all() or not math.isfinite(voxel_m) or voxel_m <= 0:
            raise ValueError("invalid planner grid")
        digest = bytes.fromhex(map_token) if map_token else bytes(32)
        if len(digest) != 32:
            raise ValueError("map_token must be a SHA-256 digest")
        records = (DynamicTrackShmRecord * n_tracks)()
        for idx, rec in enumerate(records):
            item = tracks[idx]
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
            if fc is None:
                fc = ()
            for step in range(5):
                pt = fc[step] if step < len(fc) else (fc[-1] if fc else pos)
                for k in range(3):
                    rec.forecast_xyz[step * 3 + k] = float(pt[k])

        hdr, next_slot = self._prepare(pose_revision, as_of_ns)
        flags = FLAG_REPROJECT_REQUIRED if reproject_required else 0
        next_gen = int(hdr.generation) + 1
        hdr.reserved[:4] = np.frombuffer(digest, dtype="<u8")
        if reproject_required:
            hdr.reserved[4] = next_gen
        hdr.slot_track_count[next_slot] = n_tracks
        hdr.slot_generation[next_slot] = next_gen
        hdr.slot_shape[next_slot][0] = sx
        hdr.slot_shape[next_slot][1] = sy
        hdr.slot_shape[next_slot][2] = sz
        hdr.slot_shape[next_slot][3] = n_cells
        for k in range(3):
            hdr.slot_origin_xyz[next_slot][k] = float(origin[k])
            hdr.origin_xyz[k] = float(origin[k])
            hdr.shape[k] = (sx, sy, sz)[k]
        hdr.slot_voxel_m[next_slot] = float(voxel_m)
        hdr.slot_flags[next_slot] = flags
        hdr.slot_pose_revision[next_slot] = int(pose_revision)
        hdr.slot_as_of_ns[next_slot] = int(as_of_ns)
        hdr.voxel_m = float(voxel_m)
        hdr.flags = flags
        hdr.pose_revision = int(pose_revision)
        hdr.as_of_ns = int(as_of_ns)
        return self._publish(hdr, next_slot, (
            (0, raw_arr), (hdr.max_cells, inf_arr), (planner_esdf_offset(hdr.max_cells), esdf_arr),
            (planner_tracks_offset(hdr.max_cells), records),
        ))

    def read_latest(self, *, metadata_only: bool = False) -> dict[str, Any] | None:
        """读取同一世代的数据。只检查切片标识时可略去体素与轨迹复制。"""
        return self._latest(metadata_only)

    def _copy_slot(self, mm, hdr, slot_idx, metadata_only):
        sx, sy, sz, count = hdr.slot_shape[slot_idx]
        n_cells = sx * sy * sz
        n_tracks = hdr.slot_track_count[slot_idx]
        if (not n_cells or n_cells != count or n_cells > hdr.max_cells or n_tracks > hdr.max_tracks
                or hdr.flags != hdr.slot_flags[slot_idx] or tuple(hdr.shape) != (sx, sy, sz)
                or tuple(hdr.origin_xyz) != tuple(hdr.slot_origin_xyz[slot_idx])
                or hdr.voxel_m != hdr.slot_voxel_m[slot_idx] or hdr.reserved[4] > hdr.generation
                or not all(map(math.isfinite, hdr.origin_xyz)) or not math.isfinite(hdr.voxel_m)
                or hdr.voxel_m <= 0):
            return None
        digest = bytes(hdr.reserved)[:32]
        result = {
            "generation": hdr.generation,
            "pose_revision": hdr.pose_revision,
            "as_of_ns": hdr.as_of_ns,
            "origin_xyz": tuple(hdr.origin_xyz),
            "voxel_m": hdr.voxel_m,
            "shape": (sx, sy, sz),
            "flags": hdr.flags,
            "reproject_required": bool(hdr.flags & FLAG_REPROJECT_REQUIRED),
            "map_token": digest.hex() if any(digest) else "",
            "last_reproject_generation": hdr.reserved[4],
        }
        if metadata_only:
            return result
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
        result.update(raw=raw, inflated=inflated, esdf=esdf, tracks=tracks)
        return result


class LiveFrontendFeaturesShm(_Mapping):
    """前端验证平面块、细化纹理锚点与动态剔除盒的双缓冲共享内存视图。"""

    _header = LiveFrontendFeaturesHeader
    _magic = b"LVFT"
    _capacity_fields = ("max_surfaces", "max_anchors", "max_dynamic_boxes")

    def __init__(
        self,
        path: str | Path,
        *,
        max_surfaces: int = 512,
        max_anchors: int = 512,
        max_dynamic_boxes: int = 64,
        readonly: bool = False,
    ) -> None:
        super().__init__(path, readonly)
        self.max_surfaces = int(max_surfaces)
        self.max_anchors = int(max_anchors)
        self.max_dynamic_boxes = int(max_dynamic_boxes)

    def _slot_bytes(self, max_surfaces: int, max_anchors: int, max_dynamic_boxes: int) -> int:
        return (
            max_surfaces * ctypes.sizeof(VerifiedSurfaceShmRecord)
            + max_anchors * ctypes.sizeof(RefinedTextureAnchorShmRecord)
            + max_dynamic_boxes * ctypes.sizeof(DynamicExclusionBoxShmRecord)
        )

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
        n_surf, n_anch, n_dyn = len(surfaces), len(anchors), len(dynamic_boxes)
        if n_surf > self.max_surfaces or n_anch > self.max_anchors or n_dyn > self.max_dynamic_boxes:
            raise ValueError("frontend feature counts exceed shared memory capacity")
        mat = np.asarray(T_world_odom, dtype=float).reshape(16)
        center = np.asarray(center_xyz, dtype=float).reshape(3)
        if not (np.isfinite(mat).all() and np.isfinite(center).all() and math.isfinite(radius_m) and radius_m >= 0):
            raise ValueError("invalid frontend geometry")
        surface_records = (VerifiedSurfaceShmRecord * n_surf)()
        anchor_records = (RefinedTextureAnchorShmRecord * n_anch)()
        box_records = (DynamicExclusionBoxShmRecord * n_dyn)()
        for row, rec in zip(surfaces, surface_records):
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
            cov = np.asarray(row["plane_cov"]).reshape(9) if row.get("plane_cov") is not None else (0.0,) * 9
            for k in range(9):
                rec.plane_cov[k] = float(cov[k])
            rec.capture_watermark = int(row.get("capture_watermark", 0))

        for row, rec in zip(anchors, anchor_records):
            pos = row.get("pos_xyz", (0.0, 0.0, 0.0))
            nrm = row.get("normal_xyz", (0.0, 0.0, 1.0))
            for k in range(3):
                rec.pos_xyz[k] = float(pos[k])
                rec.normal_xyz[k] = float(nrm[k])
            rec.gradient_norm = float(row.get("gradient_norm", 0.0))
            rec.voxel_m = float(row.get("voxel_m", 0.05))
            rec.anchor_hash = stable_hash64(str(row.get("anchor_id", "")))
            patch = np.asarray(row["patch_7x7"]).reshape(49) if row.get("patch_7x7") is not None else (0.0,) * 49
            for k in range(49):
                rec.patch_7x7[k] = float(patch[k])

        for row, rec in zip(dynamic_boxes, box_records):
            bmin = row.get("bounds_min", (0.0, 0.0, 0.0))
            bmax = row.get("bounds_max", (0.0, 0.0, 0.0))
            vel = row.get("vel_xyz", (0.0, 0.0, 0.0))
            for k in range(3):
                rec.bounds_min[k] = float(bmin[k])
                rec.bounds_max[k] = float(bmax[k])
                rec.vel_xyz[k] = float(vel[k])
            rec.valid_until_ns = int(row.get("valid_until_ns", -1))

        hdr, next_slot = self._prepare(pose_revision, as_of_ns)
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
            hdr.slot_center_xyz[next_slot][k] = float(center[k])
            hdr.center_xyz[k] = float(center[k])
        hdr.slot_radius_m[next_slot] = float(radius_m)
        hdr.radius_m = float(radius_m)
        hdr.pose_revision = int(pose_revision)
        hdr.as_of_ns = int(as_of_ns)
        hdr.health_flags = int(health_flags)
        anchor_off = hdr.max_surfaces * ctypes.sizeof(VerifiedSurfaceShmRecord)
        box_off = anchor_off + hdr.max_anchors * ctypes.sizeof(RefinedTextureAnchorShmRecord)
        return self._publish(hdr, next_slot, ((0, surface_records), (anchor_off, anchor_records), (box_off, box_records)))

    def read_latest(self) -> dict[str, Any] | None:
        """读取当前稳定的前端验证平面、细化纹理锚点与动态剔除盒。"""
        return self._latest()

    def _copy_slot(self, mm, hdr, slot_idx, metadata_only):
        if (hdr.slot_surface_count[slot_idx] > hdr.max_surfaces
                or hdr.slot_anchor_count[slot_idx] > hdr.max_anchors
                or hdr.slot_dynamic_box_count[slot_idx] > hdr.max_dynamic_boxes
                or hdr.health_flags != hdr.slot_health_flags[slot_idx]
                or not math.isfinite(hdr.radius_m) or hdr.radius_m < 0
                or not all(map(math.isfinite, hdr.center_xyz)) or not all(map(math.isfinite, hdr.T_world_odom))
                or hdr.radius_m != hdr.slot_radius_m[slot_idx]
                or tuple(hdr.center_xyz) != tuple(hdr.slot_center_xyz[slot_idx])
                or tuple(hdr.T_world_odom) != tuple(hdr.slot_T_world_odom[slot_idx])):
            return None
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
        return {
            "generation": hdr.generation,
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
