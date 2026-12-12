"""读取原始采集批次，按逐束里程计和杆臂归档到可独立修订的关键帧锚。"""

from __future__ import annotations

import filecmp
import json
import re
import shutil
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock

import numpy as np

from ...common.geometry import SE3
from ...common.geometry.rigid import inverse_transform
from ...common.geometry.pose_buffer import DEFAULT_MAX_PAIR_DT_S
from ...common.runtime_io import atomic_write_text
from ...perception.dynamic_lidar_filter import (
    DynamicLidarFilterConfig, Se3Trajectory, ray_protection,
)
from .map_core_bridge import BeamEvidence, FrameEvidenceBatch, build_frame_batch, capture_anchor


SCAN_NAME = re.compile(r"scan_(\d+)_(\d+)")
RAY_DTYPE = np.dtype([("index", "i8"), ("stamp_ns", "i8"), ("origin", "f8", 3),
                      ("endpoint", "f8", 3), ("clear", "i4")])


@dataclass(frozen=True)
class _ScanAnchor:
    key: tuple
    stamp_ns: int
    T_odom_body: np.ndarray


class RawScanSpool:
    """保留未收到锚或测时配对的源包，重试已经准备好的提交使用完全相同的内容。"""

    def __init__(self, spool: Path, bridge, config):
        self.directory = spool
        self.bridge = bridge
        self.config = config
        self.clear_config = DynamicLidarFilterConfig(
            voxel_m=config.dynamic_voxel_m, surface_tolerance_m=config.dynamic_surface_tolerance_m,
            vertical_beam_gait_margin_deg=config.dynamic_vertical_beam_gait_margin_deg,
            azimuth_guard_deg=config.dynamic_azimuth_guard_deg)
        self._lock = Lock()
        spool.mkdir(parents=True, exist_ok=True)
        self._odometry = sqlite3.connect(spool / "raw_scan_odometry.sqlite", check_same_thread=False)
        with self._odometry:
            self._odometry.execute("PRAGMA journal_mode=WAL")
            self._odometry.execute("CREATE TABLE IF NOT EXISTS odometry (stamp INTEGER PRIMARY KEY, pose BLOB NOT NULL)")
            self._odometry.execute("CREATE TABLE IF NOT EXISTS anchors "
                                   "(epoch INTEGER, seq INTEGER, stamp INTEGER, pose BLOB NOT NULL, PRIMARY KEY(epoch,seq))")
            self._odometry.execute("CREATE INDEX IF NOT EXISTS anchor_times ON anchors(epoch, stamp, seq)")
        self.pending = 0
        self.committed = 0
        self._seen_keys = set()
        identity = bridge.evidence_view.latest().key
        with self._odometry:
            self._odometry.execute("CREATE TABLE IF NOT EXISTS session (map_id TEXT, session_id TEXT)")
            known = self._odometry.execute("SELECT map_id, session_id FROM session").fetchone()
            value = (identity.map_id, bridge.local_id(identity.session_id))
            if known is None:
                self._odometry.execute("INSERT INTO session VALUES (?,?)", value)
            elif known != value:
                raise ValueError("原始采集缓存已绑定其他地图会话")

    def add_odometry(self, stamp_ns, T_odom_body):
        """仅收缓存未经全局修订的原始里程计，线程间交换不可变快照。"""
        with self._lock, self._odometry:
            self._odometry.execute("INSERT OR IGNORE INTO odometry VALUES (?, ?)",
                                   (stamp_ns, np.asarray(T_odom_body, dtype="<f8").tobytes()))

    def register_keyframe(self, frame):
        """记录优化前的里程计锚，晚到原包在图优化及进程重启后仍可定位。"""
        if frame.key in self._seen_keys:
            return
        with self._lock, self._odometry:
            self._odometry.execute("INSERT OR IGNORE INTO anchors VALUES (?, ?, ?, ?)",
                                   (*frame.key, frame.stamp_ns, np.asarray(frame.T_odom_body, dtype="<f8").tobytes()))
        self._seen_keys.add(frame.key)

    def _anchor(self, epoch, stamp):
        with self._lock:
            row = self._odometry.execute(
                "SELECT seq, stamp, pose FROM anchors WHERE epoch=? AND stamp<=? ORDER BY stamp DESC, seq DESC LIMIT 1",
                (epoch, stamp)).fetchone()
            if row is None:
                row = self._odometry.execute(
                    "SELECT seq, stamp, pose FROM anchors WHERE epoch=? ORDER BY stamp, seq LIMIT 1", (epoch,)).fetchone()
        if row is None:
            return None
        seq, anchor_ns, pose = row
        return _ScanAnchor((epoch, seq), anchor_ns, np.frombuffer(pose, dtype="<f8").reshape(4, 4))

    def close(self):
        with self._lock:
            self._odometry.close()

    def _trajectory(self, query_ns):
        first_ns, last_ns = int(query_ns.min()), int(query_ns.max())
        with self._lock:
            lo, = self._odometry.execute("SELECT max(stamp) FROM odometry WHERE stamp<=?", (first_ns,)).fetchone()
            hi, = self._odometry.execute("SELECT min(stamp) FROM odometry WHERE stamp>=?", (last_ns,)).fetchone()
            if lo is None or hi is None:
                return None
            rows = list(self._odometry.execute(
                "SELECT stamp, pose FROM odometry WHERE stamp BETWEEN ? AND ? ORDER BY stamp", (lo, hi)))
        axis = np.array([row[0] for row in rows], dtype=np.int64)
        left = np.searchsorted(axis, query_ns, side="right") - 1
        right = np.searchsorted(axis, query_ns, side="left")
        if np.any(np.maximum(query_ns - axis[left], axis[right] - query_ns) > DEFAULT_MAX_PAIR_DT_S * 1e9):
            return None
        samples = [((stamp - lo) * 1e-9, np.frombuffer(raw, dtype="<f8").reshape(4, 4)) for stamp, raw in rows]
        return Se3Trajectory(samples, max_boundary_pad_s=0.0), lo, hi

    def _prepare(self, directory, frame, snapshot):
        metadata = json.loads((directory / "metadata.json").read_bytes())
        epoch, stamp = map(int, SCAN_NAME.fullmatch(directory.name).groups())
        if metadata["epoch"] != epoch or metadata["stamp_ns"] != stamp:
            raise ValueError("原始扫描批次与目录身份不一致")
        if metadata["time_model"] == "unknown":
            return None
        count = metadata["point_count"]
        if count:
            rays = np.loadtxt(directory / "rays.tsv", dtype=RAY_DTYPE, ndmin=1)
        else:
            rays = np.empty(0, dtype=RAY_DTYPE)
        if (len(rays) != count or len(np.unique(rays["index"])) != count or np.any(rays["index"] < 0)
                or not np.isfinite(rays["endpoint"]).all() or not np.isfinite(rays["origin"]).all()
                or not np.isin(rays["clear"], [0, 1]).all()):
            raise ValueError("原始射线数量、来源序号或坐标无效")
        times = rays["stamp_ns"]
        ref_ns = int(times.max()) if count else stamp
        trajectory = self._trajectory(times if count else np.array([stamp], dtype=np.int64))
        if trajectory is None:
            return None
        motion, base_ns, odometry_available_ns = trajectory
        mount = SE3(metadata["T_body_lidar"]).matrix
        T_anchor_odom = inverse_transform(frame.T_odom_body)
        T_anchor_ray = T_anchor_odom @ motion.poses_at((times - base_ns) * 1e-9) @ mount
        origins = (T_anchor_ray[:, :3, :3] @ rays["origin"][..., None])[..., 0] + T_anchor_ray[:, :3, 3]
        endpoints = (T_anchor_ray[:, :3, :3] @ rays["endpoint"][..., None])[..., 0] + T_anchor_ray[:, :3, 3]
        limits, unobstructed = ray_protection(rays["endpoint"], rays["origin"], self.clear_config)
        limits[rays["clear"] == 0] = 0.0
        beams = BeamEvidence(endpoints, origins, times - ref_ns, limits, rays["index"],
                             self.config.adaptive_geometry.range_sigma_m, unobstructed)
        anchor = self.bridge.local_id(capture_anchor(frame.key))
        capture = metadata["capture_id"]
        if capture != f"lidar:{epoch}:{stamp}":
            raise ValueError("扫描身份与原始采集戳不匹配")
        learned = max(int(metadata["learned_ns"]), odometry_available_ns, frame.stamp_ns, snapshot.key.as_of_ns)
        calibration = json.dumps([metadata["frame_id"], metadata["T_body_lidar"]], separators=(",", ":"))
        T_anchor_capture = T_anchor_odom @ motion.pose_at((ref_ns - base_ns) * 1e-9)
        return build_frame_batch(
            snapshot.key, self.bridge.local_id(capture), anchor, ref_ns, learned, calibration, beams, np.asarray(snapshot.anchors[anchor]),
            self.config.surface, source_kind="raw_lidar", T_anchor_capture=T_anchor_capture, lifecycle=self.bridge.lifecycle)

    def drain(self, store, *, through_ns=None):
        """首次可定位时冻结批次，收据返回后移入本次运行的原始采集归档。"""
        scans = []
        for path in self.directory.glob("scan_*"):
            match = SCAN_NAME.fullmatch(path.name)
            if match and path.is_dir() and not path.is_symlink():
                epoch, stamp = map(int, match.groups())
                if through_ns is None or stamp <= through_ns:
                    scans.append((epoch, stamp, path))
        self.pending = 0
        if scans and len(self._seen_keys) < len(store.keyframes):
            for frame in store.keyframes.values():
                self.register_keyframe(frame)
        failures = []
        for epoch, stamp, directory in sorted(scans):
            try:
                self._consume(epoch, stamp, directory)
            except (OSError, ValueError, RuntimeError) as error:
                self.pending += 1
                failures.append(error)
        if failures:
            raise failures[0]

    def _consume(self, epoch, stamp, directory):
        archive = self.directory / "archived_scans" / directory.name
        if archive.is_dir():
            same_capture = all(filecmp.cmp(directory / f, archive / f, shallow=False)
                               for f in ("metadata.json", "rays.tsv"))
            if not same_capture:
                raise ValueError(f"已归档采集身份与重传内容冲突：{directory.name}")
            shutil.rmtree(directory)
            return
        prepared = directory / "prepared_frame.json"
        if prepared.is_file():
            batch = FrameEvidenceBatch(**json.loads(prepared.read_bytes()))
        else:
            frame = self._anchor(epoch, stamp)
            if frame is None:
                self.pending += 1
                return
            snapshot = self.bridge.evidence_view.latest()
            if self.bridge.local_id(capture_anchor(frame.key)) not in snapshot.anchors:
                self.pending += 1
                return
            batch = self._prepare(directory, frame, snapshot)
            if batch is None:
                self.pending += 1
                return
            atomic_write_text(prepared, json.dumps(asdict(batch), allow_nan=False))
        receipt = self.bridge.submit(batch)
        if receipt.batch_id != batch.batch_id:
            raise RuntimeError("建档收据与提交批次不匹配")
        atomic_write_text(directory / "map_receipt.json", json.dumps({
            "batch_id": receipt.batch_id, "end_offset": receipt.end_offset, "pose_revision": receipt.pose_revision,
            "anchor_id": batch.observations[0]["submap_id"]}))
        archive.parent.mkdir(exist_ok=True)
        directory.rename(archive)
        (archive / prepared.name).unlink()
        self.committed += 1
