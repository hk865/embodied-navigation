"""Keyframe map: lidar clouds plus their ``T_world_body`` poses.

``world`` is the map frame (in mapping mode the first keyframe's odom frame).
Clouds are stored in the lidar frame, voxel-downsampled once on ``add``, and
moved into the world frame on demand with ``T_world_body @ T_body_lidar``, so
pose-graph updates never rewrite point data.

On-disk layout of ``save``/``load``: ``map.json`` (schema
``embodied_navigation_map/v1``) lists keyframes in insertion order with their
key, ``stamp_ns``, ``T_odom_body``, ``T_world_body``, ``T_body_lidar`` and npz
file name; each ``kf_<epoch>_<sequence>.npz`` holds ``points_lidar`` and
``descriptor``.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Iterator

import numpy as np

from ...common.runtime_io import load_json
from .keyframes import decode_estimate, Keyframe, VisualObservation, transform_points, voxel_downsample

SCHEMA = "embodied_navigation_map/v1"


@contextlib.contextmanager
def _map_lock(directory: Path, *, exclusive: bool):
    """目录级文件锁：直接对地图目录 fd 加 ``flock``，只读读者与写者无需写锁文件即可互斥。"""
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _validate_existing_manifest(directory: Path, map_json_path: Path) -> set[str]:
    """严格校验既有 ``map.json``（拒绝对软链、损坏或越界清单执行覆盖与清理）。"""
    if map_json_path.is_symlink():
        raise ValueError(f"{directory}: refusing to overwrite symlinked map.json")
    if not map_json_path.exists():
        return set()
    if not map_json_path.is_file():
        raise ValueError(f"{directory}: existing map.json is not a regular file")
    try:
        prev_doc = load_json(map_json_path)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"{directory}: cannot overwrite unreadable/corrupt map.json ({error})") from error
    if not isinstance(prev_doc, dict) or prev_doc.get("schema") != SCHEMA:
        raise ValueError(f"{directory}: existing map.json schema is not {SCHEMA}")
    prev_kfs = prev_doc.get("keyframes")
    if not isinstance(prev_kfs, list):
        raise ValueError(f"{directory}: existing map.json keyframes must be a list")
    old_files: set[str] = set()
    for prev_row in prev_kfs:
        if not isinstance(prev_row, dict):
            raise ValueError(f"{directory}: existing map.json keyframe entry must be an object")
        raw_key = prev_row.get("key")
        if (
            not isinstance(raw_key, list)
            or len(raw_key) != 2
            or any(isinstance(k, bool) or not isinstance(k, int) for k in raw_key)
        ):
            raise ValueError(f"{directory}: invalid key in existing map.json: {raw_key!r}")
        ep, seq = raw_key
        raw_file = prev_row.get("file")
        if not isinstance(raw_file, str):
            raise ValueError(f"{directory}: invalid file reference in existing map.json: {raw_file!r}")
        _resolve_map_file(directory, raw_file)
        if not re.fullmatch(rf"kf_{ep}_{seq}(?:\.[0-9a-f]{{12}})?\.npz", Path(raw_file).name):
            raise ValueError(f"{directory}: invalid file reference in existing map.json: {raw_file!r}")
        if Path(raw_file).name == raw_file:
            old_files.add(raw_file)
        raw_visual = prev_row.get("visual_file")
        if raw_visual is not None:
            if not isinstance(raw_visual, str):
                raise ValueError(f"{directory}: invalid visual_file reference in existing map.json: {raw_visual!r}")
            _resolve_map_file(directory, raw_visual)
            if not re.fullmatch(rf"kf_{ep}_{seq}(?:\.[0-9a-f]{{12}})?_visual\.npz", Path(raw_visual).name):
                raise ValueError(f"{directory}: invalid visual_file reference in existing map.json: {raw_visual!r}")
            if Path(raw_visual).name == raw_visual:
                old_files.add(raw_visual)
    return old_files


def _resolve_map_file(directory: Path, rel_file: str | Path) -> Path:
    """Resolve a map-relative NPZ path inside ``directory``, preserving subdirectories."""
    if not isinstance(rel_file, (str, Path)) or not str(rel_file).strip():
        raise ValueError(f"{directory}: empty keyframe file path")
    rel = Path(rel_file)
    if rel.is_absolute():
        raise ValueError(f"{directory}: keyframe file path must be relative: {rel_file}")
    root = directory.resolve()
    candidate = (root / rel).resolve()
    if candidate == root or not candidate.is_relative_to(root):
        raise ValueError(f"{directory}: keyframe file escapes map directory: {rel_file}")
    return candidate


class MapStore:
    def __init__(self, voxel_m: float = 0.2):
        self.voxel_m = voxel_m
        self.keyframes: dict = {}
        self.poses: dict = {}  # key -> T_world_body
        self.descriptors: dict = {}

    def add(self, keyframe: Keyframe, T_world_body: np.ndarray, descriptor: np.ndarray) -> None:
        points = voxel_downsample(keyframe.points_lidar, self.voxel_m)
        self.keyframes[keyframe.key] = replace(keyframe, points_lidar=points, sample_indices=(), prediction_covariance=None)
        self.poses[keyframe.key] = np.array(T_world_body, dtype=np.float64)
        self.descriptors[keyframe.key] = descriptor

    def update_poses(self, poses: dict) -> None:
        """Replace ``T_world_body`` of the given keys (e.g. after optimisation)."""
        for key, pose in poses.items():
            self.poses[key] = np.array(pose, dtype=np.float64)

    def update_points(
        self,
        key,
        points_lidar: np.ndarray,
        descriptor: np.ndarray | None = None,
    ) -> int:
        """原位更新指定关键帧的体素降采样 LiDAR 点云与可选描述子，返回被剔除的点数。"""
        if key not in self.keyframes:
            return 0
        kf = self.keyframes[key]
        old_n = int(len(kf.points_lidar))
        pts = voxel_downsample(np.asarray(points_lidar, dtype=np.float64), self.voxel_m)
        if len(pts) < 8:
            return 0
        self.keyframes[key] = replace(kf, points_lidar=pts)
        if descriptor is not None:
            self.descriptors[key] = descriptor
        return max(0, old_n - int(len(pts)))

    def points_world(self, key) -> np.ndarray:
        keyframe = self.keyframes[key]
        return transform_points(self.poses[key] @ keyframe.T_body_lidar, keyframe.points_lidar)

    def submap(self, center_xyz: np.ndarray, radius_m: float, *, exclude_keys=()) -> np.ndarray:
        """World points of keyframes whose body origin lies within ``radius_m``."""
        excluded = set(exclude_keys)
        keys = [
            key
            for key, pose in self.poses.items()
            if key not in excluded and np.linalg.norm(pose[:3, 3] - center_xyz) <= radius_m
        ]
        return self._merge(keys, self.voxel_m)

    def global_map(self, voxel_m: float = 0.2) -> np.ndarray:
        return self._merge(list(self.poses), voxel_m)

    def _merge(self, keys, voxel_m) -> np.ndarray:
        if not keys:
            return np.empty((0, 3))
        return voxel_downsample(np.vstack([self.points_world(key) for key in keys]), voxel_m)

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with _map_lock(directory, exclusive=True):
            map_json_path = directory / "map.json"
            old_referenced_files = _validate_existing_manifest(directory, map_json_path)

            tag = uuid.uuid4().hex[:12]
            staging = Path(tempfile.mkdtemp(dir=directory, prefix=".save_tmp."))
            rows = []
            staged_files: list[str] = []
            moved_in: list[Path] = []
            committed = False
            try:
                for key, keyframe in self.keyframes.items():
                    name = f"kf_{key[0]}_{key[1]}.{tag}.npz"
                    if (directory / name).exists():
                        raise FileExistsError(f"Refusing to overwrite existing map file: {directory / name}")
                    np.savez(staging / name, points_lidar=keyframe.points_lidar, descriptor=self.descriptors[key])
                    staged_files.append(name)
                    row = {
                        "key": list(key),
                        "stamp_ns": keyframe.stamp_ns,
                        "T_odom_body": keyframe.T_odom_body.tolist(),
                        "T_world_body": self.poses[key].tolist(),
                        "T_body_lidar": keyframe.T_body_lidar.tolist(),
                        "file": name,
                        **keyframe.metadata(),
                    }
                    if keyframe.visual is not None:
                        vname = f"kf_{key[0]}_{key[1]}.{tag}_visual.npz"
                        if (directory / vname).exists():
                            raise FileExistsError(f"Refusing to overwrite existing visual file: {directory / vname}")
                        save_kwargs = {
                            "gray": keyframe.visual.gray,
                            "K": keyframe.visual.K,
                            "T_body_camera": keyframe.visual.T_body_camera,
                            "stamp_ns": np.int64(keyframe.visual.stamp_ns),
                        }
                        if keyframe.visual.rgb is not None:
                            save_kwargs["rgb"] = keyframe.visual.rgb
                        np.savez_compressed(staging / vname, **save_kwargs)
                        staged_files.append(vname)
                        row["visual_file"] = vname
                    rows.append(row)
                document = {"schema": SCHEMA, "voxel_m": self.voxel_m, "keyframes": rows}
                (staging / "map.json").write_text(json.dumps(document), encoding="utf-8")

                for fname in staged_files:
                    dst = directory / fname
                    (staging / fname).replace(dst)
                    moved_in.append(dst)
                (staging / "map.json").replace(map_json_path)
                committed = True
            except BaseException:
                if not committed:
                    for dst in reversed(moved_in):
                        try:
                            dst.unlink(missing_ok=True)
                        except OSError:
                            pass
                raise
            finally:
                if committed:
                    new_files = set(staged_files)
                    for expired in old_referenced_files - new_files:
                        expired_path = directory / expired
                        try:
                            if not expired_path.is_symlink() and expired_path.is_file():
                                expired_path.unlink()
                        except OSError:
                            pass
                if staging.exists():
                    shutil.rmtree(staging, ignore_errors=True)

    @classmethod
    def iter_keyframes_from_dir(
        cls,
        directory: Path,
        *,
        include_descriptors: bool = False,
    ) -> Iterator[tuple[Keyframe, np.ndarray, np.ndarray | None]]:
        """Stream saved keyframes one at a time in numeric ``(epoch, sequence)`` order."""
        directory = Path(directory)
        with _map_lock(directory, exclusive=False):
            document = load_json(directory / "map.json")
            if document.get("schema") != SCHEMA:
                raise ValueError(f"{directory}: schema is not {SCHEMA}")
            rows = sorted(
                document["keyframes"],
                key=lambda r: (int(r["key"][0]), int(r["key"][1])),
            )
            for row in rows:
                key = (int(row["key"][0]), int(row["key"][1]))
                npz_path = _resolve_map_file(directory, row["file"])
                with np.load(npz_path) as arrays:
                    points = np.array(arrays["points_lidar"], dtype=np.float64)
                    descriptor = (
                        np.array(arrays["descriptor"])
                        if include_descriptors and "descriptor" in arrays
                        else None
                    )
                keyframe = Keyframe(
                    key,
                    int(row["stamp_ns"]),
                    np.array(row["T_odom_body"], dtype=np.float64),
                    np.array(row["T_body_lidar"], dtype=np.float64),
                    points,
                    **decode_estimate(row),
                )
                pose = np.array(row["T_world_body"], dtype=np.float64)
                yield keyframe, pose, descriptor

    @classmethod
    def load(cls, directory: Path) -> "MapStore":
        directory = Path(directory)
        with _map_lock(directory, exclusive=False):
            document = load_json(directory / "map.json")
            if document.get("schema") != SCHEMA:
                raise ValueError(f"{directory}: schema is not {SCHEMA}")
            store = cls(document["voxel_m"])
            for row in document["keyframes"]:
                key = (int(row["key"][0]), int(row["key"][1]))
                npz_path = _resolve_map_file(directory, row["file"])
                with np.load(npz_path) as arrays:
                    points, descriptor = arrays["points_lidar"], arrays["descriptor"]
                visual = None
                vfile = row.get("visual_file")
                if vfile:
                    vpath = _resolve_map_file(directory, vfile)
                    if vpath.is_file():
                        with np.load(vpath, allow_pickle=False) as vdata:
                            rgb = np.asarray(vdata["rgb"]) if "rgb" in vdata.files else None
                            visual = VisualObservation(
                                gray=np.asarray(vdata["gray"]),
                                K=np.asarray(vdata["K"], dtype=np.float64),
                                T_body_camera=np.asarray(vdata["T_body_camera"], dtype=np.float64),
                                stamp_ns=int(np.asarray(vdata["stamp_ns"]).item()),
                                rgb=rgb,
                            )
                keyframe = Keyframe(
                    key,
                    int(row["stamp_ns"]),
                    np.array(row["T_odom_body"], dtype=np.float64),
                    np.array(row["T_body_lidar"], dtype=np.float64),
                    points,
                    visual=visual,
                    **decode_estimate(row),
                )
                store.keyframes[key] = keyframe
                store.poses[key] = np.array(row["T_world_body"], dtype=np.float64)
                store.descriptors[key] = descriptor
            return store
