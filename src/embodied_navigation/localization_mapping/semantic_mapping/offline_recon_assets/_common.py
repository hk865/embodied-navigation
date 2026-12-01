"""Shared schema constants, GPU lock, and geometry/path helpers for offline_recon_assets."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
import ctypes
import errno
import fcntl
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import uuid

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.backend.pose_graph import invert

OFFLINE_RECON_MANIFEST_SCHEMA = "embodied_navigation.offline_recon_assets.v1"
PROTOTYPE_LIBRARY_SCHEMA = "embodied_navigation.object_prototype_library.v1"
PBR_BUNDLE_SCHEMA = "embodied_navigation.pbr_asset_bundle.v1"
COLMAP_MANIFEST_SCHEMA = "embodied_navigation.colmap_export.v1"

HUNYUAN3D_VRAM_BUDGET_LIMIT_GB = 14.0
TWODGS_VRAM_BUDGET_LIMIT_GB = 16.0

@contextmanager
def gpu_serial_lock(gpu_uuid=None):
    """Unnamed jobs exclude all devices. Named jobs share the gate and lock one GPU."""
    env = os.environ.copy()
    if gpu_uuid is not None:
        if not re.fullmatch(r"GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}", gpu_uuid):
            raise ValueError("gpu_uuid must be a complete physical GPU UUID")
        gpu_uuid = "GPU-" + gpu_uuid[4:].lower()
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    locks = [("all", fcntl.LOCK_EX if gpu_uuid is None else fcntl.LOCK_SH)]
    if gpu_uuid:
        locks.append((gpu_uuid, fcntl.LOCK_EX))
    with ExitStack() as stack:
        for key, mode in locks:
            # Linux GPU jobs share the host IPC filesystem even with distinct TMPDIRs.
            path = Path(os.devnull).with_name("shm") / f"embodied-navigation-gpu-{key}.lock"
            fd = os.open(path, os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW, 0o644)
            stack.callback(os.close, fd)
            fcntl.flock(fd, mode)
        yield env


def safe_entity_name(entity_id):
    """Make a single filesystem component that is also a valid USD prim identifier."""
    prefix = re.sub(r"[^A-Za-z0-9_]", "_", entity_id)[:48]
    suffix = hashlib.sha256(entity_id.encode()).hexdigest()[:20]
    return f"asset_{prefix}_{suffix}"


@contextmanager
def atomic_bundle(output_dir, manifest_name):
    """Publish immutable sibling generations through an atomically replaced relative link."""
    target = Path(output_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    pointer = target.with_name(f".{target.name}-{uuid.uuid4().hex}.link")
    try:
        yield stage
        if not (stage / manifest_name).is_file():
            raise ValueError(f"missing bundle manifest {manifest_name}")
        pointer.symlink_to(stage.name, target_is_directory=True)
        try:
            os.replace(pointer, target)
        except IsADirectoryError:
            try:
                target.rmdir()  # A caller may have pre-created an empty destination.
            except OSError as exc:
                if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                    raise
                if not (target / manifest_name).is_file():
                    raise ValueError(f"existing directory is not a {manifest_name} bundle") from exc
                # Only pre-generation, nonempty directories need Linux RENAME_EXCHANGE.
                libc = ctypes.CDLL(None, use_errno=True)
                if libc.renameat2(-100, os.fsencode(pointer), -100, os.fsencode(target), 2) != 0:
                    error = ctypes.get_errno()
                    raise OSError(error, "cannot atomically migrate legacy bundle on this filesystem", target)
                # The old real directory now has the unique pointer name.
            else:
                os.replace(pointer, target)
    except BaseException:
        if pointer.is_symlink():
            pointer.unlink()
        shutil.rmtree(stage, ignore_errors=True)
        raise


def _to_world(points_local: np.ndarray, T_world_local: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_local, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float64)
    return pts @ T_world_local[:3, :3].T + T_world_local[:3, 3]


def _to_local(points_world: np.ndarray, T_world_local: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float64)
    T_lw = invert(T_world_local)
    return pts @ T_lw[:3, :3].T + T_lw[:3, 3]


def _rot_z(yaw_rad: float) -> np.ndarray:
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _matrix_to_colmap_qvec_wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 SO(3) rotation matrix to canonical unit ``[qw, qx, qy, qz]``."""
    quat_xyzw = Rotation.from_matrix(np.asarray(R, dtype=np.float64)).as_quat()
    qw, qx, qy, qz = float(quat_xyzw[3]), float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2])
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm <= 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
    if qw < 0.0:
        qw, qx, qy, qz = -qw, -qx, -qy, -qz
    return (qw, qx, qy, qz)


def _assert_relative_path_text(rel: str | Path, name: str = "path") -> str:
    text = str(rel).replace("\\", "/")
    if not text or text.startswith("/") or (len(text) >= 2 and text[1] == ":"):
        raise ValueError(f"{name} must be a relative path without drive/root prefix: {rel!r}")
    if ".." in Path(text).parts:
        raise ValueError(f"{name} must not escape bundle root via '..': {rel!r}")
    return text
