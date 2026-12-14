"""统一表面观测的因果预测评测：GT 对齐参考轨、C++ 评测调用与指标汇总。"""

from __future__ import annotations

import json
import mmap
import os
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...common.geometry.rigid import rotation_angle
from ...common.runtime_io import sha256_file
from ..backend.baseline_benchmark import (
    align_umeyama_se3,
    apply_right_rotation,
    apply_transform,
    associate_trajectories,
    evaluate_tum_against_gt,
    gt_has_valid_orientation,
    load_tum_trajectory,
    quats_xyzw_to_matrices,
    save_tum_trajectory,
)
from ..backend.consistency_metrics import MountCalibration

# 观测流文件名与 C++ 评测过滤器取值均由冻结规格约定。
STREAM_FILE_NAME = "observations.umcobs"
SUMMARY_FILE_NAME = "observations.umcobs.summary.json"
AFT_TRAJECTORY_FILE_NAME = "aft_mapped_to_init.tum"
VIO_TRAJECTORY_FILE_NAME = "post_vio_odometry.tum"
MANIFEST_FILE_NAME = "run_manifest.json"
PREDICTION_FILTER_MODES = ("verified_or_active", "verified_only")
POSE_SOURCES = ("online_pose", "ref_pose")
TRAJECTORY_ALGOS = {
    "aft_mapped_to_init": "fast_livo2_frontend",
    "post_vio_odometry": "fast_livo2_post_vio",
}
# 回放目录可能沿用话题名或既有基准导出名，按优先级解析轨迹文件。
TRAJECTORY_FILE_STEMS = {
    "aft_mapped_to_init": ("aft_mapped_to_init", "fast_livo2_frontend"),
    "post_vio_odometry": ("post_vio_odometry", "fast_livo2_post_vio"),
}

# 观测流二进制布局与 C++ 序列化端逐字段对齐。
_STREAM_MAGIC = b"UMCOBS01"
_STREAM_VERSION = 2
_STREAM_VERSION_LEGACY = 1
_FRAME_MARKER = b"UFRM"
_END_MARKER = b"UEOF"
# 当前帧头依次为 scan_seq、keyframe_id、stamp_ns、T_W_I(7d)、T_C_W(7d)、
# fx/fy/cx/cy(4d)、相机标志、建图准入标志、标定修订与曝光 a/b；
# 旧版帧头止于相机标志，缺准入标志、标定修订与曝光三项。
_FRAME_PREFIX_CURRENT = struct.Struct("<QQq7d7d4dBBQdd")
_FRAME_PREFIX_LEGACY = struct.Struct("<QQq7d7d4dB")
_LIDAR_POINT_BYTES = 57
_RAY_BYTES = 84
_PATCH_FIXED_BYTES = 233
_SEMANTIC_ENTRY_BYTES = 18
_RETIRED_ENTRY_BYTES = 8
# 与 C++ 读取端一致的数组上限，防止损坏计数驱动无界扫描或内存膨胀。
_MAX_LIDAR_POINTS = 1_000_000
_MAX_RAYS = 1_000_000
_MAX_VISUAL_PATCHES = 100_000
_MAX_SEMANTIC_UPDATES = 100_000
_MAX_RETIRED_IDS = 100_000
_MAX_PATCH_SIDE = 64
_MAX_PATCH_PIXELS = _MAX_PATCH_SIDE * _MAX_PATCH_SIDE
_MAX_IMAGE_DIM = 8192
_MAX_IMAGE_PIXELS = 16_777_216

# 对齐容差：主轨迹只核对行数与逐帧时间唯一匹配；post-VIO 另强制位姿误差上限。
_AFT_TIME_TOL_S = 1e-4
_VIO_TIME_TOL_S = 1e-4
_VIO_TRANSLATION_TOL_M = 1e-4
_VIO_ROTATION_TOL_RAD = 1e-3

# 摘要中的可选计数字段，出现时必须为非负整数（拒绝布尔值）；
# 此外所有以 _total 结尾的扩展计数同样按非负整数校验。
_OPTIONAL_SUMMARY_COUNTERS = (
    "frames_with_camera",
    "lidar_points_total",
    "dynamic_points_total",
    "visual_patches_total",
    "visual_patches_bound_total",
    "bound_visual_points_total",
    "rays_total",
    "free_rays_total",
    "retired_surface_ids_total",
    "retired_visual_points_total",
    "foreground_retired_notifications_total",
    "ledger_retired_events_total",
    "retired_events_total",
    "unique_retired_surface_ids",
    "frames_rejected",
    "frames_worker_failed",
    "frames_failed",
    "frames_unconsumed",
    "frames_queue_dropped",
)

# run_manifest 的四个核心文件按规范文件名绑定到实际解析出的路径。
_MANIFEST_ROLE_FILES = {
    "stream": STREAM_FILE_NAME,
    "summary": SUMMARY_FILE_NAME,
    "aft": AFT_TRAJECTORY_FILE_NAME,
    "vio": VIO_TRAJECTORY_FILE_NAME,
}
_MANIFEST_CORE_FILES = frozenset(_MANIFEST_ROLE_FILES.values())


@dataclass(frozen=True)
class _StreamFrame:
    """观测流单帧帧头摘要；载荷在解析时按边界跳过，不驻留内存。"""

    scan_seq: int
    keyframe_id: int
    stamp_ns: int
    position: np.ndarray
    quat_xyzw: np.ndarray
    calibration_revision: int | None


@dataclass(frozen=True)
class _ObservationStreamInfo:
    """一次观测流解析得到的版本、帧头列表、尾收据帧数与文件大小。"""

    version: int
    frames: list[_StreamFrame]
    footer_frame_count: int | None
    file_size: int


def _read_calibration_identity(calib_json_path: Path) -> dict:
    """读取标定收据中的序列绑定，供严格评分协议核对独立录制。"""
    payload = json.loads(Path(calib_json_path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("evaluation_recording"), str):
        raise ValueError("标定文件缺少 evaluation_recording 序列标识")
    return payload


def _read_calibration(path: Path, gt_tum_path: Path, *, dataset: str | None = None,
                      scoring_as_of_ns: int | None = None) -> MountCalibration:
    """复用既有独立标定校验，拒绝测试段拟合或未冻结的安装外参。"""
    gt_t, _, _ = load_tum_trajectory(gt_tum_path)
    if len(gt_t) == 0:
        raise ValueError("真值轨迹为空，无法绑定标定测试区间")
    payload = _read_calibration_identity(path)
    sequence = dataset or str(payload["evaluation_recording"])
    return MountCalibration.read(
        path,
        sequence,
        truth_path=gt_tum_path,
        test_interval_ns=(round(float(gt_t[0]) * 1e9), round(float(gt_t[-1]) * 1e9)),
        scoring_as_of_ns=scoring_as_of_ns,
    )


def _file_identity(path: Path) -> tuple[int, int] | None:
    """返回既有文件的 (st_dev, st_ino)，用于识别硬链接或同 inode 别名。"""
    try:
        info = os.stat(path)
    except FileNotFoundError:
        return None
    return (info.st_dev, info.st_ino)


def _validate_output_targets(input_paths: list[Path], outputs: dict[str, Path]) -> None:
    """写入前拒绝输出与输入重合、输出互为别名以及输出目录类型冲突。"""
    input_real: dict[str, Path] = {}
    input_inode: dict[tuple[int, int], Path] = {}
    for raw in input_paths:
        path = Path(raw)
        input_real[os.path.realpath(path)] = path
        inode = _file_identity(path)
        if inode is not None:
            input_inode[inode] = path
    seen_outputs: dict[str, tuple[str, tuple[int, int] | None]] = {}
    for name, raw in outputs.items():
        target = Path(raw)
        # 逐级检查输出目录：任一层已存在普通文件即视为目录冲突。
        for ancestor in (target.parent, *target.parent.parents):
            if ancestor.exists():
                if not ancestor.is_dir():
                    raise ValueError(f"输出 {name} 的目录路径与已存在普通文件冲突: {ancestor}")
                break
        if target.exists() and not target.is_file():
            raise ValueError(f"输出 {name} 不是普通文件路径: {target}")
        real = os.path.realpath(target)
        if real in input_real:
            raise ValueError(f"输出 {name} 与输入路径重合: {target}")
        inode = _file_identity(target)
        if inode is not None and inode in input_inode:
            raise ValueError(f"输出 {name} 与输入文件同 inode: {target}")
        for other_name, (other_real, other_inode) in seen_outputs.items():
            if real == other_real or (inode is not None and inode == other_inode):
                raise ValueError(f"输出 {name} 与输出 {other_name} 互为别名")
        seen_outputs[name] = (real, inode)


def _atomic_publish(path: Path, write_body) -> None:
    """在同目录写临时文件后 os.replace 原子发布，失败时清理临时文件。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    os.close(handle)
    temp_path = Path(temp_name)
    try:
        write_body(temp_path)
        os.replace(temp_path, target)
    except BaseException:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass
        raise


def _atomic_write_tum(path: Path, stamps: np.ndarray, positions: np.ndarray,
                      quats_xyzw: np.ndarray) -> None:
    """原子发布 TUM 轨迹，避免中断时留下半截参考轨迹。"""
    _atomic_publish(path, lambda temp: save_tum_trajectory(temp, stamps, positions, quats_xyzw))


def _atomic_write_json(path: Path, payload: dict) -> None:
    """原子发布合并指标 JSON。"""
    content = json.dumps(payload, indent=2, ensure_ascii=False)
    _atomic_publish(path, lambda temp: temp.write_text(content, encoding="utf-8"))


def _reserve_pending_output_path(target: Path) -> Path:
    """在目标同目录预留隐藏临时路径，供预测全通过后再原子发布参考轨迹。"""
    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(
        prefix=f".{target_path.name}.", suffix=".pending", dir=str(target_path.parent))
    os.close(handle)
    Path(name).unlink()
    return Path(name)


def _require_stream_bytes(file_size: int, offset: int, count: int, label: str) -> None:
    """校验当前游标后仍有足够字节，统一报观测流截断错误。"""
    if offset < 0 or count < 0 or offset > file_size - count:
        raise ValueError(f"观测流{label}被截断")


def _decode_frame_prefix(view: mmap.mmap, offset: int, file_size: int,
                         prefix: struct.Struct, *, legacy: bool) -> tuple[_StreamFrame, int]:
    """解析单帧固定前缀，返回帧头与载荷起始偏移；校验有限值与四元数合法性。"""
    _require_stream_bytes(file_size, offset, prefix.size, "帧头")
    values = prefix.unpack_from(view, offset)
    # 旧版帧不含标定修订字段，诊断解析保留 None，不伪造修订号。
    calibration_revision = None if legacy else int(values[23])
    bool_indices = (21,) if legacy else (21, 22)
    for index in bool_indices:
        if values[index] not in (0, 1):
            raise ValueError("观测流帧头布尔标志损坏")
    double_fields = values[3:21] if legacy else values[3:21] + values[24:26]
    if not all(np.isfinite(value) for value in double_fields):
        raise ValueError("观测流帧头包含非有限数值")
    for start in (6, 13):
        quat = values[start:start + 4]
        norm = float(np.sqrt(sum(value * value for value in quat)))
        if not (np.isfinite(norm) and norm > 1e-9):
            raise ValueError("观测流帧头四元数非法")
    position = np.array(values[3:6], dtype=np.float64)
    # 流内四元数按 w、x、y、z 顺序存放，这里转换为评测通用的 xyzw 顺序。
    quat_xyzw = np.array((values[7], values[8], values[9], values[6]), dtype=np.float64)
    frame = _StreamFrame(
        scan_seq=int(values[0]),
        keyframe_id=int(values[1]),
        stamp_ns=int(values[2]),
        position=position,
        quat_xyzw=quat_xyzw,
        calibration_revision=calibration_revision,
    )
    return frame, offset + prefix.size


def _skip_frame_payload(view: mmap.mmap, offset: int, file_size: int) -> int:
    """按固定字节宽度跳过单帧载荷并校验各段边界与结构上限。"""
    def read_count(label: str, limit: int) -> int:
        nonlocal offset
        _require_stream_bytes(file_size, offset, 4, f"{label}计数")
        count = int(struct.unpack_from("<I", view, offset)[0])
        offset += 4
        if count > limit:
            raise ValueError(f"观测流{label}数量超过上限: {count}")
        return count

    count = read_count("激光点", _MAX_LIDAR_POINTS)
    _require_stream_bytes(file_size, offset, count * _LIDAR_POINT_BYTES, "激光点载荷")
    offset += count * _LIDAR_POINT_BYTES
    count = read_count("射线", _MAX_RAYS)
    _require_stream_bytes(file_size, offset, count * _RAY_BYTES, "射线载荷")
    offset += count * _RAY_BYTES
    count = read_count("视觉块", _MAX_VISUAL_PATCHES)
    for _ in range(count):
        _require_stream_bytes(file_size, offset, _PATCH_FIXED_BYTES + 4, "视觉块载荷")
        patch_side = int(view[offset + _PATCH_FIXED_BYTES - 1])
        if patch_side == 0 or patch_side > _MAX_PATCH_SIDE:
            raise ValueError(f"观测流图像块边长非法: {patch_side}")
        offset += _PATCH_FIXED_BYTES
        pixels = int(struct.unpack_from("<I", view, offset)[0])
        offset += 4
        if pixels > _MAX_PATCH_PIXELS or (pixels != 0 and pixels != patch_side * patch_side):
            raise ValueError("观测流图像块尺寸与边长不一致")
        _require_stream_bytes(file_size, offset, pixels * 4, "视觉块灰度载荷")
        offset += pixels * 4
    count = read_count("语义更新", _MAX_SEMANTIC_UPDATES)
    _require_stream_bytes(file_size, offset, count * _SEMANTIC_ENTRY_BYTES, "语义更新载荷")
    offset += count * _SEMANTIC_ENTRY_BYTES
    count = read_count("退役编号", _MAX_RETIRED_IDS)
    _require_stream_bytes(file_size, offset, count * _RETIRED_ENTRY_BYTES, "退役编号载荷")
    offset += count * _RETIRED_ENTRY_BYTES
    _require_stream_bytes(file_size, offset, 8, "灰度图尺寸")
    width, height = struct.unpack_from("<ii", view, offset)
    offset += 8
    if width < 0 or height < 0 or width > _MAX_IMAGE_DIM or height > _MAX_IMAGE_DIM:
        raise ValueError(f"观测流灰度图尺寸非法: {width}x{height}")
    pixels = int(width) * int(height)
    if pixels > _MAX_IMAGE_PIXELS:
        raise ValueError(f"观测流灰度图像素数量超过上限: {pixels}")
    _require_stream_bytes(file_size, offset, pixels * 4, "灰度图像素载荷")
    return offset + pixels * 4


def _parse_current_stream(view: mmap.mmap, file_size: int) -> _ObservationStreamInfo:
    """解析带 UFRM 帧标记与 UEOF 帧数收据的当前版本观测流。"""
    frames: list[_StreamFrame] = []
    offset = 12
    footer_frame_count: int | None = None
    while offset < file_size:
        _require_stream_bytes(file_size, offset, 4, "帧标记")
        marker = bytes(view[offset:offset + 4])
        offset += 4
        if marker == _FRAME_MARKER:
            frame, offset = _decode_frame_prefix(
                view, offset, file_size, _FRAME_PREFIX_CURRENT, legacy=False)
            offset = _skip_frame_payload(view, offset, file_size)
            frames.append(frame)
        elif marker == _END_MARKER:
            _require_stream_bytes(file_size, offset, 8, "流尾收据")
            footer_frame_count = int(struct.unpack_from("<Q", view, offset)[0])
            offset += 8
            if footer_frame_count != len(frames):
                raise ValueError(
                    f"观测流尾收据帧数 {footer_frame_count} 与已解析帧数 {len(frames)} 不一致")
            if offset != file_size:
                raise ValueError("观测流尾收据后存在多余数据")
            break
        else:
            raise ValueError(f"观测流帧标记损坏: {marker!r}")
    if footer_frame_count is None:
        raise ValueError("观测流缺少 UEOF 流尾收据，可能未正常结束或被截断")
    return _ObservationStreamInfo(
        version=_STREAM_VERSION,
        frames=frames,
        footer_frame_count=footer_frame_count,
        file_size=file_size,
    )


def _parse_legacy_stream(view: mmap.mmap, file_size: int) -> _ObservationStreamInfo:
    """解析无帧标记、无尾收据的旧版观测流，连续读取固定前缀帧直到文件末尾。"""
    frames: list[_StreamFrame] = []
    offset = 12
    while offset < file_size:
        frame, offset = _decode_frame_prefix(
            view, offset, file_size, _FRAME_PREFIX_LEGACY, legacy=True)
        offset = _skip_frame_payload(view, offset, file_size)
        frames.append(frame)
    return _ObservationStreamInfo(
        version=_STREAM_VERSION_LEGACY,
        frames=frames,
        footer_frame_count=None,
        file_size=file_size,
    )


def _inspect_observation_stream(
    stream_path: Path | str,
    *,
    allow_legacy_v1: bool = False,
) -> _ObservationStreamInfo:
    """以纯 Python 顺序扫描观测流，解析帧头并严格校验版本、载荷边界与尾收据。"""
    path = Path(stream_path)
    if not path.exists():
        raise FileNotFoundError(f"观测流文件不存在: {path}")
    if not path.is_file():
        raise ValueError(f"观测流路径不是普通文件: {path}")
    file_size = path.stat().st_size
    if file_size < 12:
        raise ValueError(f"观测流文件过短，缺少完整文件头: {path}")
    with path.open("rb") as handle:
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as view:
            if bytes(view[:8]) != _STREAM_MAGIC:
                raise ValueError("观测流魔数不匹配")
            version = int(struct.unpack_from("<I", view, 8)[0])
            if version == _STREAM_VERSION:
                return _parse_current_stream(view, file_size)
            if version == _STREAM_VERSION_LEGACY:
                if not allow_legacy_v1:
                    raise ValueError("观测流为旧版格式，需显式允许旧版才可解析")
                return _parse_legacy_stream(view, file_size)
            raise ValueError(f"不支持的观测流版本: {version}")


def _summary_int(summary: dict, key: str, *, minimum: int | None = None) -> int:
    """读取摘要中的严格整数字段，拒绝布尔值并校验下界。"""
    if key not in summary:
        raise ValueError(f"观测流摘要缺少 {key}")
    value = summary[key]
    if type(value) is not int:
        raise ValueError(f"观测流摘要 {key} 必须为整数")
    if minimum is not None and value < minimum:
        raise ValueError(f"观测流摘要 {key} 不得小于 {minimum}")
    return value


def _validate_observation_summary(summary: dict, *, stream_path: Path | str | None = None) -> None:
    """严格核验摘要完成标志、进行中状态、错误信息、失败分项与帧计数守恒。"""
    if summary.get("summary_ok") is not True:
        raise ValueError("观测流摘要 summary_ok 必须明确为 true")
    if summary.get("flush_ok") is not True:
        raise ValueError("观测流摘要 flush_ok 必须明确为 true")
    if summary.get("worker_failed") is not False:
        raise ValueError("观测流摘要 worker_failed 必须明确为 false")
    if summary.get("in_progress") is not False:
        raise ValueError("观测流摘要 in_progress 必须明确为 false")
    worker_error = summary.get("worker_error", "")
    if not isinstance(worker_error, str) or worker_error != "":
        raise ValueError("观测流摘要 worker_error 必须为空字符串")
    rejected = _summary_int(summary, "frames_rejected_or_failed", minimum=0)
    if rejected != 0:
        raise ValueError("观测流摘要 frames_rejected_or_failed 必须为 0")
    # 失败分项必须逐项为零且与汇总失败数一致，拒绝分项非零而汇总为零的矛盾摘要。
    for key in ("frames_rejected", "frames_worker_failed", "frames_failed", "frames_unconsumed"):
        if key not in summary:
            continue
        value = summary[key]
        if type(value) is not int or value < 0:
            raise ValueError(f"观测流摘要 {key} 必须为非负整数")
        if value != 0:
            raise ValueError(f"观测流摘要 {key} 必须为 0")
    breakdown = sum(
        summary[key] for key in ("frames_rejected", "frames_worker_failed", "frames_unconsumed")
        if key in summary
    )
    if breakdown != rejected:
        raise ValueError(
            "观测流摘要 frames_rejected、frames_worker_failed 与 frames_unconsumed 之和 "
            f"{breakdown} 与 frames_rejected_or_failed={rejected} 不一致")
    observed = _summary_int(summary, "frames_observed", minimum=1)
    enqueued = _summary_int(summary, "frames_enqueued", minimum=1)
    committed = _summary_int(summary, "frames_committed", minimum=1)
    written = _summary_int(summary, "stream_frames_written", minimum=1)
    aborted = _summary_int(summary, "frames_aborted", minimum=0)
    _summary_int(summary, "calibration_revision", minimum=1)
    if not (enqueued == committed == written):
        raise ValueError("观测流摘要 frames_enqueued、frames_committed 与 stream_frames_written 必须一致")
    if observed != enqueued + aborted + rejected:
        raise ValueError("观测流摘要 frames_observed 必须等于 frames_enqueued + frames_aborted + frames_rejected_or_failed")
    for key, value in summary.items():
        if key in _OPTIONAL_SUMMARY_COUNTERS or key.endswith("_total"):
            if type(value) is not int or value < 0:
                raise ValueError(f"观测流摘要 {key} 必须为非负整数")
    if "stream_path" in summary:
        recorded = summary["stream_path"]
        if not isinstance(recorded, str) or not recorded.strip():
            raise ValueError("观测流摘要 stream_path 必须为非空字符串")
        if stream_path is not None and Path(recorded).name != Path(stream_path).name:
            raise ValueError(
                f"观测流摘要 stream_path 文件名为 {Path(recorded).name}，与待评测观测流 {Path(stream_path).name} 不一致")


def _load_strict_alignment_trajectory(
    path: Path | str,
    *,
    label: str = "对齐",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """严格读取至少 8 列 TUM 对齐轨迹并取前 8 列，拒绝缺列、非有限值与非严格递增时间戳。"""
    traj_path = Path(path)
    rows: list[list[float]] = []
    with traj_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8:
                raise ValueError(
                    f"{label} 第 {line_number} 行至少需要 8 列 TUM 记录，实际 {len(parts)} 列")
            try:
                values = [float(token) for token in parts[:8]]
            except ValueError as exc:
                raise ValueError(f"{label} 第 {line_number} 行包含非数值") from exc
            if not all(np.isfinite(value) for value in values):
                raise ValueError(f"{label} 第 {line_number} 行包含非有限数值")
            if rows and not values[0] > rows[-1][0]:
                raise ValueError(f"{label} 第 {line_number} 行时间戳未严格递增")
            quat_norm = float(np.sqrt(sum(value * value for value in values[4:8])))
            if not (np.isfinite(quat_norm) and quat_norm > 1e-9):
                raise ValueError(f"{label} 第 {line_number} 行四元数非法")
            rows.append(values)
    if not rows:
        raise ValueError(f"{label} 轨迹为空: {traj_path}")
    array = np.asarray(rows, dtype=np.float64)
    stamps = array[:, 0]
    positions = array[:, 1:4]
    quats_xyzw = array[:, 4:8] / np.linalg.norm(array[:, 4:8], axis=1, keepdims=True)
    return stamps, positions, quats_xyzw


def _stream_positions_quats(frames: list[_StreamFrame]) -> tuple[np.ndarray, np.ndarray]:
    """把观测流帧头位姿整理为 (N,3) 平移与 (N,4) xyzw 四元数数组。"""
    positions = np.asarray([frame.position for frame in frames], dtype=np.float64).reshape(-1, 3)
    quats = np.asarray([frame.quat_xyzw for frame in frames], dtype=np.float64).reshape(-1, 4)
    return positions, quats


def _match_stream_frame_indices(
    frames: list[_StreamFrame],
    trajectory_stamps: np.ndarray,
    *,
    tolerance_s: float,
    label: str,
) -> np.ndarray:
    """把观测流帧时间戳按顺序唯一映射到轨迹行号，要求匹配唯一且严格递增。"""
    stream_stamps = np.asarray([frame.stamp_ns * 1e-9 for frame in frames], dtype=np.float64)
    if not np.isfinite(stream_stamps).all():
        raise ValueError("观测流帧时间戳包含非有限数值")
    if len(stream_stamps) > 1 and not (np.diff(stream_stamps) > 0).all():
        raise ValueError("观测流帧时间戳未严格递增，无法与轨迹唯一匹配")
    indices = np.empty(len(stream_stamps), dtype=np.int64)
    for order, stamp in enumerate(stream_stamps):
        left = int(np.searchsorted(trajectory_stamps, stamp - tolerance_s, side="left"))
        right = int(np.searchsorted(trajectory_stamps, stamp + tolerance_s, side="right"))
        if right - left != 1:
            raise ValueError(
                f"{label} 第 {order} 帧时间戳 {stamp:.9f} 无法在轨迹内唯一匹配（容差 {tolerance_s} s）")
        index = left
        if order > 0 and index <= int(indices[order - 1]):
            raise ValueError(f"{label} 第 {order} 帧时间匹配未按顺序递增")
        indices[order] = index
    return indices


def _validate_main_trajectory_alignment(
    frames: list[_StreamFrame],
    aft_stamps: np.ndarray,
    *,
    frames_observed: int,
    frames_aborted: int,
) -> None:
    """核对主轨迹行数、观测帧与前 N 行严格 1:1 匹配及末尾未闭合扫描位置。"""
    if not frames:
        raise ValueError("观测流不含任何帧，无法校验主轨迹对齐")
    frame_count = len(frames)
    aft_count = int(len(aft_stamps))
    if not (frame_count <= aft_count <= frames_observed):
        raise ValueError(
            f"aft_mapped_to_init 行数 {aft_count} 必须落在 [{frame_count}, {frames_observed}] 内")
    if aft_count not in (frame_count, frame_count + frames_aborted):
        raise ValueError(
            f"aft_mapped_to_init 行数 {aft_count} 必须等于观测流帧数 {frame_count} "
            f"或叠加中止帧数后的 {frame_count + frames_aborted}")
    matched = _match_stream_frame_indices(
        frames, aft_stamps, tolerance_s=_AFT_TIME_TOL_S, label="aft_mapped_to_init")
    if not np.array_equal(matched, np.arange(frame_count, dtype=np.int64)):
        raise ValueError(
            f"aft_mapped_to_init 前 {frame_count} 行必须与观测流帧严格 1:1 按序匹配，"
            f"实际匹配行号 {matched.tolist()}")
    if aft_count > frame_count:
        # 额外中止帧只允许出现在最后一帧提交时间戳之后的末尾未闭合扫描。
        last_committed_s = frames[-1].stamp_ns * 1e-9
        first_extra_s = float(aft_stamps[frame_count])
        if not first_extra_s > last_committed_s + _AFT_TIME_TOL_S:
            raise ValueError(
                f"aft_mapped_to_init 第 {frame_count} 行时间戳 {first_extra_s:.9f} "
                f"必须严格晚于最后一帧提交时间戳 {last_committed_s:.9f} "
                f"加容差 {_AFT_TIME_TOL_S} s")


def _validate_post_vio_alignment(
    frames: list[_StreamFrame],
    vio_stamps: np.ndarray,
    vio_positions: np.ndarray,
    vio_quats_xyzw: np.ndarray,
) -> None:
    """逐帧核对 post-VIO 轨迹与观测流位姿的时间、平移与旋转一致性。"""
    if not frames:
        raise ValueError("观测流不含任何帧，无法校验 post_vio_odometry 对齐")
    if len(vio_stamps) != len(frames):
        raise ValueError(
            f"post_vio_odometry 行数 {len(vio_stamps)} 必须等于观测流帧数 {len(frames)}")
    indices = _match_stream_frame_indices(
        frames, vio_stamps, tolerance_s=_VIO_TIME_TOL_S, label="post_vio_odometry")
    stream_positions, stream_quats = _stream_positions_quats(frames)
    translation_errors = np.linalg.norm(stream_positions - vio_positions[indices], axis=1)
    worst_translation = float(np.max(translation_errors))
    if worst_translation > _VIO_TRANSLATION_TOL_M:
        worst = int(np.argmax(translation_errors))
        raise ValueError(
            f"post_vio_odometry 第 {worst} 帧平移偏差 {worst_translation:.6g} m "
            f"超过阈值 {_VIO_TRANSLATION_TOL_M} m")
    matched_quats = vio_quats_xyzw[indices]
    stream_rotations = quats_xyzw_to_matrices(stream_quats)
    matched_rotations = quats_xyzw_to_matrices(matched_quats)
    rotation_errors = np.asarray(
        [rotation_angle(stream_rotations[i], matched_rotations[i]) for i in range(len(frames))],
        dtype=np.float64,
    )
    worst_rotation = float(np.max(rotation_errors))
    if worst_rotation > _VIO_ROTATION_TOL_RAD:
        worst = int(np.argmax(rotation_errors))
        raise ValueError(
            f"post_vio_odometry 第 {worst} 帧旋转偏差 {worst_rotation:.6g} rad "
            f"超过阈值 {_VIO_ROTATION_TOL_RAD} rad")


def _normalize_manifest_name(raw: object) -> str:
    """提取清单条目的规范文件名，仅保留路径末段用于角色绑定。"""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("run_manifest 文件名必须为非空字符串")
    # 清单可能由不同平台写出，先把反斜杠统一为路径分隔符再取末段。
    name = Path(raw.strip().replace("\\", "/")).name
    if not name:
        raise ValueError(f"run_manifest 文件名非法: {raw!r}")
    return name


def _manifest_entry_sha256(name: str, value: object) -> str:
    """从清单条目提取并校验 64 位十六进制 sha256，忽略 bytes/lines 等附加元数据。"""
    if isinstance(value, str):
        sha_value = value
    elif isinstance(value, dict):
        if "sha256" not in value:
            raise ValueError(f"run_manifest 条目 {name} 缺少 sha256")
        sha_value = value["sha256"]
    else:
        raise ValueError(f"run_manifest 条目 {name} 必须为对象或 sha256 字符串")
    if not isinstance(sha_value, str):
        raise ValueError(f"run_manifest 条目 {name} 的 sha256 必须为字符串")
    digest = sha_value.strip().lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"run_manifest 条目 {name} 的 sha256 不是 64 位十六进制")
    return digest


def _collect_manifest_sha256(manifest: dict) -> dict[str, str]:
    """从 files 映射/列表、顶层 sha256 映射与扁平映射中收集核心文件摘要绑定。"""
    entries: dict[str, str] = {}

    def record(raw_name: object, raw_value: object) -> None:
        name = _normalize_manifest_name(raw_name)
        # 仅约束四个核心运行产物；清单中的其他附加条目不影响身份绑定。
        if name not in _MANIFEST_CORE_FILES:
            return
        digest = _manifest_entry_sha256(name, raw_value)
        previous = entries.get(name)
        if previous is not None and previous != digest:
            raise ValueError(f"run_manifest 对 {name} 给出冲突的 sha256")
        entries[name] = digest

    if "files" in manifest:
        files = manifest["files"]
        if isinstance(files, dict):
            for raw_name, raw_value in files.items():
                record(raw_name, raw_value)
        elif isinstance(files, list):
            for index, item in enumerate(files):
                if not isinstance(item, dict):
                    raise ValueError(f"run_manifest files 第 {index} 项必须为对象")
                raw_name = item.get("path")
                if not isinstance(raw_name, str) or not raw_name.strip():
                    raw_name = item.get("name")
                if not isinstance(raw_name, str) or not raw_name.strip():
                    raise ValueError(f"run_manifest files 第 {index} 项缺少 path 或 name")
                record(raw_name, item)
        else:
            raise ValueError("run_manifest files 必须为映射或列表")
    if "sha256" in manifest:
        sha_map = manifest["sha256"]
        if not isinstance(sha_map, dict):
            raise ValueError("run_manifest 顶层 sha256 必须为映射")
        for raw_name, raw_value in sha_map.items():
            record(raw_name, raw_value)
    for raw_name, raw_value in manifest.items():
        if raw_name in {"files", "sha256"}:
            continue
        record(raw_name, raw_value)
    return entries


def _validate_run_manifest(
    run_dir: Path,
    role_paths: dict[str, Path | None],
    *,
    allow_missing_manifest: bool = False,
) -> Path | None:
    """核对 run_manifest 四个核心文件 sha256；默认缺失清单直接拒收，显式诊断才放行。"""
    manifest_path = run_dir / MANIFEST_FILE_NAME
    if not manifest_path.exists():
        if allow_missing_manifest:
            return None
        raise FileNotFoundError(
            f"缺少同跑清单 {MANIFEST_FILE_NAME}: {manifest_path}；"
            "正式评分必须绑定同跑清单，诊断运行需显式启用 allow_missing_manifest")
    if not manifest_path.is_file():
        raise ValueError(f"run_manifest 路径不是普通文件: {manifest_path}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"run_manifest 读取或解析失败: {manifest_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("run_manifest 顶层必须为 JSON 对象")
    entries = _collect_manifest_sha256(payload)
    for role, canonical_name in _MANIFEST_ROLE_FILES.items():
        expected = entries.get(canonical_name)
        if expected is None:
            raise ValueError(f"run_manifest 缺少核心条目 {canonical_name}")
        actual_path = role_paths.get(role)
        if actual_path is None:
            raise ValueError(f"run_manifest 存在但缺少 {canonical_name} 对应的实际文件，无法完成绑定校验")
        actual = sha256_file(actual_path).strip().lower()
        if actual != expected:
            raise ValueError(
                f"run_manifest 条目 {canonical_name} 的 sha256 与 {actual_path} 实际内容不匹配")
    return manifest_path


def align_gt_tum_to_slam_world(
    est_tum_path: Path | str,
    gt_tum_path: Path | str,
    calib_json_path: Path | str,
    out_ref_tum_path: Path | str,
    *,
    dataset: str | None = None,
    scoring_as_of_ns: int | None = None,
    max_diff_s: float = 0.05,
) -> dict:
    """把标定后的 GT 刚体位姿经 Umeyama 逆对齐并右乘外参逆，写为 SLAM 世界系参考 IMU 轨迹。"""
    est_path, gt_path = Path(est_tum_path), Path(gt_tum_path)
    calib_path, out_path = Path(calib_json_path), Path(out_ref_tum_path)
    # 正式 GT 必须在任何排序去重、标定区间读取及插值前按原始文件顺序严格校验。
    gt_t, gt_p, gt_q = _load_strict_alignment_trajectory(gt_path, label="GT")
    est_t, est_p, est_q = load_tum_trajectory(est_path)
    if len(est_t) == 0:
        raise ValueError("估计轨迹为空，无法对齐参考轨迹")
    _validate_output_targets([est_path, gt_path, calib_path], {"out_ref_tum": out_path})
    if not gt_has_valid_orientation(gt_q):
        raise ValueError("GT 缺少有效姿态变化，禁用参考位姿臂")
    calibration = _read_calibration(calib_path, gt_path, dataset=dataset,
                                    scoring_as_of_ns=scoring_as_of_ns)
    mount = calibration.T_sensor_body
    est_t_physical = est_t + calibration.time_offset_s
    # 安装变换右乘到估计位姿，得到与真值刚体同体的位姿后再做 SE(3) 对齐。
    est_p_body = est_p + quats_xyzw_to_matrices(est_q) @ mount[:3, 3]
    est_idx, gt_idx = associate_trajectories(est_t_physical, gt_t, max_diff_s=max_diff_s)
    if len(est_idx) < 3:
        raise ValueError("估计与真值轨迹匹配不足 3 帧，无法进行 SE(3) 对齐")
    rot_est_to_gt, trans_est_to_gt = align_umeyama_se3(est_p_body[est_idx], gt_p[gt_idx])
    # 对齐变换把 SLAM 世界刚体位姿映射到 GT 世界；求逆即得 GT 在 SLAM 世界中的固定参考。
    rot_gt_to_slam = rot_est_to_gt.T
    trans_gt_to_slam = -rot_gt_to_slam @ trans_est_to_gt
    body_p, body_q = apply_transform(gt_p, gt_q, 1.0, rot_gt_to_slam, trans_gt_to_slam)
    # 逆对齐得到的是 GT 刚体（VRPN body）位姿；右乘外参逆还原到 IMU 参考系，
    # 否则 C++ 评测会把 T_W_B 当成 T_W_I 左乘激光点，在近乎 180° 安装旋转下产生严重错位。
    mount_inv = np.linalg.inv(mount)
    ref_p = body_p + quats_xyzw_to_matrices(body_q) @ mount_inv[:3, 3]
    ref_q = apply_right_rotation(body_q, mount_inv[:3, :3])
    # 参考轨迹时间戳回到观测流所在的估计器时钟，便于偏置标定后的帧内插值。
    ref_t = gt_t - calibration.time_offset_s
    _atomic_write_tum(out_path, ref_t, ref_p, ref_q)
    return {
        "out_ref_tum": str(out_path),
        "matched_poses": int(len(est_idx)),
        "est_poses": int(len(est_t)),
        "gt_poses": int(len(gt_t)),
        "calibration_digest": calibration.digest,
        "calibration_recording": calibration.calibration_recording,
        "time_offset_s": float(calibration.time_offset_s),
        "alignment_rotation": rot_est_to_gt.tolist(),
        "alignment_translation_m": trans_est_to_gt.tolist(),
    }


def run_eval_surface_prediction(
    bin_path: Path | str,
    stream_path: Path | str,
    filter_mode: str = "verified_or_active",
    ref_tum_path: Path | str | None = None,
    warmup: int = 5,
    stride: int = 1,
    allow_constant_ref: bool = False,
    allow_legacy_v1: bool = False,
) -> dict:
    """调用 C++ eval_surface_prediction 二进制并解析单行紧凑 JSON 输出。"""
    if filter_mode not in PREDICTION_FILTER_MODES:
        raise ValueError(f"未知过滤器模式: {filter_mode}")
    if int(warmup) < 0 or int(stride) < 1:
        raise ValueError("warmup 必须非负且 stride 必须为正")
    binary = Path(bin_path)
    if not binary.is_file():
        raise FileNotFoundError(f"评测二进制不存在: {binary}")
    argv = [
        str(binary),
        "--stream", str(stream_path),
        "--filter", filter_mode,
        "--warmup", str(int(warmup)),
        "--stride", str(int(stride)),
    ]
    if ref_tum_path is not None:
        argv.extend(["--ref-tum", str(ref_tum_path)])
    if allow_constant_ref:
        argv.append("--allow-constant-ref")
    if allow_legacy_v1:
        argv.append("--allow-legacy-v1")
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"eval_surface_prediction 退出码 {proc.returncode}: {proc.stderr.strip()}"
        )
    try:
        metrics = json.loads(proc.stdout.strip())
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"eval_surface_prediction 输出不是合法 JSON: {proc.stdout!r}") from exc
    if not isinstance(metrics, dict):
        raise RuntimeError("eval_surface_prediction 输出必须是 JSON 对象")
    return metrics


def _find_trajectory(run_dir: Path, topic: str, explicit_path: Path | str | None = None) -> Path | None:
    """优先使用显式路径，否则按固定文件名优先、路径片段兜底查找话题 TUM 轨迹。"""
    if explicit_path is not None:
        path = Path(explicit_path)
        if not path.is_file():
            raise FileNotFoundError(f"显式指定的 {topic} 轨迹不存在: {path}")
        return path
    stems = TRAJECTORY_FILE_STEMS[topic]
    for stem in stems:
        for candidate in (
            run_dir / f"{stem}.tum",
            run_dir / "trajectories" / f"{stem}.tum",
            run_dir / "tum" / f"{stem}.tum",
            run_dir / "anchors" / f"{stem}.tum",
            run_dir / "trajectories" / f"{stem}.txt",
        ):
            if candidate.is_file():
                return candidate
    matches = sorted({match for stem in stems for match in run_dir.rglob(f"*{stem}*.tum")})
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"run 目录中匹配 {topic} 的轨迹文件不唯一: {[str(p) for p in matches]}")
    return None


def _evaluate_trajectory(est_path: Path, gt_path: Path, calib_path: Path, *, dataset: str,
                         algo: str, scoring_as_of_ns: int | None, max_diff_s: float) -> dict:
    """按严格在线协议计算因果轨迹的 ATE 与 RPE 指标。"""
    return evaluate_tum_against_gt(
        est_path,
        gt_path,
        dataset=dataset,
        algo=algo,
        max_diff_s=max_diff_s,
        trajectory_type="causal_online",
        scoring_protocol="strict",
        calibration_path=calib_path,
        scoring_as_of_ns=scoring_as_of_ns,
    )


def _read_observation_summary(summary_path: Path) -> dict:
    """读取观测流摘要并校验非空对象载体。"""
    if not summary_path.is_file():
        raise FileNotFoundError(f"缺少观测流摘要: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict) or not summary:
        raise ValueError("观测流摘要必须是非空 JSON 对象")
    return summary


def _validate_prediction_integrity(predictions: dict, *, warmup: int, expected_frames: int) -> None:
    """核对 C++ 评测帧计数与摘要写入帧数，拒绝不完整的预测成绩。"""
    for pose_source, arms in predictions.items():
        if arms is None:
            continue
        for filter_mode, metrics in arms.items():
            evaluated = metrics.get("frames_evaluated")
            if type(evaluated) is not int or evaluated <= 0:
                raise ValueError(
                    f"{pose_source}/{filter_mode} 缺少正整数 frames_evaluated")
            if evaluated + int(warmup) != int(expected_frames):
                raise ValueError(
                    f"{pose_source}/{filter_mode} frames_evaluated+warmup={evaluated + int(warmup)} "
                    f"与摘要 stream_frames_written={expected_frames} 不一致")
            if "frames_ingested" in metrics:
                ingested = metrics["frames_ingested"]
                if type(ingested) is not int or ingested < 0:
                    raise ValueError(
                        f"{pose_source}/{filter_mode} 的 frames_ingested 必须为非负整数")
                if ingested != int(expected_frames):
                    raise ValueError(
                        f"{pose_source}/{filter_mode} frames_ingested={ingested} "
                        f"与摘要 stream_frames_written={expected_frames} 不一致")


def _is_official_scoring_run(
    *,
    allow_missing_manifest: bool,
    allow_legacy_v1: bool,
    has_aft: bool,
    has_vio: bool,
    stream_healthy: bool,
) -> bool:
    """判定正式可评分模式：清单强制绑定、非旧版、两轨迹齐全且观测流健康。"""
    return bool(
        not allow_missing_manifest
        and not allow_legacy_v1
        and has_aft
        and has_vio
        and stream_healthy
    )


def evaluate_surface_observation_run(
    run_dir: Path | str,
    gt_tum_path: Path | str,
    calib_json_path: Path | str,
    umc_build_dir: Path | str,
    out_metrics_path: Path | str,
    *,
    dataset: str | None = None,
    warmup: int = 5,
    stride: int = 1,
    max_diff_s: float = 0.05,
    scoring_as_of_ns: int | None = None,
    out_ref_tum_path: Path | str | None = None,
    stream_path: Path | str | None = None,
    aft_tum_path: Path | str | None = None,
    vio_tum_path: Path | str | None = None,
    allow_constant_ref: bool = False,
    allow_missing_post_vio: bool = False,
    allow_legacy_v1: bool = False,
    allow_missing_manifest: bool = False,
) -> dict:
    """聚合一次回放的严格轨迹指标与因果预测评测组合。"""
    run_path, gt_path = Path(run_dir), Path(gt_tum_path)
    calib_path = Path(calib_json_path)
    binary = Path(umc_build_dir) / "eval_surface_prediction"
    if not binary.is_file():
        raise FileNotFoundError(f"未找到 eval_surface_prediction 二进制: {binary}")
    resolved_stream = Path(stream_path) if stream_path is not None else run_path / STREAM_FILE_NAME
    if not resolved_stream.is_file():
        raise FileNotFoundError(f"缺少观测流文件: {resolved_stream}")
    summary_path = Path(f"{resolved_stream}.summary.json")
    aft_path = _find_trajectory(run_path, "aft_mapped_to_init", aft_tum_path)
    if aft_path is None:
        raise FileNotFoundError(f"run 目录缺少主轨迹 {TRAJECTORY_FILE_STEMS['aft_mapped_to_init'][0]}.tum")
    if vio_tum_path is not None:
        explicit_vio = Path(vio_tum_path)
        vio_path = explicit_vio if explicit_vio.is_file() else None
    else:
        vio_path = _find_trajectory(run_path, "post_vio_odometry", None)
    if vio_path is None and not (allow_missing_post_vio and vio_tum_path is None):
        raise ValueError(
            "缺少 post_vio_odometry 轨迹；仅在未显式指定轨迹且启用 allow_missing_post_vio 时允许缺失")
    role_paths: dict[str, Path | None] = {
        "stream": resolved_stream,
        "summary": summary_path,
        "aft": aft_path,
        "vio": vio_path,
    }
    # 同跑清单绑定必须先于观测流解析与任何评分；缺失清单默认直接拒收。
    manifest_path = _validate_run_manifest(
        run_path, role_paths, allow_missing_manifest=allow_missing_manifest)
    summary = _read_observation_summary(summary_path)
    _validate_observation_summary(summary, stream_path=resolved_stream)
    calibration_payload = _read_calibration_identity(calib_path)
    sequence = dataset or str(calibration_payload["evaluation_recording"])
    stream_info = _inspect_observation_stream(resolved_stream, allow_legacy_v1=allow_legacy_v1)
    frame_count = len(stream_info.frames)
    if frame_count != summary["stream_frames_written"]:
        raise ValueError(
            f"观测流实际帧数 {frame_count} 与摘要 stream_frames_written={summary['stream_frames_written']} 不一致")
    # 当前版本流逐帧校验标定修订与摘要一致；旧版诊断模式无该字段，跳过等值校验。
    if stream_info.version == _STREAM_VERSION:
        summary_revision = summary["calibration_revision"]
        for index, frame in enumerate(stream_info.frames):
            if frame.calibration_revision != summary_revision:
                raise ValueError(
                    f"观测流第 {index} 帧 calibration_revision={frame.calibration_revision} "
                    f"与摘要 calibration_revision={summary_revision} 不一致")
    # 所有严格校验必须在写出参考轨迹与指标前完成，失败时不留任何输出或临时文件。
    _, _, gt_q = _load_strict_alignment_trajectory(gt_path, label="GT")
    aft_t, _, _ = _load_strict_alignment_trajectory(aft_path, label="aft_mapped_to_init")
    _validate_main_trajectory_alignment(
        stream_info.frames,
        aft_t,
        frames_observed=summary["frames_observed"],
        frames_aborted=summary["frames_aborted"],
    )
    if vio_path is not None:
        vio_t, vio_p, vio_q = _load_strict_alignment_trajectory(
            vio_path, label="post_vio_odometry")
        _validate_post_vio_alignment(stream_info.frames, vio_t, vio_p, vio_q)
    out_path = Path(out_metrics_path)
    ref_path = (Path(out_ref_tum_path) if out_ref_tum_path is not None
                else out_path.with_name("reference_imu_in_slam_world.tum"))
    inputs = [gt_path, calib_path, resolved_stream, summary_path, binary, aft_path]
    if vio_path is not None:
        inputs.append(vio_path)
    if manifest_path is not None:
        inputs.append(manifest_path)
    _validate_output_targets(inputs, {"out_metrics": out_path, "out_ref_tum": ref_path})
    if int(warmup) < 0 or int(stride) < 1:
        raise ValueError("warmup 必须非负且 stride 必须为正")

    ref_existed = ref_path.exists()
    pending_ref_path: Path | None = None
    published_ref = False
    try:
        trajectory_metrics: dict[str, dict | None] = {}
        paths_by_topic = {"aft_mapped_to_init": aft_path, "post_vio_odometry": vio_path}
        for topic, traj_path in paths_by_topic.items():
            if traj_path is None:
                trajectory_metrics[topic] = None
                continue
            trajectory_metrics[topic] = _evaluate_trajectory(
                traj_path, gt_path, calib_path, dataset=sequence,
                algo=TRAJECTORY_ALGOS[topic], scoring_as_of_ns=scoring_as_of_ns,
                max_diff_s=max_diff_s,
            )
        if gt_has_valid_orientation(gt_q):
            disabled_reason = None
            pending_ref_path = _reserve_pending_output_path(ref_path)
            alignment = align_gt_tum_to_slam_world(
                aft_path, gt_path, calib_path, pending_ref_path,
                dataset=sequence, scoring_as_of_ns=scoring_as_of_ns, max_diff_s=max_diff_s,
            )
            alignment["out_ref_tum"] = str(ref_path)
        else:
            disabled_reason = "missing_gt_orientation"
            alignment = {"out_ref_tum": None, "ref_pose_disabled_reason": disabled_reason}

        predictions: dict[str, dict[str, dict] | None] = {"online_pose": {}, "ref_pose": None}
        for filter_mode in PREDICTION_FILTER_MODES:
            predictions["online_pose"][filter_mode] = run_eval_surface_prediction(
                binary, resolved_stream, filter_mode=filter_mode, ref_tum_path=None,
                warmup=warmup, stride=stride, allow_constant_ref=allow_constant_ref,
                allow_legacy_v1=allow_legacy_v1,
            )
        if disabled_reason is None:
            predictions["ref_pose"] = {}
            for filter_mode in PREDICTION_FILTER_MODES:
                predictions["ref_pose"][filter_mode] = run_eval_surface_prediction(
                    binary, resolved_stream, filter_mode=filter_mode,
                    ref_tum_path=pending_ref_path,
                    warmup=warmup, stride=stride, allow_constant_ref=allow_constant_ref,
                    allow_legacy_v1=allow_legacy_v1,
                )
        _validate_prediction_integrity(
            predictions, warmup=warmup, expected_frames=summary["stream_frames_written"])
        # 观测流健康标志综合已校验的摘要与流帧数；任一诊断入口都必须显式降级。
        stream_healthy = bool(
            stream_info.version == _STREAM_VERSION
            and summary["summary_ok"] is True
            and summary["flush_ok"] is True
            and summary["worker_failed"] is False
            and summary.get("worker_error", "") == ""
            and summary["in_progress"] is False
            and summary["frames_rejected_or_failed"] == 0
            and summary["frames_observed"]
            == summary["frames_enqueued"] + summary["frames_aborted"]
            and frame_count == summary["stream_frames_written"]
        )
        official_scorable = _is_official_scoring_run(
            allow_missing_manifest=allow_missing_manifest,
            allow_legacy_v1=allow_legacy_v1,
            has_aft=aft_path is not None,
            has_vio=vio_path is not None,
            stream_healthy=stream_healthy,
        )
        result = {
            "official_scorable": official_scorable,
            "diagnostic_mode": not official_scorable,
            "run_dir": str(run_path),
            "dataset": sequence,
            "stream_path": str(resolved_stream),
            "observation_summary": summary,
            "trajectories": trajectory_metrics,
            "alignment": alignment,
            "predictions": predictions,
            "ref_pose_disabled_reason": disabled_reason,
        }
        # 预测与完整性核验全部通过后才原子发布参考轨迹与指标，避免失败运行遗留可误用产物。
        if pending_ref_path is not None:
            os.replace(pending_ref_path, ref_path)
            pending_ref_path = None
            published_ref = True
        _atomic_write_json(out_path, result)
        return result
    except BaseException:
        if pending_ref_path is not None:
            try:
                pending_ref_path.unlink()
            except FileNotFoundError:
                pass
        if published_ref and not ref_existed:
            try:
                ref_path.unlink()
            except FileNotFoundError:
                pass
        raise
