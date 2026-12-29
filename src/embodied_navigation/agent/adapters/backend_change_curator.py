"""后台视觉变化策展器：纯传感器低频斑块突变检测、四帧时序拼图与异步 VLM 研判。

严格只读 `capture/interactive_frames/index.jsonl` 中 `ground_truth_included is not True`
的传感器帧与邮箱估计位姿，绝不访问任何真值文件。
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
import concurrent.futures
from dataclasses import dataclass, field
import io
import json
import logging
import math
from pathlib import Path
import shutil
import threading
import time
from typing import Any
import uuid

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from embodied_navigation.agent.adapters.ego_bev_renderer import load_recent_measured_points
from embodied_navigation.agent.adapters.s1_patrol_handoff import estimate_target_event_xyz
from embodied_navigation.agent.runtime.llm_transport import JsonDecisionTransport
from embodied_navigation.common.llm_config import (
    LlmClientConfig,
    PROVIDER_PRESETS,
    encode_image_part,
)
from embodied_navigation.planning.exploration import waypoint_mailbox

_logger = logging.getLogger(__name__)

_GRAY_W = 96
_GRAY_H = 54
_PATCH_ROWS = 6
_PATCH_COLS = 8
_STRIP_SIZE = 1024
_TILE_SIZE = 512
_ROI_BOX_SIZE = 0.38
_MAX_EPISODIC_TIMELINE = 24
_BACKEND_S2_WAKEUP_COOLDOWN_S = 15.0

VALID_CHANGE_KINDS = frozenset(
    (
        "none",
        "routine_pedestrian",
        "person_fall",
        "item_removed_or_displaced",
        "hazard_or_blockage",
    )
)
_ACTIONABLE_CHANGE_KINDS = frozenset(
    ("person_fall", "item_removed_or_displaced", "hazard_or_blockage")
)
_VALID_CHANNELS = frozenset(
    ("medical_emergency", "security_dispatch", "facility_maintenance", "operator")
)
_VALID_SEVERITIES = frozenset(("info", "warning", "critical"))
_VALID_BENIGN_ACTIVITIES = frozenset(
    (
        "系鞋带",
        "弯腰捡拾",
        "坐下休息",
        "长椅旁有包",
        "本人放包",
        "本人取包",
        "拍照",
        "交谈",
        "招手",
        "拉伸",
        "看时间",
        "驻足观看",
        "通过路口",
        "排队",
        "取包（归属未确认）",
    )
)
_VALID_BEARING_VIEWS = frozenset(("左前方", "正前方", "右前方"))
_SHIFT_DX_CANDIDATES = (-12, -8, -4, 0, 4, 8, 12)
_SHIFT_DY_CANDIDATES = (-4, 0, 4)

_CURATOR_SYSTEM_PROMPT = (
    "你是具身巡逻机器人的后台视觉时序变化研判器。"
    "输入包含两张 2x2 四帧时序图：图 1 为全局时序图（黄框标出变化区域），"
    "[1] BEFORE（变化前）、[2] ONSET（触发时刻）、[3] DURING（过程中）、[4] AFTER（后续状态）；"
    "图 2 为黄框区域的原分辨率 2x2 放大特写（[ROI-1] BEFORE .. [ROI-4] AFTER）。"
    "请务必结合图 2 放大特写仔细比对 [ROI-1] BEFORE 与后续帧中是否存在人员倒地、"
    "原本在画面/长椅/台面/地面的物品或包裹被拿起带走或明显移位，或新增障碍隐患。"
    "仅依据画面中客观可见事实分类变化类型，严禁臆测未看见的动机或身份：\n"
    "- none：无显著场景变化、光照闪烁、相机抖动或运动模糊；\n"
    "- routine_pedestrian：行人空手正常走动/路过，无人员安全事件且无物品被拿起或移位；\n"
    "- person_fall：人员跌倒、瘫倒或异常躺倒在地面。"
    "必须设 severity=\"critical\"、contact_channel=\"medical_emergency\"；"
    "仅当 [4] AFTER / [ROI-4] AFTER 画面中人员仍倒地时 request_safety_hold=true，否则为 false；\n"
    "- item_removed_or_displaced：原本可见的物品/包裹/设备相对 [1]/[ROI-1] BEFORE 被拿起带走或明显移位。"
    "须与空手正常走过的 routine_pedestrian 严格区分；设 severity=\"warning\"、"
    "contact_channel=\"security_dispatch\" 或 \"operator\"；"
    "summary 必须客观陈述可见事实（绝不臆测盗窃或恶意），并尽量附画面中可读标识/文字；\n"
    "- hazard_or_blockage：仅限新增积液/散落障碍/被抛落或新阻断通道的箱体物品或物理安全隐患（静态停放的路边轿车/SUV 属既有环境背景，四帧位置未变时必须归为 none）。"
    "设 contact_channel=\"facility_maintenance\"。\n"
    "若为 none 或 routine_pedestrian，contact_channel 必须为 null 且 request_safety_hold=false。\n"
    "附加零剧透观察字段（仅填客观可见内容，不确定则留空串 \"\"）："
    "benign_activity（日常非异常动作可填 \"系鞋带\"|\"弯腰捡拾\"|\"坐下休息\"|\"长椅旁有包\"|\"本人放包\"|\"本人取包\"|"
    "\"拍照\"|\"交谈\"|\"招手\"|\"拉伸\"|\"看时间\"|\"驻足观看\"|\"通过路口\"|\"排队\"|\"取包（归属未确认）\"，否则 \"\"）、"
    "bearing_view（\"左前方\"|\"正前方\"|\"右前方\"，或 \"\"）、"
    "actor_clothing（当事人配饰、上装、裤装、鞋等顿号分隔，无则 \"\"）、"
    "helper_clothing（近身蹲下查看倒地者人员衣着，无则 \"\"）、"
    "outcome_note（片段末可见结局，如 \"已起身站稳\"|\"第三人携包离开原位\"|\"箱体落地后静止\"，无则 \"\"）。\n"
    "请输出简洁的过去片段总结 summary，并只回复 1 个紧凑 JSON 对象：\n"
    '{"change_kind":"none"|"routine_pedestrian"|"person_fall"|"item_removed_or_displaced"|"hazard_or_blockage",'
    '"severity":"info"|"warning"|"critical",'
    '"summary":"客观过去片段简述",'
    '"signage_text":"可读标识或空串",'
    '"contact_channel":null|"medical_emergency"|"security_dispatch"|"facility_maintenance"|"operator",'
    '"contact_message":"派单或联络内容（含位置与可读文字）",'
    '"request_safety_hold":false,'
    '"confidence":0.0,'
    '"benign_activity":"",'
    '"bearing_view":"",'
    '"actor_clothing":"",'
    '"helper_clothing":"",'
    '"outcome_note":""}'
)


@dataclass
class _SensorFrame:
    """单帧纯传感器图像元数据、灰度缩略图、内存 JPEG 快照与绑定估计位姿。"""

    frame_idx: int
    stamp_s: float
    image_path: Path
    gray: np.ndarray
    pose_xyz: list[float] | None
    floor_id: str
    yaw_rad: float = 0.0
    jpeg_bytes: bytes | None = None


@dataclass
class _CandidateWindow:
    """待收集后续帧并渲染四帧拼图与特写的候选变化窗口。"""

    win_id: int
    before: _SensorFrame
    onset: _SensorFrame
    trigger_reason: str
    trigger_metrics: dict[str, float]
    before_to_onset_count: int = 1
    subsequent: list[_SensorFrame] = field(default_factory=list)


def resolve_latest_live_rgb(
    capture_dir: Path,
    fallback_rgb: str | Path | None = None,
) -> str | Path | None:
    """优先读取 `100 ms` 环形缓冲最新纯传感器帧，失败时依次回退静态帧与 `fallback_rgb`。"""
    cap = Path(capture_dir).resolve()
    ring_latest = cap / "interactive_ring" / "latest.json"
    if ring_latest.is_file():
        try:
            data = json.loads(ring_latest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
        if isinstance(data, Mapping) and data.get("ground_truth_included") is not True:
            raw_path = data.get("path")
            if isinstance(raw_path, str) and raw_path.strip():
                try:
                    resolved = Path(raw_path).resolve(strict=True)
                except OSError:
                    resolved = None
                if resolved is not None and resolved.is_file() and resolved.is_relative_to(cap):
                    return str(resolved)
    sim_frame = waypoint_mailbox.latest_sim_frame(cap)
    if isinstance(sim_frame, Mapping) and sim_frame.get("latest"):
        return sim_frame["latest"]
    return fallback_rgb


def _decode_gray_from_bytes(raw_bytes: bytes) -> np.ndarray:
    """从内存图像字节解码 `96×54` 归一化灰度缩略图，避免槽位覆写竞态。"""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        gray = img.convert("L").resize((_GRAY_W, _GRAY_H), Image.BILINEAR)
        return np.asarray(gray, dtype=np.float32) / 255.0


def _open_rgb_image(image_path: Path, raw_bytes: bytes | None = None) -> Image.Image:
    """优先从内存字节打开 RGB 图像，缺失时回退至磁盘路径。"""
    if raw_bytes is not None:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return img.convert("RGB")
    with Image.open(image_path) as img:
        return img.convert("RGB")


def load_gray_thumbnail(image_path: Path) -> np.ndarray:
    """将传感器图像缩放为 `96×54` 灰度并归一化至 `[0, 1]` 浮点数组。"""
    with Image.open(image_path) as img:
        gray = img.convert("L").resize((_GRAY_W, _GRAY_H), Image.BILINEAR)
        return np.asarray(gray, dtype=np.float32) / 255.0


def compute_patch_change_metrics(
    prev_gray: np.ndarray,
    cur_gray: np.ndarray,
) -> tuple[float, float, float]:
    """按 `6×8=48` 斑块（每块 `9×12` 像素）计算 `(top2, mean_all, ratio)` 显著性指标。"""
    if prev_gray.shape != (_GRAY_H, _GRAY_W) or cur_gray.shape != (_GRAY_H, _GRAY_W):
        raise ValueError(
            f"灰度缩略图尺寸须为 ({_GRAY_H}, {_GRAY_W})，实际为 {prev_gray.shape} / {cur_gray.shape}"
        )
    cell_h = _GRAY_H // _PATCH_ROWS
    cell_w = _GRAY_W // _PATCH_COLS
    diff = np.abs(cur_gray - prev_gray).reshape(_PATCH_ROWS, cell_h, _PATCH_COLS, cell_w)
    patch_means = diff.mean(axis=(1, 3)).ravel()
    top2 = float(np.mean(np.sort(patch_means)[-2:]))
    mean_all = float(np.mean(patch_means))
    ratio = top2 / max(1e-4, mean_all)
    return top2, mean_all, ratio


def _extract_json_object(raw_text: str | None) -> dict[str, Any] | None:
    """容错提取模型响应中的首个顶层 JSON 对象。"""
    if not isinstance(raw_text, str):
        return None
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(text[idx:])
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _extract_stamp_s(rec: Mapping[str, Any]) -> float | None:
    """从 `index.jsonl` 行中安全提取有限仿真秒数。"""
    for key in ("stamp_s", "source_time_s"):
        val = rec.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return float(val)
    ns = rec.get("stamp_ns")
    if isinstance(ns, (int, float)) and not isinstance(ns, bool) and math.isfinite(float(ns)):
        return float(ns) / 1e9
    return None


def _extract_estimated_pose_xyz_yaw(
    obs: Mapping[str, Any] | None,
    pose_source: str,
) -> tuple[list[float] | None, float]:
    """从邮箱观测中提取有限 3D 估计位置与偏航角（不含真值）。"""
    if not isinstance(obs, Mapping):
        return None, 0.0
    poses = obs.get("poses")
    entry = poses.get(pose_source) if isinstance(poses, Mapping) else None
    if not isinstance(entry, Mapping):
        entry = obs.get("pose") if isinstance(obs.get("pose"), Mapping) else None
    if not isinstance(entry, Mapping):
        return None, 0.0
    xyz = entry.get("position_xyz_m") or entry.get("xyz")
    if not isinstance(xyz, (list, tuple)) or len(xyz) < 3:
        return None, 0.0
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in xyz[:3]):
        return None, 0.0
    vals = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
    if not all(math.isfinite(v) for v in vals):
        return None, 0.0
    yaw_raw = entry.get("yaw_rad", 0.0)
    yaw_val = (
        float(yaw_raw)
        if isinstance(yaw_raw, (int, float)) and not isinstance(yaw_raw, bool) and math.isfinite(float(yaw_raw))
        else 0.0
    )
    return [round(v, 3) for v in vals], yaw_val


def _aligned_abs_diff(ref_gray: np.ndarray, cur_gray: np.ndarray) -> np.ndarray:
    """在离散二维整数平移网格上取重叠区中位绝对差最小位移，抑制转向背景视差。"""
    h, w = ref_gray.shape
    best_score = float("inf")
    best_norm = 10**6
    best_diff: np.ndarray | None = None
    for dy in _SHIFT_DY_CANDIDATES:
        ref_y0 = max(0, -dy)
        ref_y1 = h - max(0, dy)
        cur_y0 = max(0, dy)
        cur_y1 = h - max(0, -dy)
        for dx in _SHIFT_DX_CANDIDATES:
            ref_x0 = max(0, -dx)
            ref_x1 = w - max(0, dx)
            cur_x0 = max(0, dx)
            cur_x1 = w - max(0, -dx)
            ov_diff = np.abs(cur_gray[cur_y0:cur_y1, cur_x0:cur_x1] - ref_gray[ref_y0:ref_y1, ref_x0:ref_x1])
            score = float(np.median(ov_diff))
            norm = abs(dx) + abs(dy)
            if score < best_score - 1e-7 or (abs(score - best_score) <= 1e-7 and norm < best_norm):
                best_score = score
                best_norm = norm
                aligned = np.zeros((h, w), dtype=np.float32)
                aligned[ref_y0:ref_y1, ref_x0:ref_x1] = ov_diff
                best_diff = aligned
    return best_diff if best_diff is not None else np.abs(cur_gray - ref_gray)


def compute_episode_motion_roi(
    frames: Sequence[_SensorFrame],
) -> tuple[tuple[float, float, float, float], dict[str, Any]]:
    """先做轻量 2D 平移对齐补偿自车视差，再聚合 `6×8` 斑块热力图定位主变化区。"""
    default_half = _ROI_BOX_SIZE * 0.5
    default_box = (
        round(0.5 - default_half, 4),
        round(0.5 - default_half, 4),
        round(0.5 + default_half, 4),
        round(0.5 + default_half, 4),
    )
    if len(frames) < 2:
        return default_box, {
            "sampled_frames": len(frames),
            "duration_s": 0.0,
            "dx_norm": 0.0,
            "dy_norm": 0.0,
        }
    f_before = frames[0]
    cell_h = _GRAY_H // _PATCH_ROWS
    cell_w = _GRAY_W // _PATCH_COLS
    heat = np.zeros((_PATCH_ROWS, _PATCH_COLS), dtype=np.float32)
    centroids: list[tuple[float, float]] = []
    yy, xx = np.meshgrid(
        (np.arange(_PATCH_ROWS, dtype=np.float32) + 0.5) / _PATCH_ROWS,
        (np.arange(_PATCH_COLS, dtype=np.float32) + 0.5) / _PATCH_COLS,
        indexing="ij",
    )
    for frame in frames[1:]:
        diff = _aligned_abs_diff(f_before.gray, frame.gray).reshape(_PATCH_ROWS, cell_h, _PATCH_COLS, cell_w)
        patch = diff.mean(axis=(1, 3))
        heat = np.maximum(heat, patch)
        total_e = float(patch.sum())
        if total_e > 1e-5:
            centroids.append((float((patch * xx).sum() / total_e), float((patch * yy).sum() / total_e)))
    max_val = float(heat.max())
    if max_val <= 1e-6:
        roi_box = default_box
    else:
        best_score = -1.0
        best_rc = (1, 3)
        for row in range(_PATCH_ROWS - 1):
            for col in range(_PATCH_COLS - 1):
                score = float(heat[row : row + 2, col : col + 2].sum())
                if score > best_score:
                    best_score = score
                    best_rc = (row, col)
        cx = (best_rc[1] + 1.0) / _PATCH_COLS
        cy = (best_rc[0] + 1.0) / _PATCH_ROWS
        x0 = max(0.0, min(1.0 - _ROI_BOX_SIZE, cx - default_half))
        y0 = max(0.0, min(1.0 - _ROI_BOX_SIZE, cy - default_half))
        x1 = min(1.0, x0 + _ROI_BOX_SIZE)
        y1 = min(1.0, y0 + _ROI_BOX_SIZE)
        roi_box = (round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4))
    dx_norm = round(centroids[-1][0] - centroids[0][0], 4) if len(centroids) >= 2 else 0.0
    dy_norm = round(centroids[-1][1] - centroids[0][1], 4) if len(centroids) >= 2 else 0.0
    duration_s = round(max(0.0, float(frames[-1].stamp_s) - float(f_before.stamp_s)), 3)
    return roi_box, {
        "sampled_frames": len(frames),
        "duration_s": duration_s,
        "dx_norm": dx_norm,
        "dy_norm": dy_norm,
    }


def render_change_strip(
    image_paths: tuple[Path, Path, Path, Path],
    stamps_s: tuple[float, float, float, float],
    out_path: Path,
    *,
    roi_box_norm: tuple[float, float, float, float] | None = None,
    frame_bytes: tuple[bytes | None, bytes | None, bytes | None, bytes | None] | None = None,
) -> Path:
    """将 `[BEFORE, ONSET, DURING, AFTER]` 渲染为带清晰顶栏标注与可选黄框的 `1024×1024` 2×2 JPEG。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (_STRIP_SIZE, _STRIP_SIZE), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    labels = ("[1] BEFORE", "[2] ONSET", "[3] DURING", "[4] AFTER")
    positions = ((0, 0), (_TILE_SIZE, 0), (0, _TILE_SIZE), (_TILE_SIZE, _TILE_SIZE))
    bytes_seq = frame_bytes if frame_bytes is not None else (None, None, None, None)
    for path, raw_b, stamp_s, label, (ox, oy) in zip(image_paths, bytes_seq, stamps_s, labels, positions):
        tile = _open_rgb_image(path, raw_b).resize((_TILE_SIZE, _TILE_SIZE), Image.BILINEAR)
        canvas.paste(tile, (ox, oy))
        if roi_box_norm is not None:
            rx0, ry0, rx1, ry1 = roi_box_norm
            bx0 = ox + max(0, min(_TILE_SIZE - 2, int(round(rx0 * _TILE_SIZE))))
            by0 = oy + max(0, min(_TILE_SIZE - 2, int(round(ry0 * _TILE_SIZE))))
            bx1 = ox + max(bx0 - ox + 1, min(_TILE_SIZE - 1, int(round(rx1 * _TILE_SIZE))))
            by1 = oy + max(by0 - oy + 1, min(_TILE_SIZE - 1, int(round(ry1 * _TILE_SIZE))))
            draw.rectangle((bx0, by0, bx1, by1), outline=(255, 230, 0), width=3)
        draw.rectangle((ox, oy, ox + _TILE_SIZE, oy + 28), fill=(16, 16, 16))
        draw.text((ox + 10, oy + 8), f"{label} t={stamp_s:.1f}s", fill=(255, 255, 255), font=font)
    tmp_path = out_path.with_name(f".{out_path.stem}.tmp.{out_path.suffix.lstrip('.')}")
    canvas.save(tmp_path, format="JPEG", quality=88)
    tmp_path.replace(out_path)
    return out_path


def render_roi_zoom_strip(
    frames_4: tuple[_SensorFrame, _SensorFrame, _SensorFrame, _SensorFrame],
    roi_box_norm: tuple[float, float, float, float],
    out_path: Path,
) -> Path:
    """从 4 关键帧原分辨率图裁剪 `roi_box_norm` 并放大拼为 `1024×1024` 2×2 特写 JPEG。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (_STRIP_SIZE, _STRIP_SIZE), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    labels = ("[ROI-1] BEFORE", "[ROI-2] ONSET", "[ROI-3] DURING", "[ROI-4] AFTER")
    positions = ((0, 0), (_TILE_SIZE, 0), (0, _TILE_SIZE), (_TILE_SIZE, _TILE_SIZE))
    rx0, ry0, rx1, ry1 = roi_box_norm
    for frame, label, (ox, oy) in zip(frames_4, labels, positions):
        full_img = _open_rgb_image(frame.image_path, frame.jpeg_bytes)
        w, h = full_img.size
        px0 = max(0, min(w - 1, int(round(rx0 * w))))
        py0 = max(0, min(h - 1, int(round(ry0 * h))))
        px1 = max(px0 + 1, min(w, int(round(rx1 * w))))
        py1 = max(py0 + 1, min(h, int(round(ry1 * h))))
        crop = full_img.crop((px0, py0, px1, py1)).resize((_TILE_SIZE, _TILE_SIZE), Image.BILINEAR)
        canvas.paste(crop, (ox, oy))
        draw.rectangle((ox, oy, ox + _TILE_SIZE, oy + 28), fill=(16, 16, 16))
        draw.text((ox + 10, oy + 8), f"{label} t={frame.stamp_s:.1f}s", fill=(255, 255, 255), font=font)
    tmp_path = out_path.with_name(f".{out_path.stem}.tmp.{out_path.suffix.lstrip('.')}")
    canvas.save(tmp_path, format="JPEG", quality=88)
    tmp_path.replace(out_path)
    return out_path


def parse_curator_finding(raw_text: str | None) -> dict[str, Any]:
    """容错解析后台 VLM 研判 JSON，并强制落实严重度/派单通道/安全驻留不变量。"""
    obj = _extract_json_object(raw_text)
    if obj is None:
        return {
            "change_kind": "none",
            "severity": "info",
            "summary": "",
            "signage_text": "",
            "contact_channel": None,
            "contact_message": "",
            "request_safety_hold": False,
            "confidence": 0.0,
            "benign_activity": "",
            "bearing_view": "",
            "actor_clothing": "",
            "helper_clothing": "",
            "outcome_note": "",
            "parse_ok": False,
        }

    kind = str(obj.get("change_kind") or "none").strip().lower()
    if kind not in VALID_CHANGE_KINDS:
        kind = "none"
    summary = str(obj.get("summary") or "").strip()[:240]
    signage_text = str(obj.get("signage_text") or "").strip()[:120]
    raw_benign = str(obj.get("benign_activity") or "").strip()
    benign_activity = raw_benign if raw_benign in _VALID_BENIGN_ACTIVITIES else ""
    raw_bearing = str(obj.get("bearing_view") or "").strip()
    bearing_view = raw_bearing if raw_bearing in _VALID_BEARING_VIEWS else ""
    actor_clothing = str(obj.get("actor_clothing") or "").strip()[:120]
    helper_clothing = str(obj.get("helper_clothing") or "").strip()[:120]
    outcome_note = str(obj.get("outcome_note") or "").strip()[:120]
    obs_fields = {
        "benign_activity": benign_activity,
        "bearing_view": bearing_view,
        "actor_clothing": actor_clothing,
        "helper_clothing": helper_clothing,
        "outcome_note": outcome_note,
    }
    raw_conf = obj.get("confidence", 0.0)
    try:
        conf = float(raw_conf) if not isinstance(raw_conf, bool) else 0.0
    except (TypeError, ValueError):
        conf = 0.0
    conf = max(0.0, min(1.0, conf)) if math.isfinite(conf) else 0.0

    if kind not in _ACTIONABLE_CHANGE_KINDS:
        return {
            "change_kind": kind,
            "severity": "info",
            "summary": summary,
            "signage_text": signage_text,
            "contact_channel": None,
            "contact_message": "",
            "request_safety_hold": False,
            "confidence": round(conf, 3),
            **obs_fields,
            "parse_ok": True,
        }

    raw_sev = str(obj.get("severity") or "warning").strip().lower()
    severity = raw_sev if raw_sev in _VALID_SEVERITIES else "warning"
    raw_ch = obj.get("contact_channel")
    channel = str(raw_ch).strip().lower() if isinstance(raw_ch, str) else ""
    if channel not in _VALID_CHANNELS:
        channel = ""

    hold_flag = False
    if kind == "person_fall":
        severity = "critical"
        channel = "medical_emergency"
        hold_flag = obj.get("request_safety_hold") is True
    elif kind == "item_removed_or_displaced":
        if severity == "info":
            severity = "warning"
        if channel not in ("security_dispatch", "operator"):
            channel = "security_dispatch"
    elif kind == "hazard_or_blockage":
        if severity == "info":
            severity = "warning"
        if not channel:
            channel = "facility_maintenance"

    contact_msg = str(obj.get("contact_message") or "").strip()[:240]
    if not contact_msg:
        contact_msg = summary
        if signage_text and signage_text not in contact_msg:
            contact_msg = f"{contact_msg} (signage: {signage_text})"[:240]
    elif signage_text and signage_text not in contact_msg:
        contact_msg = f"{contact_msg} | {signage_text}"[:240]

    return {
        "change_kind": kind,
        "severity": severity,
        "summary": summary or kind,
        "signage_text": signage_text,
        "contact_channel": channel or None,
        "contact_message": contact_msg or (summary or kind),
        "request_safety_hold": hold_flag,
        "confidence": round(conf, 3),
        **obs_fields,
        "parse_ok": True,
    }


def _severity_to_urgency(severity: str) -> str:
    """将事件严重度映射为派单紧急度。"""
    if severity == "critical":
        return "critical"
    if severity == "warning":
        return "high"
    return "normal"


def _is_timeout_exc(exc: BaseException) -> bool:
    """判定异常是否属于超时类错误。"""
    return isinstance(exc, TimeoutError) or "timed out" in str(exc).lower()


class BackendChangeCurator:
    """独立后台守护策展器：检测局部视觉突变、生成四帧拼图并异步提交 VLM 研判落盘。"""

    def __init__(
        self,
        capture_dir: str | Path,
        *,
        out_dir: str | Path | None = None,
        run_dir: str | Path | None = None,
        pose_source: str = "livo_post_vio",
        provider: str = "deepseek_official",
        model: str | None = None,
        transport: Any = None,
        curation_ledger: Any = None,
        curation_lock: threading.Lock | None = None,
        on_finding: Callable[[dict[str, Any]], None] | None = None,
        poll_interval_s: float = 0.20,
        warmup_s: float = 7.5,
        top2_threshold: float = 0.055,
        ratio_threshold: float = 6.0,
        cooldown_s: float = 6.0,
        max_wait_frames: int = 2,
        min_window_sim_s: float = 1.8,
        lookback_target_s: float = 1.0,
        max_wait_sim_s: float = 4.5,
        max_no_window_sim_s: float = 15.0,
        dispatch_dedup_s: float = 20.0,
        dispatch_dedup_map: dict[tuple[str, str], float] | None = None,
        timeout_s: float = 18.0,
        max_workers: int = 1,
    ) -> None:
        self.capture_dir = Path(capture_dir).resolve()
        self.run_dir = Path(run_dir).resolve() if run_dir is not None else self.capture_dir.parent
        self.out_dir = (
            Path(out_dir).resolve()
            if out_dir is not None
            else (self.run_dir / "backend_curation")
        )
        self.mailbox = waypoint_mailbox.mailbox_for(self.capture_dir)
        self.index_path = self.capture_dir / "interactive_frames" / "index.jsonl"
        self.ring_dir = self.capture_dir / "interactive_ring"
        self.ring_index_path = self.ring_dir / "ring_index.jsonl"
        self.ring_latest_path = self.ring_dir / "latest.json"
        self.pose_source = str(pose_source or "livo_post_vio")
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self.warmup_s = float(warmup_s)
        self.top2_threshold = float(top2_threshold)
        self.ratio_threshold = float(ratio_threshold)
        self.cooldown_s = max(0.0, float(cooldown_s))
        self.max_wait_frames = max(1, int(max_wait_frames))
        self.min_window_sim_s = max(0.0, float(min_window_sim_s))
        self.lookback_target_s = max(0.1, float(lookback_target_s))
        self.max_wait_sim_s = max(0.1, float(max_wait_sim_s))
        self.max_no_window_sim_s = max(0.0, float(max_no_window_sim_s))
        self.dispatch_dedup_s = max(0.0, float(dispatch_dedup_s))
        self.timeout_s = max(1.0, float(timeout_s))
        self.max_workers = max(1, int(max_workers))

        self._curation_lock = curation_lock if curation_lock is not None else threading.Lock()
        self._ledger = curation_ledger
        self._on_finding = on_finding

        resolved_model = model or str(
            PROVIDER_PRESETS.get(provider, {}).get("default_model", "deepseek-flash")
        )
        self.model = resolved_model
        if transport is not None:
            self._config: LlmClientConfig | None = None
            self._transport = transport
        else:
            extra_body: dict[str, Any] = (
                {"enable_thinking": False}
                if "qwen" in resolved_model.lower()
                else {"thinking": {"type": "disabled"}}
            )
            self._config = LlmClientConfig(
                provider=provider,
                model=model,
                timeout_s=self.timeout_s,
                max_tokens=480,
                temperature=0.0,
                supports_vision=True,
                stream=True,
                extra_body=extra_body,
            )
            self._transport = JsonDecisionTransport(self._config)

        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._poll_thread: threading.Thread | None = None
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._futures: list[concurrent.futures.Future[None]] = []
        self._closed = False

        self._file_offset = 0
        self._ring_file_offset = 0
        self._last_ingested_stamp_s: float | None = None
        self._source_cadence = "still_2s"
        self._origin_z: float | None = None
        self._prev_frame: _SensorFrame | None = None
        self._last_frame: _SensorFrame | None = None
        self._history: deque[_SensorFrame] = deque(maxlen=90)
        self._open_window: _CandidateWindow | None = None
        self._next_win_id = 0
        self._last_trigger_sim_s: float | None = None
        self._pending_hints: deque[tuple[str, float]] = deque(maxlen=8)
        self._last_dispatch_sim_s: dict[tuple[str, str], float] = (
            dispatch_dedup_map if dispatch_dedup_map is not None else {}
        )
        self._episodic_timeline: deque[dict[str, Any]] = deque(maxlen=_MAX_EPISODIC_TIMELINE)
        self._last_wakeup_mono = 0.0

        self._stats_lock = threading.Lock()
        self._frames_scanned = 0
        self._gt_frames_skipped = 0
        self._hints_received = 0
        self._windows_triggered = 0
        self._strips_rendered = 0
        self._roi_strips_rendered = 0
        self._episodic_digests_written = 0
        self._s2_wakeups_requested = 0
        self._analyses_completed = 0
        self._analyses_errors = 0
        self._analyses_timeouts = 0
        self._events_written = 0
        self._dispatches_written = 0
        self._dispatches_deduped = 0
        self._change_kind_counts: dict[str, int] = {}

    def attach_runner_sinks(
        self,
        *,
        lock: threading.Lock | None = None,
        ledger: Any = None,
        on_finding: Callable[[dict[str, Any]], None] | None = None,
        run_dir: str | Path | None = None,
        pose_source: str | None = None,
        dispatch_dedup_map: dict[tuple[str, str], float] | None = None,
    ) -> None:
        """绑定前台运行器的共享锁、4D 台账、跨生产者去重表与回调。"""
        if lock is not None:
            self._curation_lock = lock
        if ledger is not None:
            self._ledger = ledger
        if on_finding is not None:
            self._on_finding = on_finding
        if run_dir is not None:
            self.run_dir = Path(run_dir).resolve()
        if pose_source is not None:
            self.pose_source = str(pose_source)
        if dispatch_dedup_map is not None:
            with self._curation_lock:
                for key, val in self._last_dispatch_sim_s.items():
                    dispatch_dedup_map.setdefault(key, val)
                self._last_dispatch_sim_s = dispatch_dedup_map

    def start(self) -> None:
        """启动后台低频轮询守护线程与有界异步 VLM 线程池。"""
        with self._state_lock:
            if self._poll_thread is not None and self._poll_thread.is_alive():
                return
            self._closed = False
            self._stop_event.clear()
            if self._executor is None:
                self._executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=self.max_workers,
                    thread_name_prefix="backend-curator",
                )
            self._poll_thread = threading.Thread(
                target=self._poll_loop,
                name="backend-change-curator",
                daemon=True,
            )
            self._poll_thread.start()

    def notify_external_hint(self, reason: str, sim_s: float = 0.0) -> None:
        """接收前台 S1 异常/精查信号提示，在满足预热与冷却时触发候选四帧窗口。"""
        clean_reason = str(reason or "s1_hint").strip()[:64] or "s1_hint"
        eff_sim = (
            float(sim_s)
            if isinstance(sim_s, (int, float))
            and not isinstance(sim_s, bool)
            and math.isfinite(float(sim_s))
            else 0.0
        )
        with self._state_lock:
            self._pending_hints.append((clean_reason, eff_sim))
        with self._stats_lock:
            self._hints_received += 1

    def _poll_loop(self) -> None:
        """后台循环：每 `poll_interval_s` 增量扫描传感器帧索引并推进窗口状态机。"""
        while not self._stop_event.is_set():
            try:
                self._scan_once()
            except Exception as exc:
                _logger.warning("后台变化策展扫描异常: %s", type(exc).__name__)
            self._stop_event.wait(timeout=self.poll_interval_s)
        try:
            self._scan_once(include_partial_tail=True)
            self._flush_open_window()
        except Exception as exc:
            _logger.warning("后台变化策展收尾扫描异常: %s", type(exc).__name__)

    def _resolve_frame_path(self, rec: Mapping[str, Any], *, base_dir: Path | None = None) -> Path | None:
        """校验传感器帧路径存在且位于允许的运行目录范围内。"""
        raw = rec.get("path") or rec.get("rgb_path") or rec.get("image_path")
        if not isinstance(raw, str) or not raw.strip():
            return None
        fallback_dir = base_dir if base_dir is not None else self.index_path.parent
        cand = Path(raw)
        if not cand.is_file():
            fallback = fallback_dir / cand.name
            cand = fallback if fallback.is_file() else cand
        try:
            resolved = cand.resolve(strict=True)
        except OSError:
            return None
        if not resolved.is_file():
            return None
        allowed_roots = (
            fallback_dir.resolve(),
            self.index_path.parent.resolve(),
            self.ring_dir.resolve(),
            self.capture_dir,
            self.run_dir,
        )
        if not any(resolved.is_relative_to(root) for root in allowed_roots):
            return None
        return resolved

    def _read_new_records_from_path(
        self,
        index_path: Path,
        offset: int,
        *,
        include_partial_tail: bool = False,
    ) -> tuple[list[dict[str, Any]], int]:
        """按字节偏移增量读取指定 JSONL 索引的新增完整行。"""
        if not index_path.is_file():
            return [], offset
        cur_offset = offset
        try:
            file_size = index_path.stat().st_size
            if file_size < cur_offset:
                cur_offset = 0
            with index_path.open("rb") as fh:
                fh.seek(cur_offset)
                raw = fh.read()
        except OSError:
            return [], cur_offset
        if not raw:
            return [], cur_offset
        consumed = len(raw)
        if not include_partial_tail and not raw.endswith(b"\n"):
            last_nl = raw.rfind(b"\n")
            if last_nl < 0:
                return [], cur_offset
            consumed = last_nl + 1
            raw = raw[:consumed]
        cur_offset += consumed
        records: list[dict[str, Any]] = []
        for raw_line in raw.splitlines():
            text = raw_line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                parsed = json.loads(text)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                records.append(parsed)
        return records, cur_offset

    def _read_new_index_records(self, *, include_partial_tail: bool = False) -> list[dict[str, Any]]:
        """兼容入口：按字节偏移增量读取 `interactive_frames/index.jsonl`。"""
        records, self._file_offset = self._read_new_records_from_path(
            self.index_path,
            self._file_offset,
            include_partial_tail=include_partial_tail,
        )
        return records

    def _read_ring_latest_seq(self) -> int | None:
        """读取环形缓冲 `latest.json` 的最新序列号，用于绕回槽位跳过校验。"""
        if not self.ring_latest_path.is_file():
            return None
        try:
            parsed = json.loads(self.ring_latest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if isinstance(parsed, Mapping):
            seq = parsed.get("seq")
            if isinstance(seq, int) and not isinstance(seq, bool):
                return seq
        return None

    def _scan_once(self, *, include_partial_tail: bool = False) -> None:
        """执行单次增量帧扫描（优先 `100 ms` 环形缓冲并读入内存防覆写），处理外部提示。"""
        use_ring = self.ring_index_path.is_file()
        latest_seq: int | None = None
        if use_ring:
            latest_seq = self._read_ring_latest_seq()
            records, self._ring_file_offset = self._read_new_records_from_path(
                self.ring_index_path,
                self._ring_file_offset,
                include_partial_tail=include_partial_tail,
            )
            self._source_cadence = "ring_100ms"
            base_dir = self.ring_dir
        else:
            records = self._read_new_index_records(include_partial_tail=include_partial_tail)
            self._source_cadence = "still_2s"
            base_dir = self.index_path.parent
        obs = waypoint_mailbox.read_observation(self.mailbox)
        pose_xyz, yaw_rad = _extract_estimated_pose_xyz_yaw(obs, self.pose_source)
        if pose_xyz is not None and self._origin_z is None:
            self._origin_z = pose_xyz[2]
        floor_id = (
            "F2"
            if (pose_xyz is not None and self._origin_z is not None and pose_xyz[2] >= self._origin_z + 2.4)
            else "F1"
        )
        for rec in records:
            if rec.get("ground_truth_included") is True:
                with self._stats_lock:
                    self._gt_frames_skipped += 1
                continue
            if use_ring and latest_seq is not None:
                rec_seq = rec.get("seq")
                cap = rec.get("capacity", 120)
                if (
                    isinstance(rec_seq, int)
                    and not isinstance(rec_seq, bool)
                    and isinstance(cap, int)
                    and not isinstance(cap, bool)
                    and cap > 0
                    and (latest_seq - rec_seq) >= cap
                ):
                    continue
            stamp_s = _extract_stamp_s(rec)
            if stamp_s is None:
                continue
            if use_ring and self._last_ingested_stamp_s is not None and stamp_s <= self._last_ingested_stamp_s:
                continue
            img_path = self._resolve_frame_path(rec, base_dir=base_dir)
            if img_path is None:
                continue
            try:
                jpeg_bytes = img_path.read_bytes()
                gray = _decode_gray_from_bytes(jpeg_bytes)
            except Exception:
                continue
            if self._last_ingested_stamp_s is None or stamp_s > self._last_ingested_stamp_s:
                self._last_ingested_stamp_s = stamp_s
            raw_idx = rec.get("frame", rec.get("seq"))
            frame_idx = int(raw_idx) if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) else 0
            frame = _SensorFrame(
                frame_idx=frame_idx,
                stamp_s=stamp_s,
                image_path=img_path,
                gray=gray,
                pose_xyz=(list(pose_xyz) if pose_xyz is not None else None),
                floor_id=floor_id,
                yaw_rad=yaw_rad,
                jpeg_bytes=jpeg_bytes,
            )
            self._process_frame(frame)
        self._maybe_trigger_pending_hint()

    def _select_reference_before_frame(self, target_stamp_s: float) -> _SensorFrame | None:
        """从历史环形队列选择 `t - lookback_target_s` 基线帧，保证严格早于目标时刻。"""
        earlier = [f for f in self._history if f.stamp_s < target_stamp_s - 0.05]
        if not earlier:
            return None
        in_band = [f for f in earlier if 0.35 <= (target_stamp_s - f.stamp_s) <= 2.6]
        if in_band:
            return min(in_band, key=lambda f: abs((target_stamp_s - f.stamp_s) - self.lookback_target_s))
        return max(earlier, key=lambda f: f.stamp_s)

    def _can_open_window(self, stamp_s: float) -> bool:
        """检查当前时刻是否满足预热期与冷却窗要求。"""
        if self._open_window is not None:
            return False
        if stamp_s < self.warmup_s:
            return False
        return (
            self._last_trigger_sim_s is None
            or (stamp_s - self._last_trigger_sim_s) >= self.cooldown_s
        )

    def _select_hint_frame(self, hint_sim_s: float) -> _SensorFrame | None:
        """在历史队列中回溯距离 `hint_sim_s` 不超过 2.5s 的最近传感器帧。"""
        candidates = [f for f in self._history if abs(f.stamp_s - float(hint_sim_s)) <= 2.5]
        if not candidates:
            return None
        return min(candidates, key=lambda f: abs(f.stamp_s - float(hint_sim_s)))

    def _open_candidate_window(
        self,
        frame: _SensorFrame,
        *,
        trigger_reason: str,
        metrics: dict[str, float],
        backfill_subsequent: bool = False,
    ) -> None:
        """打开新的四帧时序变化候选窗口（基线帧优先回溯至 `t - 1.0 s`）。"""
        self._next_win_id += 1
        before = self._select_reference_before_frame(frame.stamp_s) or frame
        before_to_onset = sum(1 for f in self._history if before.stamp_s <= f.stamp_s < frame.stamp_s)
        subsequent: list[_SensorFrame] = []
        if backfill_subsequent:
            subsequent = [f for f in self._history if f.stamp_s > frame.stamp_s]
        win = _CandidateWindow(
            win_id=self._next_win_id,
            before=before,
            onset=frame,
            trigger_reason=trigger_reason,
            trigger_metrics=metrics,
            before_to_onset_count=before_to_onset,
            subsequent=subsequent,
        )
        self._open_window = win
        self._last_trigger_sim_s = frame.stamp_s
        with self._stats_lock:
            self._windows_triggered += 1

    def _maybe_trigger_pending_hint(self) -> None:
        """若已有满足预热与冷却的传感器帧且存在挂起 S1 提示，回溯提示时刻开窗。"""
        with self._state_lock:
            if not self._pending_hints or self._last_frame is None:
                return
            if not self._can_open_window(self._last_frame.stamp_s):
                return
            hint_reason, hint_sim = self._pending_hints.popleft()
            target_frame = self._select_hint_frame(hint_sim)
            backfilled = target_frame is not None
            if target_frame is None:
                target_frame = self._last_frame
            self._open_candidate_window(
                target_frame,
                trigger_reason=f"s1_hint:{hint_reason}",
                metrics={"top2": 0.0, "mean_all": 0.0, "ratio": 0.0},
                backfill_subsequent=backfilled,
            )

    def _process_frame(self, frame: _SensorFrame) -> None:
        """推进单帧的斑块显著性检测、历史队列维护与候选窗口收集。"""
        with self._stats_lock:
            self._frames_scanned += 1
        win_to_submit: _CandidateWindow | None = None
        with self._state_lock:
            ref_before = self._select_reference_before_frame(frame.stamp_s)
            top2 = mean_all = ratio = 0.0
            has_diff = ref_before is not None
            if ref_before is not None:
                top2, mean_all, ratio = compute_patch_change_metrics(ref_before.gray, frame.gray)
            if self._open_window is not None:
                self._open_window.subsequent.append(frame)
                dt = frame.stamp_s - self._open_window.onset.stamp_s
                if (
                    (len(self._open_window.subsequent) >= self.max_wait_frames and dt >= self.min_window_sim_s)
                    or dt >= self.max_wait_sim_s
                ):
                    win_to_submit = self._open_window
                    self._open_window = None
            elif self._can_open_window(frame.stamp_s):
                # 清理已完成任务并统计在途积压，防止后台策展挤爆共享云端 API。
                self._futures = [f for f in self._futures if not f.done()]
                in_flight = len(self._futures)
                patch_hit = has_diff and top2 >= self.top2_threshold and ratio >= self.ratio_threshold
                local_peak_hit = (
                    has_diff
                    and top2 >= max(self.top2_threshold * 1.5, 0.09)
                    and ratio >= max(2.2, self.ratio_threshold * 0.45)
                )
                no_win_ref = self._last_trigger_sim_s if self._last_trigger_sim_s is not None else self.warmup_s
                coverage_hit = (
                    self.max_no_window_sim_s > 0.0
                    and (frame.stamp_s - no_win_ref) >= self.max_no_window_sim_s
                )
                auto_hit = patch_hit or local_peak_hit or coverage_hit
                if in_flight >= 2 and not self._pending_hints:
                    auto_hit = False
                hint_hit: tuple[str, float] | None = (
                    self._pending_hints.popleft() if self._pending_hints else None
                )
                if auto_hit or hint_hit is not None:
                    reasons: list[str] = []
                    if auto_hit:
                        if patch_hit:
                            reasons.append("patch_salience")
                        elif local_peak_hit:
                            reasons.append("local_peak")
                        if coverage_hit:
                            reasons.append("coverage_heartbeat")
                    if hint_hit is not None:
                        reasons.append(f"s1_hint:{hint_hit[0]}")
                    onset_frame = frame
                    backfilled = False
                    if hint_hit is not None:
                        hist_match = self._select_hint_frame(hint_hit[1])
                        if hist_match is not None:
                            onset_frame = hist_match
                            backfilled = True
                    self._open_candidate_window(
                        onset_frame,
                        trigger_reason="+".join(reasons),
                        metrics={
                            "top2": round(top2, 5),
                            "mean_all": round(mean_all, 5),
                            "ratio": round(ratio, 3),
                        },
                        backfill_subsequent=backfilled,
                    )
            self._prev_frame = frame
            self._last_frame = frame
            self._history.append(frame)

        if win_to_submit is not None:
            self._finalize_and_submit_window(win_to_submit)

    def _flush_open_window(self) -> None:
        """关闭当前尚未收齐后续帧的尾窗并提交研判。"""
        self._maybe_trigger_pending_hint()
        with self._state_lock:
            win = self._open_window
            self._open_window = None
        if win is not None:
            self._finalize_and_submit_window(win)

    def _finalize_and_submit_window(self, win: _CandidateWindow) -> None:
        """抽取四关键帧、渲染带黄框全局拼图与原分辨率 ROI 特写并异步提交研判。"""
        if len(win.subsequent) >= 2:
            f_after = win.subsequent[-1]
            lo = max(0, len(win.subsequent) // 4)
            hi = max(lo + 1, (3 * len(win.subsequent)) // 4)
            mid_pool = win.subsequent[lo:hi]
            f_mid = max(
                mid_pool,
                key=lambda cand: compute_patch_change_metrics(win.before.gray, cand.gray)[0],
            )
        elif len(win.subsequent) == 1:
            f_mid = win.subsequent[0]
            f_after = win.subsequent[0]
        else:
            f_mid = win.onset
            f_after = win.onset
        frames_4 = (win.before, win.onset, f_mid, f_after)
        sampled_frames = win.before_to_onset_count + 1 + len(win.subsequent)
        roi_box_norm, motion_stats = compute_episode_motion_roi([win.before, win.onset, *win.subsequent])
        motion_stats["sampled_frames"] = sampled_frames

        strip_path = self.out_dir / f"change_strip_{win.win_id:03d}.jpg"
        roi_strip_path = self.out_dir / f"roi_zoom_{win.win_id:03d}.jpg"
        try:
            render_change_strip(
                (win.before.image_path, win.onset.image_path, f_mid.image_path, f_after.image_path),
                (win.before.stamp_s, win.onset.stamp_s, f_mid.stamp_s, f_after.stamp_s),
                strip_path,
                roi_box_norm=roi_box_norm,
                frame_bytes=(
                    win.before.jpeg_bytes,
                    win.onset.jpeg_bytes,
                    f_mid.jpeg_bytes,
                    f_after.jpeg_bytes,
                ),
            )
            render_roi_zoom_strip(frames_4, roi_box_norm, roi_strip_path)
        except Exception as exc:
            _logger.warning("渲染变化拼图或特写失败 (win=%d): %s", win.win_id, type(exc).__name__)
            with self._stats_lock:
                self._analyses_errors += 1
            return

        with self._stats_lock:
            self._strips_rendered += 1
            self._roi_strips_rendered += 1

        measured_pts, _m_stamp = load_recent_measured_points(self.run_dir, window_s=2.0)
        event_xyz = (
            estimate_target_event_xyz(
                win.onset.pose_xyz,
                win.onset.yaw_rad,
                roi_box_norm=roi_box_norm,
                measured_points_xyz=measured_pts,
            )
            if win.onset.pose_xyz is not None
            else None
        )
        meta = {
            "win_id": win.win_id,
            "strip_path": strip_path,
            "roi_strip_path": roi_strip_path,
            "roi_box_norm": roi_box_norm,
            "motion_stats": motion_stats,
            "sampled_frames": sampled_frames,
            "t_start_s": win.before.stamp_s,
            "t_end_s": f_after.stamp_s,
            "onset_sim_s": win.onset.stamp_s,
            "after_sim_s": f_after.stamp_s,
            "floor_id": win.onset.floor_id,
            "pose_xyz": win.onset.pose_xyz,
            "event_xyz": event_xyz,
            "trigger_reason": win.trigger_reason,
            "trigger_metrics": dict(win.trigger_metrics),
        }
        with self._state_lock:
            if self._executor is None:
                self._executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=self.max_workers,
                    thread_name_prefix="backend-curator",
                )
            fut = self._executor.submit(self._analyze_and_persist, meta)
            self._futures.append(fut)

    def _build_request_payload(self, strip_path: Path, meta: Mapping[str, Any]) -> dict[str, Any] | None:
        """构建高细节全局四帧拼图 + ROI 放大特写 VLM 研判请求体（禁用思考）。"""
        img_part = encode_image_part(
            strip_path,
            allowed_roots=(self.out_dir,),
            detail="high",
        )
        if img_part is None:
            return None
        roi_part: dict[str, Any] | None = None
        roi_path = meta.get("roi_strip_path")
        if roi_path is not None and Path(roi_path).is_file():
            roi_part = encode_image_part(
                Path(roi_path),
                allowed_roots=(self.out_dir,),
                detail="high",
            )
        ms = meta.get("motion_stats") or {}
        user_text = (
            f"窗号={meta['win_id']}，窗口=[{meta['t_start_s']:.1f}s..{meta['t_end_s']:.1f}s]，"
            f"触发时间={meta['onset_sim_s']:.1f}s，采样帧数={meta.get('sampled_frames', 0)}，"
            f"位移=({ms.get('dx_norm', 0.0)}, {ms.get('dy_norm', 0.0)})，"
            f"触发源={meta['trigger_reason']}。"
            "图1为全局2x2时序图（黄框标出变化区），图2为黄框区域原分辨率放大特写。"
            "请结合图2特写输出 JSON 研判结果。"
        )
        user_content: list[dict[str, Any]] = [{"type": "text", "text": user_text}, img_part]
        if roi_part is not None:
            user_content.append(roi_part)
        model_name = self._config.model if self._config is not None else self.model
        extra_body = (
            self._config.extra_body
            if self._config is not None
            else ({"enable_thinking": False} if "qwen" in model_name.lower() else {"thinking": {"type": "disabled"}})
        )
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": _CURATOR_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": 480,
            "temperature": 0.0,
            "stream": True,
        }
        if extra_body:
            payload.update(extra_body)
        return payload

    def _analyze_and_persist(self, meta: dict[str, Any]) -> None:
        """执行单次异步 VLM 研判，写入过去片段摘要并按选择性路由通知 S2。"""
        strip_path: Path = meta["strip_path"]
        payload = self._build_request_payload(strip_path, meta)
        if payload is None:
            with self._stats_lock:
                self._analyses_errors += 1
            return
        raw_text = ""
        for attempt in range(2):
            try:
                raw_text = self._transport.complete(
                    payload,
                    deadline=time.monotonic() + self.timeout_s,
                    is_complete=lambda txt: _extract_json_object(txt) is not None,
                )
                break
            except Exception as exc:
                if _is_timeout_exc(exc) and attempt == 0:
                    _logger.warning("后台变化研判请求超时，快速重试一次 (win=%d)", meta["win_id"])
                    continue
                with self._stats_lock:
                    if _is_timeout_exc(exc):
                        self._analyses_timeouts += 1
                    else:
                        self._analyses_errors += 1
                _logger.warning("后台变化研判请求失败 (win=%d): %s", meta["win_id"], type(exc).__name__)
                return

        finding = parse_curator_finding(raw_text)
        kind = str(finding["change_kind"])
        notify_s2 = kind in _ACTIONABLE_CHANGE_KINDS
        roi_ref = str(meta["roi_strip_path"]) if meta.get("roi_strip_path") else ""
        onset_sim_val = float(meta.get("onset_sim_s", meta["t_start_s"]))
        after_sim_val = float(meta.get("after_sim_s", meta["t_end_s"]))
        reported_wall_s = round(time.time(), 3)
        digest_record: dict[str, Any] = {
            "win_id": int(meta["win_id"]),
            "t_start_s": round(float(meta["t_start_s"]), 3),
            "t_end_s": round(float(meta["t_end_s"]), 3),
            "observed_sim_s": round(onset_sim_val, 3),
            "confirmed_sim_s": round(after_sim_val, 3),
            "reported_wall_s": reported_wall_s,
            "sampled_frames": int(meta.get("sampled_frames", 0)),
            "change_kind": kind,
            "summary": str(finding["summary"]),
            "signage_text": str(finding["signage_text"]),
            "benign_activity": str(finding.get("benign_activity") or ""),
            "bearing_view": str(finding.get("bearing_view") or ""),
            "actor_clothing": str(finding.get("actor_clothing") or ""),
            "helper_clothing": str(finding.get("helper_clothing") or ""),
            "outcome_note": str(finding.get("outcome_note") or ""),
            "notify_s2": notify_s2,
            "evidence_ref": str(strip_path),
            "roi_evidence_ref": roi_ref,
            "confidence": finding["confidence"],
            "floor_id": str(meta["floor_id"]),
            "robot_xyz": (list(meta["pose_xyz"]) if meta.get("pose_xyz") is not None else []),
            "event_xyz": (list(meta["event_xyz"]) if meta.get("event_xyz") is not None else None),
        }
        with self._curation_lock:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with (self.out_dir / "episodic_digests.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(digest_record, ensure_ascii=False, separators=(",", ":")) + "\n")
            if kind == "routine_pedestrian":
                self._episodic_timeline.append(digest_record)
        with self._stats_lock:
            self._analyses_completed += 1
            self._episodic_digests_written += 1
            self._change_kind_counts[kind] = self._change_kind_counts.get(kind, 0) + 1
        if not notify_s2:
            return

        self._persist_actionable_finding(meta, finding, digest_record)

    def _persist_actionable_finding(
        self,
        meta: dict[str, Any],
        finding: dict[str, Any],
        digest_record: dict[str, Any],
    ) -> None:
        """在 `_curation_lock` 保护下幂等落盘可行动事件、跨生产者去重派单并按冷却唤醒 S2。"""
        strip_path_str = str(meta["strip_path"])
        roi_ref = str(meta["roi_strip_path"]) if meta.get("roi_strip_path") else ""
        t_start_s = round(float(meta["t_start_s"]), 3)
        t_end_s = round(float(meta["t_end_s"]), 3)
        sampled_frames = int(meta.get("sampled_frames", 0))
        onset_sim_s = round(float(meta["onset_sim_s"]), 3)
        floor_id = str(meta["floor_id"])
        pose_xyz = meta["pose_xyz"]
        event_xyz = meta.get("event_xyz") or pose_xyz
        win_id = int(meta["win_id"])
        kind = str(finding["change_kind"])
        severity = str(finding["severity"])
        summary = str(finding["summary"])
        signage_text = str(finding["signage_text"])
        channel = finding["contact_channel"]
        hold_flag = bool(finding["request_safety_hold"])

        with self._curation_lock:
            self._episodic_timeline.append(digest_record)
            receipt: dict[str, Any] = {}
            if self._ledger is not None:
                receipt = self._ledger.record_event(
                    event_type=kind,
                    summary=summary,
                    xyz_m=(tuple(event_xyz) if event_xyz is not None else None),
                    floor_id=floor_id,
                    room_id=floor_id,
                    evidence_ref=strip_path_str,
                    severity=severity,
                    sim_time_s=onset_sim_s,
                )
            event_record: dict[str, Any] = {
                "kind": "event",
                "producer": "backend_change_curator",
                "win_id": win_id,
                "change_kind": kind,
                "severity": severity,
                "summary": summary,
                "signage_text": signage_text,
                "confidence": finding["confidence"],
                "request_safety_hold": hold_flag,
                "trigger_reason": meta["trigger_reason"],
                "evidence_ref": strip_path_str,
                "roi_evidence_ref": roi_ref,
                "t_start_s": t_start_s,
                "t_end_s": t_end_s,
                "observed_sim_s": onset_sim_s,
                "confirmed_sim_s": round(float(meta.get("after_sim_s", meta["t_end_s"])), 3),
                "reported_wall_s": digest_record["reported_wall_s"],
                "sampled_frames": sampled_frames,
                "sim_time_s": onset_sim_s,
                "floor_id": floor_id,
                "robot_xyz": (list(pose_xyz) if pose_xyz is not None else []),
                "event_xyz": (list(event_xyz) if event_xyz is not None else None),
                "receipt": receipt,
            }
            self.run_dir.mkdir(parents=True, exist_ok=True)
            with (self.run_dir / "agent_4d_events.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event_record, ensure_ascii=False, separators=(",", ":")) + "\n")
            with self._stats_lock:
                self._events_written += 1

            dispatch_record: dict[str, Any] | None = None
            if isinstance(channel, str) and channel in _VALID_CHANNELS:
                dedup_floor_key = (channel, floor_id)
                dedup_kind_key = (channel, kind)
                prev_floor = self._last_dispatch_sim_s.get(dedup_floor_key)
                prev_kind = self._last_dispatch_sim_s.get(dedup_kind_key)
                is_dup = (
                    (prev_floor is not None and abs(onset_sim_s - prev_floor) <= self.dispatch_dedup_s)
                    or (prev_kind is not None and abs(onset_sim_s - prev_kind) <= self.dispatch_dedup_s)
                )
                if is_dup:
                    with self._stats_lock:
                        self._dispatches_deduped += 1
                else:
                    self._last_dispatch_sim_s[dedup_floor_key] = onset_sim_s
                    self._last_dispatch_sim_s[dedup_kind_key] = onset_sim_s
                    dispatch_record = {
                        "dispatch_id": f"disp_bc_{win_id}_{uuid.uuid4().hex[:6]}",
                        "producer": "backend_change_curator",
                        "sim_time_s": onset_sim_s,
                        "floor_id": floor_id,
                        "robot_xyz": (list(pose_xyz) if pose_xyz is not None else []),
                        "channel": channel,
                        "urgency": _severity_to_urgency(severity),
                        "message": str(finding["contact_message"]),
                        "location_hint": signage_text,
                        "hold_position": hold_flag,
                        "evidence_ref": strip_path_str,
                        "roi_evidence_ref": roi_ref,
                        "change_kind": kind,
                        "signage_text": signage_text,
                    }
                    with (self.run_dir / "agent_dispatch_calls.jsonl").open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(dispatch_record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    with self._stats_lock:
                        self._dispatches_written += 1

            now_mono = time.monotonic()
            if (now_mono - self._last_wakeup_mono) >= _BACKEND_S2_WAKEUP_COOLDOWN_S:
                self._last_wakeup_mono = now_mono
                with self._stats_lock:
                    self._s2_wakeups_requested += 1

            memory_note = {
                "kind": "backend_change",
                "producer": "backend_change_curator",
                "win_id": win_id,
                "change_kind": kind,
                "severity": severity,
                "summary": summary,
                "signage_text": signage_text,
                "sim_time_s": onset_sim_s,
                "t_start_s": t_start_s,
                "t_end_s": t_end_s,
                "sampled_frames": sampled_frames,
                "floor_id": floor_id,
                "robot_xyz": (list(pose_xyz) if pose_xyz is not None else None),
                "event_xyz": (list(event_xyz) if event_xyz is not None else None),
                "evidence_ref": strip_path_str,
                "roi_evidence_ref": roi_ref,
                "confidence": finding["confidence"],
                "request_safety_hold": hold_flag,
            }
            if self._on_finding is not None:
                self._on_finding(
                    {
                        "event_record": event_record,
                        "dispatch_record": dispatch_record,
                        "memory_note": memory_note,
                    }
                )

    def query_episodic_memory(self, query: str = "", top_k: int = 5) -> list[dict[str, Any]]:
        """按文本关键词检索最近 24 条非 `none` 过去片段摘要（含日常行人片段）。"""
        q_low = str(query or "").strip().lower()
        tokens = [tok for tok in q_low.split() if len(tok) >= 2]
        with self._curation_lock:
            items = list(reversed(self._episodic_timeline))
        matches: list[dict[str, Any]] = []
        for item in items:
            hay = (
                f"{item.get('change_kind', '')} {item.get('summary', '')} "
                f"{item.get('signage_text', '')} {item.get('floor_id', '')}"
            ).lower()
            if not q_low or q_low in hay or any(tok in hay for tok in tokens):
                matches.append(dict(item))
                if len(matches) >= max(1, int(top_k)):
                    break
        return matches

    def flush_and_close(self, timeout_s: float = 15.0) -> dict[str, Any]:
        """停止后台轮询，排空尾窗与在途异步研判请求并返回汇总统计。"""
        deadline = time.monotonic() + max(0.5, float(timeout_s))
        self._stop_event.set()
        with self._state_lock:
            poll_thread = self._poll_thread
            already_closed = self._closed
            self._closed = True
        if poll_thread is not None and poll_thread.is_alive():
            poll_thread.join(timeout=max(0.1, deadline - time.monotonic()))
        elif not already_closed:
            # 兼容未调用 start() 而直接调用 _scan_once() 的离线测试场景。
            self._scan_once(include_partial_tail=True)
            self._flush_open_window()

        with self._state_lock:
            futures = list(self._futures)
            executor = self._executor
        if futures:
            rem = max(0.0, deadline - time.monotonic())
            _done, not_done = concurrent.futures.wait(futures, timeout=rem)
            if not_done:
                with self._stats_lock:
                    self._analyses_timeouts += len(not_done)
                for fut in not_done:
                    fut.cancel()
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
            with self._state_lock:
                self._executor = None
        if self._config is not None and hasattr(self._transport, "close"):
            try:
                self._transport.close()
            except Exception:
                pass
        return self.stats()

    def stats(self) -> dict[str, Any]:
        """导出可 JSON 序列化的后台策展统计指标。"""
        with self._stats_lock:
            return {
                "frames_scanned": self._frames_scanned,
                "gt_frames_skipped": self._gt_frames_skipped,
                "hints_received": self._hints_received,
                "windows_triggered": self._windows_triggered,
                "strips_rendered": self._strips_rendered,
                "roi_strips_rendered": self._roi_strips_rendered,
                "episodic_digests_written": self._episodic_digests_written,
                "s2_wakeups_requested": self._s2_wakeups_requested,
                "source_cadence": self._source_cadence,
                "analyses_completed": self._analyses_completed,
                "analyses_errors": self._analyses_errors,
                "analyses_timeouts": self._analyses_timeouts,
                "events_written": self._events_written,
                "dispatches_written": self._dispatches_written,
                "dispatches_deduped": self._dispatches_deduped,
                "change_kind_counts": dict(self._change_kind_counts),
            }


def drain_backend_memory_notes_helper(runner: Any, *, floor_id: str) -> list[dict[str, Any]]:
    """在主线程将新增后台策展发现写入 `runner.memory` 并返回近期笔记供 S2 消费。"""
    with runner._curation_lock:
        new_notes = runner._backend_memory_notes[runner._ingested_backend_note_count :]
        runner._ingested_backend_note_count = len(runner._backend_memory_notes)
        recent = list(runner._backend_memory_notes[-3:])
    resolved_room = floor_id if floor_id in runner.memory.graph.rooms else None
    for note in new_notes:
        xyz = note.get("robot_xyz")
        if not isinstance(xyz, list) or len(xyz) < 3:
            continue
        kf_id = f"kf_bc_{note.get('win_id', 0)}"
        if kf_id not in runner.memory.graph.keyframe_poses:
            runner.memory.graph.add_keyframe(
                kf_id,
                runner._pose_matrix(xyz, 0.0),
                rgb_path=note.get("evidence_ref"),
            )
        runner.memory.add_or_fuse_object(
            str(note.get("change_kind") or "backend_change"),
            kf_id,
            (0.0, 0.0, 0.0),
            confidence=float(note.get("confidence", 0.7) or 0.7),
            producer="backend_change_curator",
            room_id=resolved_room,
            description=str(note.get("summary") or "")[:120],
            spatial_context=str(note.get("signage_text") or "")[:64],
        )
    return recent


def reset_subgoal_anchor_helper(
    runner: Any,
    *,
    s2_epoch: int | None = None,
    dispatch_rgb: str | Path | None = None,
    robot_xyz: Sequence[float] | None = None,
    yaw_rad: float | None = None,
    sim_s: float | None = None,
) -> None:
    """清空 S1 锚点状态并记录 S2 子目标下发瞬间的代际与观测快照。"""
    runner._subgoal_anchor_image = None
    runner._subgoal_anchor_epoch = 0
    runner._subgoal_start_meta = {}
    runner._subgoal_start_mono = None
    runner._subgoal_start_xyz = None
    runner._s2_subgoal_epoch = int(s2_epoch) if s2_epoch is not None else None
    if dispatch_rgb is not None or robot_xyz is not None:
        xyz = [float(v) for v in robot_xyz[:3]] if robot_xyz and len(robot_xyz) >= 3 else None
        runner._subgoal_dispatch_snapshot = {
            "rgb_path": str(dispatch_rgb) if dispatch_rgb else None,
            "xyz": xyz,
            "yaw_rad": float(yaw_rad) if yaw_rad is not None else 0.0,
            "sim_s": float(sim_s) if sim_s is not None else 0.0,
        }
    else:
        runner._subgoal_dispatch_snapshot = None


def freeze_subgoal_anchor_helper(
    runner: Any,
    tail_image: Path,
    *,
    sim_s: float,
    robot_xyz: list[float] | tuple[float, ...],
    yaw_rad: float,
    render_anchor_fn: Callable[[Path, Sequence[float] | None, float, Path], bool] | None = None,
) -> None:
    """按 S2 子目标代际原子冻结 `anchor_ep_*.jpg`（抢占不覆盖，优先渲染下发瞬间 RGB）。"""
    s2_ep = getattr(runner, "_s2_subgoal_epoch", None)
    target_epoch = int(s2_ep) if s2_ep is not None else int(runner._action_epoch)
    if (
        runner._subgoal_anchor_image is not None
        and runner._subgoal_anchor_epoch == target_epoch
        and runner._subgoal_anchor_image.is_file()
    ):
        return
    snap = getattr(runner, "_subgoal_dispatch_snapshot", None)
    use_snap = isinstance(snap, Mapping)
    anchor_path = runner.frames_dir / f"anchor_ep_{target_epoch:04d}.jpg"
    tmp_path = anchor_path.with_name(f".{anchor_path.stem}.tmp.{anchor_path.suffix.lstrip('.')}")
    rendered_from_dispatch = False
    try:
        anchor_path.parent.mkdir(parents=True, exist_ok=True)
        snap_rgb = snap.get("rgb_path") if use_snap else None
        if render_anchor_fn is not None and isinstance(snap_rgb, str) and snap_rgb and Path(snap_rgb).is_file():
            try:
                rendered_from_dispatch = bool(
                    render_anchor_fn(
                        Path(snap_rgb),
                        snap.get("xyz"),
                        float(snap.get("yaw_rad", yaw_rad)),
                        tmp_path,
                    )
                ) and tmp_path.is_file()
            except Exception:
                rendered_from_dispatch = False
        if not rendered_from_dispatch:
            shutil.copyfile(tail_image, tmp_path)
        tmp_path.replace(anchor_path)
    except OSError:
        return
    eff_xyz = (
        [float(v) for v in snap["xyz"][:3]]
        if (use_snap and isinstance(snap.get("xyz"), (list, tuple)) and len(snap["xyz"]) >= 3)
        else [float(v) for v in robot_xyz[:3]]
    )
    eff_sim_s = float(snap.get("sim_s", sim_s)) if use_snap else float(sim_s)
    eff_yaw_rad = float(snap.get("yaw_rad", yaw_rad)) if use_snap else float(yaw_rad)
    runner._subgoal_anchor_image = anchor_path
    runner._subgoal_anchor_epoch = target_epoch
    runner._subgoal_start_mono = time.monotonic()
    runner._subgoal_start_xyz = eff_xyz
    runner._subgoal_start_meta = {
        "epoch": target_epoch,
        "sim_s": round(eff_sim_s, 2),
        "xyz_m": [round(float(v), 2) for v in eff_xyz],
        "yaw_deg": round(math.degrees(eff_yaw_rad), 1),
        "robot_state": runner._current_robot_state,
        **({"source": "s2_dispatch"} if use_snap else {}),
    }


def ingest_planner_observations_helper(
    runner: Any,
    step: int,
    robot_xyz: list[float] | tuple[float, ...],
    yaw_rad: float,
    rgb_path: str | Path | None,
    decision: Any,
    *,
    floor_id: str,
) -> None:
    """将慢脑输出的观察物体与关键帧写入 `HierarchicalMemoryStore`，填充 L0-L3 记忆。"""
    obs_objs = getattr(decision, "observed_objects", ()) or ()
    if not obs_objs:
        return
    kf_id = f"kf_p5_{step}"
    if kf_id not in runner.memory.graph.keyframe_poses:
        runner.memory.graph.add_keyframe(
            kf_id,
            runner._pose_matrix(robot_xyz, yaw_rad),
            rgb_path=(str(rgb_path) if rgb_path else None),
        )
    for obj in list(obs_objs)[:6]:
        if not isinstance(obj, dict):
            continue
        label = str(obj.get("label") or "").strip()
        if not label:
            continue
        dist_raw = obj.get("dist_m", 2.0)
        bear_raw = obj.get("bearing_deg", 0.0)
        try:
            dist_m = max(0.3, min(12.0, float(dist_raw)))
            bearing_rad = math.radians(float(bear_raw))
        except (TypeError, ValueError):
            continue
        local_xyz = (dist_m * math.cos(bearing_rad), dist_m * math.sin(bearing_rad), 0.0)
        resolved_room_id = floor_id if floor_id in runner.memory.graph.rooms else None
        runner.memory.add_or_fuse_object(
            label,
            kf_id,
            local_xyz,
            confidence=float(obj.get("confidence", 0.6) or 0.6),
            producer="opencode_vlm",
            room_id=resolved_room_id,
            description=str(obj.get("desc") or "")[:120],
            spatial_context=str(obj.get("on") or "")[:64],
        )


def execute_memory_recall_helper(runner: Any, query: str) -> tuple[dict[str, Any], list[str]]:
    """执行真实 `query_memory`：检索 `AnchorIndex`、已记忆物体及过去片段记忆并附带证据图。"""
    q = str(query or "").strip()
    anchor_hits = runner.anchor_index.query_anchors(text_query=q or None, top_k=5)
    q_low = q.lower()
    q_tokens = [tok for tok in q_low.split() if len(tok) >= 2]
    obj_hits: list[dict[str, Any]] = []
    kf_paths: list[str] = []
    meta_map = getattr(runner.memory, "object_meta", None) or {}
    for obj in runner.memory.graph.objects.values():
        meta = meta_map.get(obj.object_id)
        desc = str(getattr(meta, "description", "") or "")
        sctx = str(getattr(meta, "spatial_context", "") or "")
        text = f"{obj.label} {desc} {sctx}".lower()
        if not q_low or q_low in text or obj.label.lower() in q_low:
            obj_hits.append(
                {
                    "id": obj.object_id,
                    "label": obj.label,
                    "xyz": [round(float(v), 2) for v in obj.world_center_xyz],
                    "desc": desc,
                    "room": obj.room_id,
                }
            )
            kf_p = runner.memory.graph.keyframe_rgb_paths.get(obj.anchor_keyframe_id)
            if kf_p and kf_p not in kf_paths and Path(kf_p).is_file():
                kf_paths.append(kf_p)
    for h in anchor_hits:
        kf_p = runner.memory.graph.keyframe_rgb_paths.get(h.anchor.best_keyframe_id)
        if kf_p and kf_p not in kf_paths and Path(kf_p).is_file():
            kf_paths.append(kf_p)

    episodic_events: list[dict[str, Any]] = []
    seen_ep_keys: set[tuple[Any, ...]] = set()
    curator = getattr(runner, "backend_curator", None)
    query_ep_fn = getattr(curator, "query_episodic_memory", None)
    if callable(query_ep_fn):
        for item in query_ep_fn(q, top_k=5):
            if not isinstance(item, Mapping):
                continue
            ev_dict = dict(item)
            key = (ev_dict.get("evidence_ref") or "", ev_dict.get("change_kind") or "", ev_dict.get("summary") or "")
            if key not in seen_ep_keys:
                seen_ep_keys.add(key)
                episodic_events.append(ev_dict)
    ledger = getattr(runner, "curation_ledger", None)
    if ledger is not None and hasattr(ledger, "query_events"):
        for ev in ledger.query_events(max_results=30).get("events", []):
            if not isinstance(ev, Mapping):
                continue
            hay = (
                f"{ev.get('event_type', '')} {ev.get('summary', '')} "
                f"{ev.get('track_id', '')} {ev.get('floor_id', '')} {ev.get('room_id', '')}"
            ).lower()
            if not q_low or q_low in hay or any(tok in hay for tok in q_tokens):
                ev_dict = dict(ev)
                key = (ev_dict.get("evidence_ref") or "", ev_dict.get("event_type") or "", ev_dict.get("summary") or "")
                if key not in seen_ep_keys:
                    seen_ep_keys.add(key)
                    episodic_events.append(ev_dict)
    run_dir_raw = getattr(runner, "run_dir", None)
    if run_dir_raw is not None:
        digest_file = Path(run_dir_raw) / "backend_curation" / "episodic_digests.jsonl"
        if digest_file.is_file():
            try:
                lines = digest_file.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
            except OSError:
                lines = []
            for raw_line in reversed(lines):
                if not raw_line.strip():
                    continue
                try:
                    ev = json.loads(raw_line)
                except ValueError:
                    continue
                if not isinstance(ev, Mapping):
                    continue
                hay = (
                    f"{ev.get('change_kind', '')} {ev.get('summary', '')} "
                    f"{ev.get('signage_text', '')} {ev.get('benign_activity', '')} {ev.get('floor_id', '')}"
                ).lower()
                if not q_low or q_low in hay or any(tok in hay for tok in q_tokens):
                    key = (ev.get("evidence_ref") or "", ev.get("change_kind") or "", ev.get("summary") or "")
                    if key not in seen_ep_keys:
                        seen_ep_keys.add(key)
                        episodic_events.append(dict(ev))
    episodic_events = episodic_events[:5]
    for ev in episodic_events:
        for ref_key in ("evidence_ref", "roi_evidence_ref"):
            ref_path = ev.get(ref_key)
            if isinstance(ref_path, str) and ref_path and ref_path not in kf_paths and Path(ref_path).is_file():
                kf_paths.append(ref_path)

    recall = {
        "query": q,
        "anchors": [
            {
                "id": h.anchor.anchor_id,
                "kind": h.anchor.anchor_kind,
                "floor": h.anchor.floor_id,
                "text": h.anchor.ocr_text,
                "xyz": [round(v, 2) for v in h.anchor.world_center_xyz],
            }
            for h in anchor_hits[:5]
        ],
        "objects": obj_hits[:5],
        "episodic_events": episodic_events,
    }
    return recall, kf_paths[:3]


__all__ = [
    "BackendChangeCurator",
    "VALID_CHANGE_KINDS",
    "compute_episode_motion_roi",
    "compute_patch_change_metrics",
    "drain_backend_memory_notes_helper",
    "execute_memory_recall_helper",
    "freeze_subgoal_anchor_helper",
    "ingest_planner_observations_helper",
    "load_gray_thumbnail",
    "parse_curator_finding",
    "render_change_strip",
    "render_roi_zoom_strip",
    "reset_subgoal_anchor_helper",
    "resolve_latest_live_rgb",
]
