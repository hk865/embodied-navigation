"""街区具身巡查统一配置模型、多层合并加载与运行期冻结落盘。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from embodied_navigation.project import project_root

DEFAULT_STREET_PATROL_CONFIG_RELPATH = "configs/agent/street_patrol.json"


@dataclass(frozen=True)
class MotionConfig:
    """运动节拍与航点超时参数。"""

    speed_mps: float = 0.50
    max_steps: int = 16
    step_timeout_s: float = 120.0
    progress_min_disp_m: float = 0.60
    short_hop_ttl_s: float = 13.5
    yaw_scan_ttl_s: float = 45.0
    yaw_scan_retry_ttl_s: float = 40.0
    pose_wait_timeout_s: float = 55.0
    stop_margin_s: float = 12.0
    route_yaw_rate_rps: float = 0.50
    route_lateral_mps: float = 0.12
    route_smooth_turn_max_error_deg: float = 60.0
    route_yaw_kp: float = 1.0
    route_lookahead_m: float = 0.55


@dataclass(frozen=True)
class FastBrainConfig:
    """Layer 1 异步快脑调度、抢占与关键帧采样参数。"""

    hz: float = 2.5
    max_hedges: int = 2
    stagger_ms: float = 100.0
    timeout_s: float = 8.0
    max_tokens: int = 128
    temperature: float = 0.1
    preemption_cooldown_s: float = 4.5
    preemption_min_hits: int = 2
    max_subgoal_preempt_resumes: int = 4
    nearby_track_dist_m: float = 2.4
    nearby_track_max_bearing_deg: float = 100.0
    keyframe_baseline_dist_m: float = 3.2
    keyframe_baseline_yaw_deg: float = 60.0
    max_keyframes: int = 4
    anomaly_wakeup_dedup_m: float = 3.0
    anomaly_wakeup_cooldown_s: float = 15.0


@dataclass(frozen=True)
class SlowBrainConfig:
    """Layer 2 慢脑规划会话与前沿排序参数。"""

    timeout_s: float = 15.0
    max_tokens: int = 560
    temperature: float = 0.1
    compaction_threshold_tokens: int = 96000
    inline_step_ocr: bool = False
    forward_heading_bonus: float = 1.0


@dataclass(frozen=True)
class PerceptionCuratorConfig:
    """感知栅格清洗、后台策展冷却与卡滞探测参数。"""

    curator_cooldown_s: float = 6.0
    scrub_recent_window_s: float = 1.8
    scrub_max_radius_m: float = 6.0
    near_blind_radius_m: float = 1.65
    stuck_watch_s: float = 3.5
    stuck_escalate_s: float = 6.5


@dataclass(frozen=True)
class SimulationAdapterConfig:
    """对接原生仿真启动器时的默认适配器覆盖项。"""

    operator_resolution_m: float | None = None
    lio_threads: int | None = None
    imu_profile_relpath: str | None = None


@dataclass(frozen=True)
class StreetPatrolConfig:
    """街区具身巡查运行期完整冻结配置。"""

    motion: MotionConfig
    fast_brain: FastBrainConfig
    slow_brain: SlowBrainConfig
    perception_and_curator: PerceptionCuratorConfig
    simulation: SimulationAdapterConfig
    target_travel_m: float | None = None
    source_config_relpath: str = DEFAULT_STREET_PATROL_CONFIG_RELPATH
    living_profile: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """序列化为可落盘冻结的纯 JSON 字典。"""
        return {
            "schema_version": 1,
            "source_config_relpath": self.source_config_relpath,
            "living_profile": self.living_profile,
            "target_travel_m": self.target_travel_m,
            "motion": asdict(self.motion),
            "fast_brain": asdict(self.fast_brain),
            "slow_brain": asdict(self.slow_brain),
            "perception_and_curator": asdict(self.perception_and_curator),
            "simulation": asdict(self.simulation),
        }


def _deep_merge(base: dict[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    """递归合并字典，忽略值为 None 的覆盖项（不原地修改输入）。"""
    out = dict(base)
    for key, value in patch.items():
        if value is None:
            continue
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = dict(value) if isinstance(value, Mapping) else value
    return out


def _as_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是有限数字")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} 必须是有限数字")
    return val


def _as_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} 必须是整数")
    return int(value)


def _as_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} 必须是布尔值")
    return value


def _validate_and_build(
    merged: Mapping[str, Any],
    *,
    source_config_relpath: str,
    living_profile: str | None,
) -> StreetPatrolConfig:
    """将合并后的原始字典校验并构建为强类型冻结配置。"""
    m_raw = merged.get("motion") or {}
    f_raw = merged.get("fast_brain") or {}
    s_raw = merged.get("slow_brain") or {}
    p_raw = merged.get("perception_and_curator") or {}
    sim_raw = merged.get("simulation") or {}

    motion = MotionConfig(
        speed_mps=_as_float("motion.speed_mps", m_raw.get("speed_mps", 0.50)),
        max_steps=_as_int("motion.max_steps", m_raw.get("max_steps", 16)),
        step_timeout_s=_as_float("motion.step_timeout_s", m_raw.get("step_timeout_s", 120.0)),
        progress_min_disp_m=_as_float("motion.progress_min_disp_m", m_raw.get("progress_min_disp_m", 0.60)),
        short_hop_ttl_s=_as_float("motion.short_hop_ttl_s", m_raw.get("short_hop_ttl_s", 13.5)),
        yaw_scan_ttl_s=_as_float("motion.yaw_scan_ttl_s", m_raw.get("yaw_scan_ttl_s", 45.0)),
        yaw_scan_retry_ttl_s=_as_float("motion.yaw_scan_retry_ttl_s", m_raw.get("yaw_scan_retry_ttl_s", 40.0)),
        pose_wait_timeout_s=_as_float("motion.pose_wait_timeout_s", m_raw.get("pose_wait_timeout_s", 55.0)),
        stop_margin_s=_as_float("motion.stop_margin_s", m_raw.get("stop_margin_s", 12.0)),
        route_yaw_rate_rps=_as_float("motion.route_yaw_rate_rps", m_raw.get("route_yaw_rate_rps", 0.50)),
        route_lateral_mps=_as_float("motion.route_lateral_mps", m_raw.get("route_lateral_mps", 0.12)),
        route_smooth_turn_max_error_deg=_as_float(
            "motion.route_smooth_turn_max_error_deg",
            m_raw.get("route_smooth_turn_max_error_deg", 60.0),
        ),
        route_yaw_kp=_as_float("motion.route_yaw_kp", m_raw.get("route_yaw_kp", 1.0)),
        route_lookahead_m=_as_float("motion.route_lookahead_m", m_raw.get("route_lookahead_m", 0.55)),
    )
    if not (0.0 < motion.speed_mps <= 1.0):
        raise ValueError("motion.speed_mps 必须在 (0, 1.0] 范围内")
    if motion.max_steps < 1:
        raise ValueError("motion.max_steps 必须 >= 1")
    if motion.step_timeout_s <= 0.0:
        raise ValueError("motion.step_timeout_s 必须 > 0")
    if motion.progress_min_disp_m < 0.0:
        raise ValueError("motion.progress_min_disp_m 必须 >= 0")
    if motion.short_hop_ttl_s < 2.0:
        raise ValueError("motion.short_hop_ttl_s 必须 >= 2.0")
    if motion.yaw_scan_ttl_s <= 0.0 or motion.yaw_scan_retry_ttl_s <= 0.0:
        raise ValueError("motion.yaw_scan_ttl_s 与 yaw_scan_retry_ttl_s 必须 > 0")
    if motion.pose_wait_timeout_s <= 0.0:
        raise ValueError("motion.pose_wait_timeout_s 必须 > 0")
    if not (0.0 <= motion.stop_margin_s <= 60.0):
        raise ValueError("motion.stop_margin_s 必须在 [0.0, 60.0] 范围内")
    if not (0.0 < motion.route_yaw_rate_rps <= 0.80):
        raise ValueError("motion.route_yaw_rate_rps 必须在 (0.0, 0.80] 范围内")
    if not (0.0 < motion.route_lateral_mps <= 0.25):
        raise ValueError("motion.route_lateral_mps 必须在 (0.0, 0.25] 范围内")
    if not (5.0 <= motion.route_smooth_turn_max_error_deg <= 120.0):
        raise ValueError("motion.route_smooth_turn_max_error_deg 必须在 [5.0, 120.0] 范围内")
    if not (0.1 <= motion.route_yaw_kp <= 3.0):
        raise ValueError("motion.route_yaw_kp 必须在 [0.1, 3.0] 范围内")
    if not (0.20 <= motion.route_lookahead_m <= 1.50):
        raise ValueError("motion.route_lookahead_m 必须在 [0.20, 1.50] 范围内")

    fast = FastBrainConfig(
        hz=_as_float("fast_brain.hz", f_raw.get("hz", 2.5)),
        max_hedges=_as_int("fast_brain.max_hedges", f_raw.get("max_hedges", 2)),
        stagger_ms=_as_float("fast_brain.stagger_ms", f_raw.get("stagger_ms", 100.0)),
        timeout_s=_as_float("fast_brain.timeout_s", f_raw.get("timeout_s", 8.0)),
        max_tokens=_as_int("fast_brain.max_tokens", f_raw.get("max_tokens", 128)),
        temperature=_as_float("fast_brain.temperature", f_raw.get("temperature", 0.1)),
        preemption_cooldown_s=_as_float("fast_brain.preemption_cooldown_s", f_raw.get("preemption_cooldown_s", 4.5)),
        preemption_min_hits=_as_int("fast_brain.preemption_min_hits", f_raw.get("preemption_min_hits", 2)),
        max_subgoal_preempt_resumes=_as_int(
            "fast_brain.max_subgoal_preempt_resumes", f_raw.get("max_subgoal_preempt_resumes", 4)
        ),
        nearby_track_dist_m=_as_float("fast_brain.nearby_track_dist_m", f_raw.get("nearby_track_dist_m", 2.4)),
        nearby_track_max_bearing_deg=_as_float(
            "fast_brain.nearby_track_max_bearing_deg", f_raw.get("nearby_track_max_bearing_deg", 100.0)
        ),
        keyframe_baseline_dist_m=_as_float(
            "fast_brain.keyframe_baseline_dist_m", f_raw.get("keyframe_baseline_dist_m", 3.2)
        ),
        keyframe_baseline_yaw_deg=_as_float(
            "fast_brain.keyframe_baseline_yaw_deg", f_raw.get("keyframe_baseline_yaw_deg", 60.0)
        ),
        max_keyframes=_as_int("fast_brain.max_keyframes", f_raw.get("max_keyframes", 4)),
        anomaly_wakeup_dedup_m=_as_float(
            "fast_brain.anomaly_wakeup_dedup_m", f_raw.get("anomaly_wakeup_dedup_m", 3.0)
        ),
        anomaly_wakeup_cooldown_s=_as_float(
            "fast_brain.anomaly_wakeup_cooldown_s", f_raw.get("anomaly_wakeup_cooldown_s", 15.0)
        ),
    )
    if fast.hz < 0.5:
        raise ValueError("fast_brain.hz 必须 >= 0.5")
    if fast.max_hedges < 1:
        raise ValueError("fast_brain.max_hedges 必须 >= 1")
    if fast.stagger_ms < 0.0:
        raise ValueError("fast_brain.stagger_ms 必须 >= 0")
    if fast.timeout_s <= 0.0 or fast.max_tokens < 16:
        raise ValueError("fast_brain.timeout_s 必须 > 0 且 max_tokens >= 16")
    if fast.preemption_cooldown_s < 0.0 or fast.preemption_min_hits < 1:
        raise ValueError("fast_brain 抢占参数非法")
    if fast.max_subgoal_preempt_resumes < 0:
        raise ValueError("fast_brain.max_subgoal_preempt_resumes 必须 >= 0")
    if not (0.0 < fast.nearby_track_max_bearing_deg <= 180.0):
        raise ValueError("fast_brain.nearby_track_max_bearing_deg 必须在 (0, 180.0] 范围内")
    if fast.nearby_track_dist_m < 0.0 or fast.max_keyframes < 1:
        raise ValueError("fast_brain.nearby_track_dist_m 必须 >= 0 且 max_keyframes >= 1")
    if fast.anomaly_wakeup_dedup_m < 0.0 or fast.anomaly_wakeup_cooldown_s < 0.0:
        raise ValueError("fast_brain.anomaly_wakeup_dedup_m 与 anomaly_wakeup_cooldown_s 必须 >= 0")

    slow = SlowBrainConfig(
        timeout_s=_as_float("slow_brain.timeout_s", s_raw.get("timeout_s", 15.0)),
        max_tokens=_as_int("slow_brain.max_tokens", s_raw.get("max_tokens", 560)),
        temperature=_as_float("slow_brain.temperature", s_raw.get("temperature", 0.1)),
        compaction_threshold_tokens=_as_int(
            "slow_brain.compaction_threshold_tokens", s_raw.get("compaction_threshold_tokens", 96000)
        ),
        inline_step_ocr=_as_bool("slow_brain.inline_step_ocr", s_raw.get("inline_step_ocr", False)),
        forward_heading_bonus=_as_float("slow_brain.forward_heading_bonus", s_raw.get("forward_heading_bonus", 1.0)),
    )
    if slow.timeout_s <= 0.0 or slow.max_tokens < 64:
        raise ValueError("slow_brain.timeout_s 必须 > 0 且 max_tokens >= 64")
    if slow.compaction_threshold_tokens < 1000:
        raise ValueError("slow_brain.compaction_threshold_tokens 必须 >= 1000")
    if slow.forward_heading_bonus < 0.0:
        raise ValueError("slow_brain.forward_heading_bonus 必须 >= 0")

    perc = PerceptionCuratorConfig(
        curator_cooldown_s=_as_float("perception_and_curator.curator_cooldown_s", p_raw.get("curator_cooldown_s", 6.0)),
        scrub_recent_window_s=_as_float(
            "perception_and_curator.scrub_recent_window_s", p_raw.get("scrub_recent_window_s", 1.8)
        ),
        scrub_max_radius_m=_as_float("perception_and_curator.scrub_max_radius_m", p_raw.get("scrub_max_radius_m", 6.0)),
        near_blind_radius_m=_as_float(
            "perception_and_curator.near_blind_radius_m", p_raw.get("near_blind_radius_m", 1.65)
        ),
        stuck_watch_s=_as_float("perception_and_curator.stuck_watch_s", p_raw.get("stuck_watch_s", 3.5)),
        stuck_escalate_s=_as_float("perception_and_curator.stuck_escalate_s", p_raw.get("stuck_escalate_s", 6.5)),
    )
    if perc.curator_cooldown_s < 0.0 or perc.scrub_recent_window_s < 0.2:
        raise ValueError("perception_and_curator 冷却或时间窗非法")
    if perc.scrub_max_radius_m <= 0.0 or perc.near_blind_radius_m < 0.0:
        raise ValueError("perception_and_curator 半径参数非法")
    if perc.stuck_watch_s <= 0.0 or perc.stuck_escalate_s < perc.stuck_watch_s:
        raise ValueError("stuck_escalate_s 必须 >= stuck_watch_s > 0")

    op_res_raw = sim_raw.get("operator_resolution_m")
    op_res = None if op_res_raw is None else _as_float("simulation.operator_resolution_m", op_res_raw)
    if op_res is not None and not (0.02 <= op_res <= 0.5):
        raise ValueError("simulation.operator_resolution_m 必须在 [0.02, 0.5] 范围内")
    lio_threads_raw = sim_raw.get("lio_threads")
    lio_threads = None if lio_threads_raw is None else _as_int("simulation.lio_threads", lio_threads_raw)
    if lio_threads is not None and lio_threads <= 0:
        raise ValueError("simulation.lio_threads 必须为正整数")
    imu_rel_raw = sim_raw.get("imu_profile_relpath")
    imu_rel = None if imu_rel_raw is None else str(imu_rel_raw)

    target_raw = merged.get("target_travel_m")
    target_travel_m = None if target_raw is None else _as_float("target_travel_m", target_raw)
    if target_travel_m is not None and target_travel_m <= 0.0:
        raise ValueError("target_travel_m 必须 > 0")

    return StreetPatrolConfig(
        motion=motion,
        fast_brain=fast,
        slow_brain=slow,
        perception_and_curator=perc,
        simulation=SimulationAdapterConfig(
            operator_resolution_m=op_res,
            lio_threads=lio_threads,
            imu_profile_relpath=imu_rel,
        ),
        target_travel_m=target_travel_m,
        source_config_relpath=source_config_relpath,
        living_profile=living_profile,
    )


def load_street_patrol_config(
    *,
    living: str | None = None,
    overlay_path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    base_config_path: str | Path | None = None,
) -> StreetPatrolConfig:
    """按 `基础配置 -> living 默认/场景档 -> overlay -> 显式覆盖` 四级合并并校验。"""
    base_path = (
        Path(base_config_path)
        if base_config_path is not None
        else project_root() / DEFAULT_STREET_PATROL_CONFIG_RELPATH
    )
    raw = load_json(base_path)
    if not isinstance(raw, dict):
        raise ValueError(f"巡查配置根节点必须是 JSON 对象: {base_path}")

    merged: dict[str, Any] = {
        k: (dict(v) if isinstance(v, Mapping) else v)
        for k, v in raw.items()
        if k not in ("living_defaults", "living_profiles")
    }
    if living:
        living_defaults = raw.get("living_defaults")
        if isinstance(living_defaults, Mapping):
            merged = _deep_merge(merged, living_defaults)
        living_profiles = raw.get("living_profiles")
        if isinstance(living_profiles, Mapping) and isinstance(living_profiles.get(living), Mapping):
            merged = _deep_merge(merged, living_profiles[living])

    if overlay_path is not None:
        overlay = load_json(Path(overlay_path))
        if not isinstance(overlay, Mapping):
            raise ValueError(f"overlay 配置必须是 JSON 对象: {overlay_path}")
        merged = _deep_merge(merged, overlay)

    if overrides:
        merged = _deep_merge(merged, overrides)

    rel_src = DEFAULT_STREET_PATROL_CONFIG_RELPATH if base_config_path is None else str(base_path.name)
    return _validate_and_build(
        merged,
        source_config_relpath=rel_src,
        living_profile=living,
    )


def freeze_street_patrol_config(cfg: StreetPatrolConfig, dst_path: str | Path) -> Path:
    """将最终生效配置原子冻结写入指定运行目录文件。"""
    path = Path(dst_path)
    atomic_write_json(path, cfg.to_dict())
    return path


__all__ = [
    "DEFAULT_STREET_PATROL_CONFIG_RELPATH",
    "FastBrainConfig",
    "MotionConfig",
    "PerceptionCuratorConfig",
    "SimulationAdapterConfig",
    "SlowBrainConfig",
    "StreetPatrolConfig",
    "freeze_street_patrol_config",
    "load_street_patrol_config",
]
