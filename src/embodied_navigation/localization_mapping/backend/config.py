"""后端的扫描、回环、重定位与图优化配置。"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from functools import cached_property
from numbers import Real
from pathlib import Path
import numpy as np

from ...common.runtime_io import load_json
from .scan_context import ScanContextConfig
from .static_landmarks import StaticLandmarkConfig
from .submaps import SubmapConfig
from .surfaces import SurfaceConfig
from .visual_retrieval import VisualRetrievalConfig


@dataclass
class PlanarOptimizationConfig:
    enabled: bool = False
    voxel_m: float = 1.0
    min_frame_pts: int = 8
    plane_ratio_max: float = 0.08
    plane_thickness_max_m: float = 0.08
    min_normal_cos: float = 0.85
    max_offset_m: float = 0.15
    max_frames_per_cluster: int = 20
    sigma_m: float = 0.03
    outer_rounds: int = 2
    iterations: int = 8
    window_size: int = 0
    every: int = 0
    global_every: int = 0
    online_iterations: int = 6


@dataclass
class StationaryDetectionConfig:
    enabled: bool = False
    max_odom_xy_m: float = 0.06
    max_median_dist_m: float = 0.08
    inlier_dist_m: float = 0.18
    min_fitness: float = 0.85
    max_measured_shift_m: float = 0.035
    full_stop_rot_rad: float = 0.026
    sigma_m: float = 0.015
    sigma_rad: float = 0.005
    skip_loop_search: bool = True


class _GroupedOption:
    """将旧的扁平构造参数及读写操作转发到唯一持有该值的配置对象。"""
    def __init__(self, group, group_type, name):
        self.group = group
        self.name = name
        self.default = getattr(group_type, name)

    def __get__(self, instance, owner=None):
        if instance is None:
            return self.default
        return getattr(getattr(instance, self.group), self.name)

    def __set__(self, instance, value):
        setattr(getattr(instance, self.group), self.name, value)


@dataclass(frozen=True)
class AdaptiveGeometryConfig:
    """扫描选点预算、测距误差与同一米制坐标的最低方向信息。"""

    scale_l0_m: float = 2.0
    epsilon_d: float = 100.0
    residual_budget: int = 64
    range_sigma_m: float = 0.03
    max_association_m: float = 0.15
    health_lifetime_ns: int = 500_000_000
    auxiliary_cost_s: float = 0.003

    def __post_init__(self):
        if self.scale_l0_m != 2. or min(self.epsilon_d, self.range_sigma_m, self.max_association_m,
                                        self.health_lifetime_ns, self.auxiliary_cost_s) <= 0 or self.residual_budget <= 0:
            raise ValueError("invalid adaptive geometry configuration")


@dataclass
class BackendConfig:
    adaptive_geometry: AdaptiveGeometryConfig = field(default_factory=AdaptiveGeometryConfig)
    scan_context: ScanContextConfig = field(default_factory=ScanContextConfig)
    map_voxel_m: float = 0.2  # 关键帧点云和子图的存储体素尺寸
    icp_voxel_m: float = 0.25
    coarse_correspondence_m: float = 2.5
    fine_correspondence_m: float = 0.6
    icp_iterations: int = 30
    min_fitness: float = 0.7
    max_rmse_m: float = 0.1
    submap_radius_m: float = 15.0
    loop_submap_neighbors: int = 5
    max_scan_context_distance: float = 0.6
    scan_context_prefilter: int = 10
    icp_candidates: int = 3
    exclude_recent: int = 10
    min_loop_gap_s: float = 20.0
    # 机体处的回环一致性预算随里程线性增长。
    loop_budget_translation_m: float = 0.5
    loop_budget_translation_per_m: float = 0.05
    loop_budget_rotation_rad: float = 0.2
    loop_budget_rotation_per_m: float = 0.01
    odometry_sigma_m: float = 0.2
    odometry_sigma_rad: float = 0.02
    loop_sigma_m: float = 0.05
    loop_sigma_rad: float = 0.01
    cauchy_scale: float = 10.0
    optimize_iterations: int = 20
    relocalize_every: int = 1
    lost_after: int = 3
    confirmations: int = 2
    window_s: float = 10.0
    agree_translation_m: float = 0.15
    agree_rotation_rad: float = 0.05
    # 回环允许校正累计漂移；重定位的大跳变须先进入丢失状态再全局搜索。

    loop_max_jump_translation_m: float = 3.0
    loop_max_jump_rotation_rad: float = 0.6
    max_jump_translation_m: float = 1.0
    max_jump_rotation_rad: float = 0.35
    # 按轴标准差保持原位置参数顺序，空值沿用各向同性配置。

    odometry_sigma_z_m: float | None = None
    odometry_sigma_yaw_rad: float | None = None
    loop_sigma_z_m: float | None = None
    loop_sigma_yaw_rad: float | None = None
    # 默认关闭稳定化策略。
    min_loop_travel_m: float = 0.0
    min_loop_spacing_m: float = 0.0
    min_loop_interval_s: float = 0.0
    icp_gravity_sigma_rad: float | None = None
    graph_gravity_sigma_rad: float | None = None
    graph_gravity_robust: bool = True
    max_loop_tilt_rad: float | None = None
    zupt_enabled: bool = _GroupedOption("stationary", StationaryDetectionConfig, "enabled")
    zupt_max_odom_xy_m: float = _GroupedOption("stationary", StationaryDetectionConfig, "max_odom_xy_m")
    zupt_max_median_dist_m: float = _GroupedOption("stationary", StationaryDetectionConfig, "max_median_dist_m")
    zupt_inlier_dist_m: float = _GroupedOption("stationary", StationaryDetectionConfig, "inlier_dist_m")
    zupt_min_fitness: float = _GroupedOption("stationary", StationaryDetectionConfig, "min_fitness")
    zupt_max_measured_shift_m: float = _GroupedOption("stationary", StationaryDetectionConfig, "max_measured_shift_m")
    zupt_full_stop_rot_rad: float = _GroupedOption("stationary", StationaryDetectionConfig, "full_stop_rot_rad")
    zupt_sigma_m: float = _GroupedOption("stationary", StationaryDetectionConfig, "sigma_m")
    zupt_sigma_rad: float = _GroupedOption("stationary", StationaryDetectionConfig, "sigma_rad")
    zupt_skip_loop_search: bool = _GroupedOption("stationary", StationaryDetectionConfig, "skip_loop_search")
    # 共面地面调平、地面法向重力约束与退化方向加权。
    floor_plane_enabled: bool = False
    floor_plane_max_tilt_deg: float = 14.0
    floor_plane_max_step_dz_m: float = 0.06
    floor_normal_gravity_enabled: bool = False
    floor_normal_graph_sigma_rad: float | None = None
    floor_gravity_world_calibration: bool = False
    gravity_optimize_every: int = 0
    fine_icp_voxel_m: float | None = None
    xicp_enabled: bool = False
    xicp_min_scale: float = 0.15
    xicp_cond_floor: float = 1e-3
    # 用相邻实测扫描修复里程计边。
    odometry_robust: bool = False
    odometry_icp_repair_enabled: bool = False
    odometry_icp_repair_max_median_m: float = 0.20
    odometry_icp_repair_min_fitness: float = 0.55
    odometry_icp_repair_max_rmse_m: float = 0.12
    # 有限测量子图及表面覆盖和退化门槛。
    use_measured_submaps: bool = False
    measured_submap: SubmapConfig = field(default_factory=SubmapConfig)
    use_surface_verification: bool = False
    gravity_aligned: bool = False
    surface: SurfaceConfig = field(default_factory=SurfaceConfig)
    min_translation_observability: float | None = None
    # 视觉检索、颜色描述子与航向准入。
    use_visual_retrieval: bool = False
    use_visual_verification: bool = False
    visual_agree_translation_m: float = 0.3
    visual_agree_rotation_rad: float = 0.05
    visual_retrieval: VisualRetrievalConfig = field(default_factory=VisualRetrievalConfig)
    color_sc_enabled: bool = False
    color_sc_weight: float = 0.25
    color_sc_min_bins: int = 12
    color_sc_max_distance: float | None = None
    visual_multiview_radius: int = 0
    visual_seq_consistency: int = 1
    hybrid_heading_gate_deg: float | None = None
    reverse_icp_fitness_min: float | None = None
    reverse_icp_rmse_max: float | None = None
    # 基于有向平面点簇的束调整。
    planar_ba_enabled: bool = _GroupedOption("planar", PlanarOptimizationConfig, "enabled")
    planar_ba_voxel_m: float = _GroupedOption("planar", PlanarOptimizationConfig, "voxel_m")
    planar_ba_min_frame_pts: int = _GroupedOption("planar", PlanarOptimizationConfig, "min_frame_pts")
    planar_ba_plane_ratio_max: float = _GroupedOption("planar", PlanarOptimizationConfig, "plane_ratio_max")
    planar_ba_plane_thickness_max_m: float = _GroupedOption("planar", PlanarOptimizationConfig, "plane_thickness_max_m")
    planar_ba_min_normal_cos: float = _GroupedOption("planar", PlanarOptimizationConfig, "min_normal_cos")
    planar_ba_max_offset_m: float = _GroupedOption("planar", PlanarOptimizationConfig, "max_offset_m")
    planar_ba_max_frames_per_cluster: int = _GroupedOption("planar", PlanarOptimizationConfig, "max_frames_per_cluster")
    planar_ba_sigma_m: float = _GroupedOption("planar", PlanarOptimizationConfig, "sigma_m")
    planar_ba_outer_rounds: int = _GroupedOption("planar", PlanarOptimizationConfig, "outer_rounds")
    planar_ba_iterations: int = _GroupedOption("planar", PlanarOptimizationConfig, "iterations")
    planar_ba_window_size: int = _GroupedOption("planar", PlanarOptimizationConfig, "window_size")
    planar_ba_every: int = _GroupedOption("planar", PlanarOptimizationConfig, "every")
    planar_ba_global_every: int = _GroupedOption("planar", PlanarOptimizationConfig, "global_every")
    planar_ba_online_iterations: int = _GroupedOption("planar", PlanarOptimizationConfig, "online_iterations")
    # 可选的因果动态点过滤。
    dynamic_filter_enabled: bool = False
    dynamic_voxel_m: float = 0.15
    dynamic_surface_tolerance_m: float = 0.25
    dynamic_vertical_beam_gait_margin_deg: float = 2.5
    dynamic_azimuth_guard_deg: float = 1.5
    # 三层动态 SLAM 增强开关（默认全部关闭/0，保持既有静态 2 cm 基准零变化）：
    # Layer 2: 半静态体素驱逐阈值与非因果固定滞后回溯清洗
    dynamic_semi_static_evict_clears: int = 0
    dynamic_retroactive_prune_enabled: bool = False
    dynamic_retroactive_lag_keyframes: int = 30
    dynamic_retroactive_min_removed_points: int = 4
    # Layer 1 & Layer 3: 静态物体持久地标星座回环提议与多视角子图表面增强
    static_landmark_loop_enabled: bool = False
    static_landmark_surface_aug_enabled: bool = False
    static_landmark_max_candidates: int = 3
    static_landmark: StaticLandmarkConfig = field(default_factory=StaticLandmarkConfig)

    @cached_property
    def planar(self) -> PlanarOptimizationConfig:
        return PlanarOptimizationConfig()

    @cached_property
    def stationary(self) -> StationaryDetectionConfig:
        return StationaryDetectionConfig()

    def __post_init__(self) -> None:
        self.odometry_information()
        self.loop_information()
        if not isinstance(self.measured_submap, SubmapConfig):
            raise ValueError(
                f"measured_submap must be a SubmapConfig, got {type(self.measured_submap).__name__}"
            )
        if not isinstance(self.surface, SurfaceConfig):
            raise ValueError(f"surface must be a SurfaceConfig, got {type(self.surface).__name__}")
        if not isinstance(self.visual_retrieval, VisualRetrievalConfig):
            raise ValueError(
                f"visual_retrieval must be a VisualRetrievalConfig, got {type(self.visual_retrieval).__name__}"
            )
        if not isinstance(self.static_landmark, StaticLandmarkConfig):
            raise ValueError(
                f"static_landmark must be a StaticLandmarkConfig, got {type(self.static_landmark).__name__}"
            )
        if self.use_surface_verification and not self.gravity_aligned:
            raise ValueError("use_surface_verification requires gravity_aligned=True")
        if not self.use_visual_retrieval:
            if self.hybrid_heading_gate_deg is not None:
                raise ValueError("hybrid_heading_gate_deg requires use_visual_retrieval=True")
            if self.reverse_icp_fitness_min is not None or self.reverse_icp_rmse_max is not None:
                raise ValueError("reverse_icp_fitness_min/reverse_icp_rmse_max require use_visual_retrieval=True")

    def __setstate__(self, state):
        """恢复既有扁平配置快照，让历史字段也通过组合配置描述符赋值。"""
        for name, value in state.items():
            setattr(self, name, value)

    def odometry_information(self) -> np.ndarray:
        """从里程计标准差生成局部切空间的六维信息矩阵。"""
        sigma_z = self.odometry_sigma_m if self.odometry_sigma_z_m is None else self.odometry_sigma_z_m
        sigma_yaw = self.odometry_sigma_rad if self.odometry_sigma_yaw_rad is None else self.odometry_sigma_yaw_rad
        return anisotropic_information(self.odometry_sigma_m, sigma_z, self.odometry_sigma_rad, sigma_yaw)

    def loop_information(self) -> np.ndarray:
        """从回环标准差生成局部切空间的六维信息矩阵。"""
        sigma_z = self.loop_sigma_m if self.loop_sigma_z_m is None else self.loop_sigma_z_m
        sigma_yaw = self.loop_sigma_rad if self.loop_sigma_yaw_rad is None else self.loop_sigma_yaw_rad
        return anisotropic_information(self.loop_sigma_m, sigma_z, self.loop_sigma_rad, sigma_yaw)

    @classmethod
    def from_dict(cls, data: dict) -> BackendConfig:
        """从映射加载配置并拒绝未知键。"""
        if not isinstance(data, dict):
            raise ValueError(f"BackendConfig must be a mapping, got {type(data).__name__}")
        known = {option.name for option in fields(cls)}
        unknown = sorted(set(data) - known, key=str)
        if unknown:
            raise ValueError(f"unknown BackendConfig keys: {unknown}")
        values = dict(data)
        if "adaptive_geometry" in values:
            values["adaptive_geometry"] = _nested_config_from_dict(
                "adaptive_geometry", AdaptiveGeometryConfig, values["adaptive_geometry"])
        if "scan_context" in values:
            values["scan_context"] = _scan_context_from_dict(values["scan_context"])
        if "measured_submap" in values:
            values["measured_submap"] = _nested_config_from_dict("measured_submap", SubmapConfig, values["measured_submap"])
        if "surface" in values:
            values["surface"] = _nested_config_from_dict("surface", SurfaceConfig, values["surface"])
        if "visual_retrieval" in values:
            values["visual_retrieval"] = _nested_config_from_dict(
                "visual_retrieval", VisualRetrievalConfig, values["visual_retrieval"]
            )
        if "static_landmark" in values:
            values["static_landmark"] = _nested_config_from_dict(
                "static_landmark", StaticLandmarkConfig, values["static_landmark"]
            )
        config = cls(**values)
        config._validate()
        return config

    @classmethod
    def from_json(cls, path: Path) -> BackendConfig:
        """读取并严格校验配置文件。"""
        return cls.from_dict(load_json(path))

    def _validate(self) -> None:
        """校验方差、计数、范围与组合策略。"""
        for name in ("odometry_sigma_m", "odometry_sigma_rad", "loop_sigma_m", "loop_sigma_rad"):
            _positive(name, getattr(self, name))
        for name in ("odometry_sigma_z_m", "odometry_sigma_yaw_rad", "loop_sigma_z_m", "loop_sigma_yaw_rad"):
            value = getattr(self, name)
            if value is not None:
                _positive(name, value)
        self.odometry_information()
        self.loop_information()
        for name in (
            "map_voxel_m",
            "icp_voxel_m",
            "coarse_correspondence_m",
            "fine_correspondence_m",
            "max_rmse_m",
            "submap_radius_m",
            "max_scan_context_distance",
            "cauchy_scale",
            "window_s",
            "agree_translation_m",
            "agree_rotation_rad",
            "visual_agree_translation_m",
            "visual_agree_rotation_rad",
        ):
            _positive(name, getattr(self, name))
        if not 0.0 < _positive("min_fitness", self.min_fitness) <= 1.0:
            raise ValueError(f"min_fitness must lie in (0, 1], got {self.min_fitness!r}")
        for name in (
            "min_loop_gap_s",
            "loop_budget_translation_m",
            "loop_budget_translation_per_m",
            "loop_budget_rotation_rad",
            "loop_budget_rotation_per_m",
            "loop_max_jump_translation_m",
            "loop_max_jump_rotation_rad",
            "max_jump_translation_m",
            "max_jump_rotation_rad",
            "color_sc_weight",
        ):
            _nonnegative(name, getattr(self, name))
        for name in ("loop_submap_neighbors", "exclude_recent", "visual_multiview_radius", "gravity_optimize_every"):
            _nonnegative_int(name, getattr(self, name))
        for name in (
            "icp_iterations",
            "scan_context_prefilter",
            "icp_candidates",
            "optimize_iterations",
            "relocalize_every",
            "lost_after",
            "confirmations",
            "color_sc_min_bins",
            "visual_seq_consistency",
        ):
            _count(name, getattr(self, name))
        for name in ("min_loop_travel_m", "min_loop_spacing_m", "min_loop_interval_s", "zupt_full_stop_rot_rad"):
            _nonnegative(name, getattr(self, name))
        for name in ("icp_gravity_sigma_rad", "graph_gravity_sigma_rad", "floor_normal_graph_sigma_rad"):
            value = getattr(self, name)
            if value is not None:
                _inv_variance(name, value)
        for name in ("max_loop_tilt_rad", "fine_icp_voxel_m", "reverse_icp_rmse_max"):
            value = getattr(self, name)
            if value is not None:
                _positive(name, value)
        if self.color_sc_max_distance is not None:
            if _nonnegative("color_sc_max_distance", self.color_sc_max_distance) > 1.0:
                raise ValueError(
                    f"color_sc_max_distance must lie in [0, 1], got {self.color_sc_max_distance!r}"
                )
        if self.hybrid_heading_gate_deg is not None:
            gate = _positive("hybrid_heading_gate_deg", self.hybrid_heading_gate_deg)
            if gate > 180.0:
                raise ValueError(
                    f"hybrid_heading_gate_deg must lie in (0, 180], got {self.hybrid_heading_gate_deg!r}"
                )
        if self.reverse_icp_fitness_min is not None:
            fit = _positive("reverse_icp_fitness_min", self.reverse_icp_fitness_min)
            if fit > 1.0:
                raise ValueError(
                    f"reverse_icp_fitness_min must lie in (0, 1], got {self.reverse_icp_fitness_min!r}"
                )
        if not isinstance(getattr(self, "use_visual_retrieval", False), bool):
            raise ValueError(f"use_visual_retrieval must be a bool, got {self.use_visual_retrieval!r}")
        if not self.use_visual_retrieval:
            if self.hybrid_heading_gate_deg is not None:
                raise ValueError("hybrid_heading_gate_deg requires use_visual_retrieval=True")
            if self.reverse_icp_fitness_min is not None or self.reverse_icp_rmse_max is not None:
                raise ValueError("reverse_icp_fitness_min/reverse_icp_rmse_max require use_visual_retrieval=True")
        if self.min_translation_observability is not None:
            obs = _positive("min_translation_observability", self.min_translation_observability)
            if obs > 1.0:
                raise ValueError(
                    f"min_translation_observability must lie in (0, 1], got {self.min_translation_observability!r}"
                )
        for name in ("zupt_sigma_m", "zupt_sigma_rad"):
            _inv_variance(name, getattr(self, name))
        for name in (
            "zupt_max_odom_xy_m",
            "zupt_max_median_dist_m",
            "zupt_inlier_dist_m",
            "zupt_max_measured_shift_m",
            "floor_plane_max_step_dz_m",
            "xicp_cond_floor",
            "odometry_icp_repair_max_median_m",
            "odometry_icp_repair_max_rmse_m",
            "planar_ba_voxel_m",
            "planar_ba_plane_ratio_max",
            "planar_ba_plane_thickness_max_m",
            "planar_ba_max_offset_m",
            "planar_ba_sigma_m",
        ):
            _positive(name, getattr(self, name))
        if (
            isinstance(self.planar_ba_min_normal_cos, bool)
            or not isinstance(self.planar_ba_min_normal_cos, Real)
            or not np.isfinite(self.planar_ba_min_normal_cos)
            or not (-1.0 < float(self.planar_ba_min_normal_cos) <= 1.0)
        ):
            raise ValueError(
                f"planar_ba_min_normal_cos must lie in (-1, 1], got {self.planar_ba_min_normal_cos!r}"
            )
        if _count("planar_ba_min_frame_pts", self.planar_ba_min_frame_pts) < 3:
            raise ValueError(f"planar_ba_min_frame_pts must be >= 3, got {self.planar_ba_min_frame_pts!r}")
        if _count("planar_ba_max_frames_per_cluster", self.planar_ba_max_frames_per_cluster) < 2:
            raise ValueError(
                f"planar_ba_max_frames_per_cluster must be >= 2, got {self.planar_ba_max_frames_per_cluster!r}"
            )
        for name in ("planar_ba_outer_rounds", "planar_ba_iterations", "planar_ba_online_iterations"):
            _count(name, getattr(self, name))
        for name in ("planar_ba_window_size", "planar_ba_every", "planar_ba_global_every"):
            _nonnegative_int(name, getattr(self, name))
        if self.planar_ba_window_size == 1:
            raise ValueError("planar_ba_window_size must be 0 (disabled) or >= 2, got 1")
        if not 0.0 < _positive("odometry_icp_repair_min_fitness", self.odometry_icp_repair_min_fitness) <= 1.0:
            raise ValueError(
                f"odometry_icp_repair_min_fitness must lie in (0, 1], got {self.odometry_icp_repair_min_fitness!r}"
            )
        if not 0.0 < _positive("zupt_min_fitness", self.zupt_min_fitness) <= 1.0:
            raise ValueError(f"zupt_min_fitness must lie in (0, 1], got {self.zupt_min_fitness!r}")
        if not 0.0 < _positive("floor_plane_max_tilt_deg", self.floor_plane_max_tilt_deg) < 90.0:
            raise ValueError(
                f"floor_plane_max_tilt_deg must lie in (0, 90), got {self.floor_plane_max_tilt_deg!r}"
            )
        if not 0.0 < _positive("xicp_min_scale", self.xicp_min_scale) <= 1.0:
            raise ValueError(f"xicp_min_scale must lie in (0, 1], got {self.xicp_min_scale!r}")
        for name in (
            "graph_gravity_robust",
            "zupt_enabled",
            "zupt_skip_loop_search",
            "floor_plane_enabled",
            "floor_normal_gravity_enabled",
            "floor_gravity_world_calibration",
            "xicp_enabled",
            "odometry_robust",
            "odometry_icp_repair_enabled",
            "use_measured_submaps",
            "use_surface_verification",
            "gravity_aligned",
            "use_visual_retrieval",
            "use_visual_verification",
            "color_sc_enabled",
            "planar_ba_enabled",
            "dynamic_filter_enabled",
            "dynamic_retroactive_prune_enabled",
            "static_landmark_loop_enabled",
            "static_landmark_surface_aug_enabled",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool, got {getattr(self, name)!r}")
        for name in (
            "dynamic_voxel_m",
            "dynamic_surface_tolerance_m",
            "dynamic_vertical_beam_gait_margin_deg",
            "dynamic_azimuth_guard_deg",
        ):
            _positive(name, getattr(self, name))
        _nonnegative_int("dynamic_semi_static_evict_clears", self.dynamic_semi_static_evict_clears)
        for name in (
            "dynamic_retroactive_lag_keyframes",
            "dynamic_retroactive_min_removed_points",
            "static_landmark_max_candidates",
        ):
            _count(name, getattr(self, name))


def _nested_config_from_dict(field_name: str, cls, data: dict):
    """加载嵌套配置并检查未知字段。"""
    if not isinstance(data, dict):
        raise ValueError(f"{field_name} must be a mapping, got {type(data).__name__}")
    unknown = sorted(set(data) - {option.name for option in fields(cls)}, key=str)
    if unknown:
        raise ValueError(f"unknown {field_name} keys: {unknown}")
    return cls(**data)


def _scan_context_from_dict(data: dict) -> ScanContextConfig:
    """校验扫描上下文参数和正值边界。"""
    config = _nested_config_from_dict("scan_context", ScanContextConfig, data)
    _count("scan_context.rings", config.rings)
    _count("scan_context.sectors", config.sectors)
    _positive("scan_context.max_range_m", config.max_range_m)
    return config


def _positive(name: str, value) -> float:
    """读取有限正实数，排除布尔值。"""
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return float(value)


def _nonnegative(name: str, value) -> float:
    """读取有限非负实数，排除布尔值。"""
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number, got {value!r}")
    return float(value)


def _count(name: str, value) -> int:
    """读取正整数计数。"""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _nonnegative_int(name: str, value) -> int:
    """读取非负整数计数。"""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    return value


def _inv_variance(name: str, value) -> float:
    sigma = _positive(name, value)
    try:
        weight = 1.0 / (sigma * sigma)
    except (OverflowError, ZeroDivisionError) as error:
        raise ValueError(f"{name}={value!r} cannot produce a finite positive weight") from error
    if not np.isfinite(weight) or weight <= 0.0:
        raise ValueError(f"{name}={value!r} produced non-finite or zero weight {weight!r}")
    return float(weight)


def anisotropic_information(
    sigma_xy_m: float,
    sigma_z_m: float,
    sigma_rp_rad: float,
    sigma_yaw_rad: float,
) -> np.ndarray:
    """按局部平移与旋转切向量顺序构造各向异性信息矩阵。"""
    w_xy = _inv_variance("sigma_xy_m", sigma_xy_m)
    w_z = _inv_variance("sigma_z_m", sigma_z_m)
    w_rp = _inv_variance("sigma_rp_rad", sigma_rp_rad)
    w_yaw = _inv_variance("sigma_yaw_rad", sigma_yaw_rad)
    return np.diag([w_xy, w_xy, w_z, w_rp, w_rp, w_yaw])


def information(sigma_m: float, sigma_rad: float) -> np.ndarray:
    """构造平移和旋转各向同性的信息矩阵。"""
    return anisotropic_information(sigma_m, sigma_m, sigma_rad, sigma_rad)
