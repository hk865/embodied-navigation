"""在扫描机体原点统一线性化、消去物理面并分辨永久几何的弱空间。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from embodied_navigation.common.geometry.lie import hat


SCALE_L0_M = 2.0


# 冻结契约先存对称二阶矩，再存一阶矩与总权重。
MOMENT_ROWS = np.array([0, 0, 0, 1, 1, 2, 0, 1, 2, 3])
MOMENT_COLS = np.array([0, 1, 2, 1, 2, 2, 3, 3, 3, 3])


def moment_matrix(moment):
    """按冻结十标量顺序展开齐次测量矩。"""
    weights = np.empty((4, 4))
    weights[MOMENT_ROWS, MOMENT_COLS] = moment
    weights[MOMENT_COLS, MOMENT_ROWS] = moment
    return weights


def tangent_scale(scale_l0_m=SCALE_L0_M):
    """把米制谱坐标映射到机体右旋转和世界加性平移。"""
    if not np.isfinite(scale_l0_m) or scale_l0_m <= 0:
        raise ValueError("scale_l0_m must be positive and finite")
    return np.diag([1.0 / scale_l0_m] * 3 + [1.0] * 3)


def icp_from_native(R_world_body, reference_offset_W=(0., 0., 0.)):
    """将机体原点扰动映射至 ICP 的目标系平移、旋转。偏移从机体指向参考点。"""
    rotation = np.asarray(R_world_body)
    return np.block([[-hat(reference_offset_W) @ rotation, np.eye(3)],
                     [rotation, np.zeros((3, 3))]])


def native_from_graph(R_world_body):
    """将位姿图右扰动的机体系平移、旋转转换到原生列序。"""
    return np.block([[np.zeros((3, 3)), np.eye(3)], [R_world_body, np.zeros((3, 3))]])


def predicted_point_covariance(point_B, rotation_WB, covariance_B, prior_pose):
    """关联使用完整位姿边缘协方差，含杆臂和平转交叉项。"""
    rot = np.asarray(rotation_WB)
    motion = np.column_stack((-rot @ hat(point_B), np.eye(3)))
    return rot @ covariance_B @ rot.T + motion @ prior_pose @ motion.T


def plane_tangent(normal_W):
    """取确定性右手面基，保证相同朝向的法向使用相同切空间。"""
    normal = np.asarray(normal_W, dtype=float)
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    first = np.cross(normal, axis)
    first /= np.linalg.norm(first)
    return np.column_stack((first, np.cross(normal, first)))


@dataclass(frozen=True)
class PlaneModel:
    """同一物理面的共享参数，以历史切平面两角度和有向法距表示。"""

    physical_group_id: str
    center_W: np.ndarray
    normal_W: np.ndarray
    prior_precision: np.ndarray
    state: str = "verified"
    map_role: str = "permanent"
    covariance_root: np.ndarray | None = None

    @classmethod
    def from_covariance(cls, group, center, normal, covariance, state="verified", map_role="permanent"):
        """仅对有方差的潜变量放开自由度；零方差轴精确固定，未知协方差保留自由面。"""
        if covariance is None:
            return cls(group, center, normal, np.zeros((3, 3)), state, map_role)
        values, vectors = np.linalg.eigh(covariance)
        if values[0] < -128 * np.finfo(float).eps * max(1., values[-1]):
            raise ValueError("negative plane covariance")
        root = vectors * np.sqrt(np.maximum(values, 0.))
        return cls(group, center, normal, np.eye(3), state, map_role, root)


def _pose_coefficients(rotation, normal, scale_l0_m):
    pose = np.zeros((4, 6))
    pose[:3, :3] = hat(rotation.T @ normal) / scale_l0_m
    pose[3, 3:] = normal
    return pose


def normal_noise_coefficients(T_world_body, plane, scale_l0_m=SCALE_L0_M):
    """把历史面的两维法向边缘协方差传播到点到面的姿态雅可比。"""
    precision = np.asarray(plane.prior_precision)
    if plane.covariance_root is not None:
        covariance = plane.covariance_root @ plane.covariance_root.T
    else:
        covariance = np.linalg.pinv(precision, hermitian=True, rcond=1e-13)
        # 无历史先验的切向分量使用单位法向的最大横向偏移界。
        covariance = covariance + np.eye(3) - covariance @ precision
    eigen, axis = np.linalg.eigh(covariance[:2, :2])
    modes = plane_tangent(plane.normal_W) @ (axis * np.sqrt(np.clip(eigen, 0., 1.)))
    return tuple(_pose_coefficients(T_world_body[:3, :3], n, scale_l0_m) for n in modes.T)


def plane_linearization(T_world_body, plane, scale_l0_m=SCALE_L0_M):
    """返回齐次机体点到位姿行、面行和标量残差的系数矩阵。"""
    rotation, translation = T_world_body[:3, :3], T_world_body[:3, 3]
    normal = np.asarray(plane.normal_W)
    normal_B = rotation.T @ normal
    tangent = plane_tangent(normal)
    delta = translation - plane.center_W
    pose = _pose_coefficients(rotation, normal, scale_l0_m)
    nuisance = np.zeros((4, 3))
    nuisance[:3, :2] = rotation.T @ tangent
    nuisance[3] = (*tuple(delta @ tangent), -1.)
    if plane.covariance_root is not None:
        nuisance = nuisance @ plane.covariance_root
    return pose, nuisance, np.r_[normal_B, delta @ normal]


def _symmetric(matrix):
    return 0.5 * (matrix + matrix.T)


def schur_plane(jacobian, nuisance, weight, prior_precision, residual):
    """消去三个共享面参数，返回有效信息、有效梯度、固定面独立近似。"""
    pose = np.asarray(jacobian, dtype=float)
    plane = np.asarray(nuisance, dtype=float)
    weights = np.asarray(weight, dtype=float)
    weighted_pose = weights[:, None] * pose if weights.ndim == 1 else weights @ pose
    weighted_plane = weights[:, None] * plane if weights.ndim == 1 else weights @ plane
    C = _symmetric(plane.T @ weighted_plane + prior_precision)
    elimination = np.linalg.pinv(C, hermitian=True, rcond=1e-13) @ (weighted_plane.T @ pose)
    reduced = pose - plane @ elimination
    weighted_reduced = weights[:, None] * reduced if weights.ndim == 1 else weights @ reduced
    effective = reduced.T @ weighted_reduced + elimination.T @ prior_precision @ elimination
    gradient = weighted_reduced.T @ residual
    return _symmetric(effective), gradient, _symmetric(pose.T @ weighted_pose)


@dataclass(frozen=True)
class GeometryMatrices:
    """同一线性化点与尺度下的永久面有效信息、逐点近似和总求解系统。"""

    effective: np.ndarray
    independent: np.ndarray
    total: np.ndarray
    gradient: np.ndarray
    normal_noise: np.ndarray | None = None

    @classmethod
    def assemble(cls, effective, independent, gradient, prior_information, *,
                 auxiliary_information=None, damping=0.0, normal_noise=None):
        total = effective + prior_information
        if auxiliary_information is not None:
            total = total + auxiliary_information
        total = total + damping * np.eye(6)
        return cls(effective, independent, _symmetric(total), gradient, normal_noise)


@dataclass(frozen=True)
class GeometrySpectrum:
    """低于冻结信息要求的全部特征方向按行保存。"""

    status: str
    eigenvalues: np.ndarray
    weak_directions: np.ndarray
    weak_projector: np.ndarray
    effective_rank: int
    epsilon_d: float


def geometry_spectrum(effective, *, epsilon_d, coverage_complete, normal_noise=None):
    """按绝对信息门槛分类，缺乏覆盖时单列成因。"""
    if not np.isfinite(epsilon_d) or epsilon_d <= 0:
        raise ValueError("epsilon_d must be positive and finite")
    eig, basis = np.linalg.eigh(_symmetric(np.asarray(effective, dtype=float)))
    tol = 128. * np.finfo(float).eps * max(1., np.max(np.abs(eig)))
    if eig[0] < -tol:
        raise ValueError("negative measurement information")
    eig = np.maximum(eig, 0.)
    weak = basis[:, eig < epsilon_d].T
    # 对名义强子空间再查法向扰动能否解释其信息。投影先于分解，近重根仍按子空间判读。
    strong = basis[:, eig >= epsilon_d]
    if normal_noise is not None and strong.shape[1]:
        contrast = np.diag(eig[eig >= epsilon_d]) - 4. * (strong.T @ normal_noise @ strong)
        values, axes = np.linalg.eigh(_symmetric(contrast))
        weak = np.vstack((weak, (strong @ axes[:, values <= tol]).T))
    status = "well_conditioned" if not len(weak) else "degenerate"
    if not coverage_complete:
        status = "insufficient_coverage"
    return GeometrySpectrum(status, eig, weak, weak.T @ weak, 6 - len(weak), epsilon_d)


class SubspaceHysteresis:
    """以主角稳定的弱子空间累计进入证据，以更高信息门槛累计退出证据。"""

    def __init__(self, *, enter_scans=3, exit_scans=5, exit_ratio=1.5,
                 max_projector_distance=0.5, max_gap_ns=500_000_000):
        self.enter_scans = enter_scans
        self.exit_scans = exit_scans
        self.exit_ratio = exit_ratio
        self.max_projector_distance = max_projector_distance
        self.max_gap_ns = max_gap_ns
        self.reset()

    def reset(self):
        self.active = False
        self.low = self.high = 0
        self.projector = None
        self.stamp_ns = None

    def update(self, spectrum, stamp_ns):
        """按采样时间接纳一次观测，返回是否可启动弱向补全。"""
        if self.stamp_ns is not None:
            elapsed = stamp_ns - self.stamp_ns
            if elapsed < 0:
                raise ValueError("nonmonotonic spectrum timestamp")
            if elapsed == 0:
                return self.active
            if elapsed > self.max_gap_ns:
                self.reset()
        if spectrum.status == "insufficient_coverage":
            self.reset()
        elif spectrum.status == "degenerate":
            distance = (np.linalg.norm(spectrum.weak_projector - self.projector, 2)
                        if self.projector is not None else np.inf)
            aligned = distance <= self.max_projector_distance
            self.low = self.low + 1 if aligned else 1
            self.high = 0
            self.projector = spectrum.weak_projector
            self.active = (self.active and aligned) or self.low >= self.enter_scans
        else:
            self.low = 0
            self.high = self.high + 1 if spectrum.eigenvalues[0] >= self.exit_ratio * spectrum.epsilon_d else 0
            if self.high >= self.exit_scans:
                self.active = False
                self.projector = None
        self.stamp_ns = stamp_ns
        return self.active
