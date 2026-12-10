"""旋转和刚体运动的李群运算，切向量以平移在前的顺序排列。"""

import numpy as np
from scipy.spatial.transform import Rotation


def so3_exp(phi):
    return Rotation.from_rotvec(phi).as_matrix()


def so3_log(matrix):
    return Rotation.from_matrix(matrix).as_rotvec()


def hat(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _left_jacobian(phi: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(phi))
    K = hat(phi)
    K2 = K @ K
    t2 = theta * theta
    if theta < 1e-3:
        return np.eye(3) + (0.5 - t2 / 24.0) * K + (1.0 / 6.0 - t2 / 120.0) * K2
    return (
        np.eye(3)
        + (1.0 - np.cos(theta)) / t2 * K
        + (theta - np.sin(theta)) / (t2 * theta) * K2
    )


def _so3_left_jacobian_inv(phi: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(phi))
    K = hat(phi)
    K2 = K @ K
    t2 = theta * theta
    if theta < 1e-3:
        return np.eye(3) - 0.5 * K + (1.0 / 12.0 + t2 / 720.0) * K2
    coef = (1.0 / t2) - (1.0 + np.cos(theta)) / (2.0 * theta * np.sin(theta))
    return np.eye(3) - 0.5 * K + coef * K2


def _se3_Q_left(rho: np.ndarray, phi: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(phi))
    P = hat(rho)
    K = hat(phi)
    K2 = K @ K
    t2 = theta * theta
    if theta < 1e-2:
        t4 = t2 * t2
        c1 = 1.0 / 6.0 - t2 / 120.0 + t4 / 5040.0
        c2 = 1.0 / 24.0 - t2 / 720.0 + t4 / 40320.0
        c3 = 1.0 / 120.0 - t2 / 2520.0 + t4 / 120960.0
    else:
        t3 = t2 * theta
        t4 = t2 * t2
        t5 = t4 * theta
        s = np.sin(theta)
        c = np.cos(theta)
        c1 = (theta - s) / t3
        c2 = (t2 + 2.0 * c - 2.0) / (2.0 * t4)
        c3 = (2.0 * theta - 3.0 * s + theta * c) / (2.0 * t5)
    return (
        0.5 * P
        + c1 * (K @ P + P @ K + K @ P @ K)
        + c2 * (K2 @ P + P @ K2 - 3.0 * K @ P @ K)
        + c3 * (K @ P @ K2 + K2 @ P @ K)
    )


def se3_right_jacobian_inv(xi: np.ndarray) -> np.ndarray:
    """按平移、旋转分量顺序返回 SE(3) 逆右雅可比。"""
    Jr_phi_inv = _so3_left_jacobian_inv(-xi[3:])
    Qr = _se3_Q_left(-xi[:3], -xi[3:])
    J = np.zeros((6, 6), dtype=np.float64)
    J[:3, :3] = Jr_phi_inv
    J[3:, 3:] = Jr_phi_inv
    J[:3, 3:] = -(Jr_phi_inv @ Qr @ Jr_phi_inv)
    return J


def se3_exp(xi: np.ndarray) -> np.ndarray:
    """把平移、旋转切向量映射到刚体变换。"""
    T = np.eye(4)
    T[:3, :3] = so3_exp(xi[3:])
    T[:3, 3] = _left_jacobian(xi[3:]) @ xi[:3]
    return T


def se3_log(T: np.ndarray) -> np.ndarray:
    """从刚体变换恢复平移和旋转切向量。"""
    phi = so3_log(T[:3, :3])
    return np.r_[np.linalg.solve(_left_jacobian(phi), T[:3, 3]), phi]


def adjoint(T: np.ndarray) -> np.ndarray:
    """返回以平移、旋转排序的伴随矩阵。"""
    R, t = T[:3, :3], T[:3, 3]
    A = np.zeros((6, 6))
    A[:3, :3] = A[3:, 3:] = R
    A[:3, 3:] = hat(t) @ R
    return A


def project_so3(R: np.ndarray) -> np.ndarray:
    """以奇异值分解投影到最近的正旋转矩阵。"""
    U, _, Vt = np.linalg.svd(R)
    R_proj = U @ Vt
    if np.linalg.det(R_proj) < 0.0:
        U[:, -1] *= -1.0
        R_proj = U @ Vt
    return R_proj
