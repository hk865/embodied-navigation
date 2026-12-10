"""离线回放和多算法基准共用的对齐及位姿误差计算。"""

import numpy as np


def fit_umeyama(est_p: np.ndarray, gt_p: np.ndarray, *, with_scale: bool, min_pairs: int = 3) -> tuple[float, np.ndarray, np.ndarray]:
    """求解最优 Sim(3) / SE(3) 对齐，使 s * R @ est_p + t 最接近 gt_p。"""
    x = np.asarray(est_p, dtype=np.float64)
    y = np.asarray(gt_p, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or len(x) < min_pairs:
        raise ValueError(f"Umeyama 对齐至少需要 {min_pairs} 对匹配的 3D 点")
    mu_x = x.mean(axis=0)
    mu_y = y.mean(axis=0)
    x_c = x - mu_x
    y_c = y - mu_y
    cov = (y_c.T @ x_c) / float(len(x))
    u, singular, vt = np.linalg.svd(cov)
    sign = np.ones(3, dtype=np.float64)
    if np.linalg.det(u @ vt) < 0.0:
        sign[2] = -1.0
    rot = u @ np.diag(sign) @ vt
    if with_scale:
        var_x = float(np.mean(np.sum(x_c * x_c, axis=1)))
        scale = float(np.sum(singular * sign) / max(var_x, 1e-15))
    else:
        scale = 1.0
    trans = mu_y - scale * (rot @ mu_x)
    return scale, rot, trans


def align_umeyama_se3(est_p: np.ndarray, gt_p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """执行刚体 SE(3) Umeyama 对齐（无缩放），返回 (R, t)。"""
    _, rot, trans = fit_umeyama(est_p, gt_p, with_scale=False)
    return rot, trans


def align_umeyama_sim3(est_p: np.ndarray, gt_p: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """执行相似变换 Sim(3) Umeyama 对齐（含尺度因子 s），返回 (s, R, t)。"""
    return fit_umeyama(est_p, gt_p, with_scale=True)


def position_errors(estimate, truth):
    """返回每帧三维误差、水平误差和带符号的高度误差，单位为米。"""
    delta = np.asarray(estimate, dtype=float) - np.asarray(truth, dtype=float)
    return np.linalg.norm(delta, axis=1), np.linalg.norm(delta[:, :2], axis=1), delta[:, 2]


def relative_pose_errors(est_rotation, est_position, truth_rotation, truth_position, start, end):
    """返回成对帧之间的机体系相对运动误差矩阵与平移残差。"""
    def increments(rotation, position):
        basis = rotation[start].transpose(0, 2, 1)
        return basis @ rotation[end], np.einsum("nij,nj->ni", basis, position[end] - position[start])

    rot_est, trans_est = increments(est_rotation, est_position)
    rot_truth, trans_truth = increments(truth_rotation, truth_position)
    inverse = rot_truth.transpose(0, 2, 1)
    return inverse @ rot_est, np.einsum("nij,nj->ni", inverse, trans_est - trans_truth)
