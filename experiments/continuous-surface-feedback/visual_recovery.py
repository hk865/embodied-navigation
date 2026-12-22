"""由独立图块复核受限重定位。只解当前激光不可观的自由度，避免重写法向。"""

import numpy as np

from embodied_navigation.common.geometry.lie import se3_exp
from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points
from observable_map import ORDER


def robust_increment(jac, residual, seed, trials=32, sample_size=4):
    """最小样本生成假设，再在像素一致集内重估。变量为白化后的弱方向位移。"""
    n, _, rank = jac.shape
    rng = np.random.default_rng(seed)
    samples = np.argpartition(rng.random((trials, n)), sample_size, axis=1)[:, :sample_size]
    a = jac[samples].reshape(len(samples), -1, rank)
    b = residual[samples].reshape(len(samples), -1, 1)
    at = a.transpose(0, 2, 1)
    increments = -np.linalg.solve(at @ a+np.eye(rank)*100., at @ b)[:, :, 0]
    error = (jac.reshape(-1, rank) @ increments.T).reshape(n, 2, -1)+residual[:, :, None]
    cost = np.minimum(1., np.sum(error**2, axis=1)).sum(0)
    step = increments[int(np.argmin(cost))]
    for _ in range(3):
        diff = residual+jac @ step
        scale = np.linalg.norm(diff, axis=1)
        weight = 1./(.45**2+scale**2)
        mat = jac.reshape(-1, rank)
        lhs = mat.T*np.repeat(weight, 2)
        step = -np.linalg.solve(lhs @ mat+np.eye(rank)*100., lhs @ residual.ravel())
    return step


def proposal(library, obs, pose, step, analysis, clean):
    """把拟合和验证分在不同宿主面片，按实际重投影复核。小残差只做几何更新。"""
    weak = analysis.weak_basis_Uw
    batch = library.observations(obs, pose, clean, radius=24.) if weak.shape[1] else None
    if batch is None or len(batch[0]) < 12:
        return step, 0
    ids, jac, residual = batch
    catalog = library.catalog
    host = catalog["tile"][ids]
    tiles = np.unique(host)
    if len(tiles) < 8:
        return step, 0
    held = np.isin(host, tiles[::3])
    if held.sum() < 3 or (~held).sum() < 7:
        return step, 0
    error = residual+jac @ step[:6]
    first = np.linalg.norm(error, axis=1)
    if np.median(first[~held]) < 1.35:
        return step, 0
    scale = np.asarray([1./analysis.scale_l0_m]*3+[1.]*3)
    basis = scale[:, None]*weak
    estimate = robust_increment(jac[~held] @ basis, error[~held], obs.stamp_ns)
    revised = step.copy()
    revised[:6] += basis @ estimate
    # 利用真实投影而非一阶模型验收。大错配不得影响先前已通过的几何解。
    if np.linalg.norm(revised[3:6]) > .06 or np.linalg.norm(revised[:3]) > .02:
        return step, 0
    camera = library.flow.camera
    points = catalog["x"][ids]
    current = pose @ obs.T_body_camera
    updated = pose @ se3_exp(revised[ORDER]) @ obs.T_body_camera
    measured = camera.project(transform_points(inverse_transform(current), points))-residual
    prediction = camera.project(transform_points(inverse_transform(updated), points))
    distance = np.linalg.norm(prediction-measured, axis=1)
    if ((distance[~held] <= 1.2).mean() < .7 or (distance[held] <= 1.2).mean() < .7
            or np.median(distance[held]) >= .4*np.median(first[held])):
        return step, 0
    return revised, int((distance <= 1.2).sum())
