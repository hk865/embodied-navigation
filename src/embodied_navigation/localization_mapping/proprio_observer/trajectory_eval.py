"""基于梯形姿态积分的轨迹级 ATE、RPE、相对漂移率以及速度/位置协方差偏差评测工具。"""

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr


def estimate_error_corr_time(vel_err_list, dt=0.02, max_lag=25):
    """用 Bartlett 自相关核在独立校准残差序列上估计等效相关时间尺度（秒）。"""
    valid_seqs = [np.asarray(e, dtype=np.float64) for e in vel_err_list if len(e) >= 4]
    if not valid_seqs:
        return {"corr_factor": 1.0, "corr_time_s": float(dt)}

    # 直接使用未中心化的原始二阶矩相关系数，真实保留持续偏置与 AR(1) 拖尾对积分位置协方差的放大效应
    total_frames = sum(len(s) for s in valid_seqs)
    var0 = sum(float(np.sum(s ** 2)) for s in valid_seqs) / max(total_frames, 1)
    if var0 <= 1e-12:
        return {"corr_factor": 1.0, "corr_time_s": float(dt)}

    k_cap = min(int(max_lag), max(len(s) for s in valid_seqs) - 2)
    weighted_sum = 0.0
    for k in range(1, max(k_cap, 0) + 1):
        num = 0.0
        den = 0
        for s in valid_seqs:
            if len(s) > k:
                num += float(np.sum(s[:-k] * s[k:]))
                den += len(s) - k
        if den <= 0:
            break
        rho_k = (num / den) / var0
        weight = 1.0 - k / (k_cap + 1.0)
        weighted_sum += weight * rho_k

    corr_factor = max(1.0, 1.0 + 2.0 * weighted_sum)
    return {
        "corr_factor": round(float(corr_factor), 4),
        "corr_time_s": round(float(dt * corr_factor), 5),
    }


def _safe_spearman(x, y):
    if len(x) < 10 or np.std(x) <= 1e-8 or np.std(y) <= 1e-8:
        return 0.0
    stat = spearmanr(x, y).statistic
    return float(stat) if np.isfinite(stat) else 0.0


def _solve_nees_3d(errs, cov_mats):
    """稳健求解 3x3 位置马氏距离平方 e^T P^{-1} e。"""
    n = len(errs)
    if n == 0:
        return np.empty((0,), dtype=np.float64)
    reg = cov_mats + np.eye(3, dtype=np.float64)[None, :, :] * 1e-8
    sol = np.linalg.solve(reg, errs[..., None])[..., 0]
    return np.sum(errs * sol, axis=-1)


def evaluate_trajectory_metrics(episodes, dt=0.02, corr_time_s=None, burn_in=4):
    """按整条连续轨迹梯形积分计算 ATE、1s-RPE、漂移率及速度/位置协方差校准偏差。"""
    if corr_time_s is None:
        all_errs = [np.asarray(ep["vel_pred"][burn_in:] - ep["vel_gt"][burn_in:], dtype=np.float64)
                    for ep in episodes if len(ep["vel_pred"]) > burn_in + 4]
        corr_info = estimate_error_corr_time(all_errs, dt=dt)
        corr_factor = corr_info["corr_factor"]
        corr_time_val = corr_info["corr_time_s"]
    else:
        corr_time_val = max(float(corr_time_s), float(dt))
        corr_factor = max(1.0, corr_time_val / float(dt))

    rpe_steps = max(1, int(round(1.0 / dt)))
    records = []

    for ep in episodes:
        vp = np.asarray(ep["vel_pred"], dtype=np.float64)
        vg = np.asarray(ep["vel_gt"], dtype=np.float64)
        vv = np.asarray(ep["var_vel"], dtype=np.float64)
        pg = np.asarray(ep["pos_gt"], dtype=np.float64)
        qw = np.asarray(ep["quat_wxyz"], dtype=np.float64)
        terrain = str(ep["terrain"])
        length = len(vp)
        if length <= burn_in + 8:
            continue

        rot_wb = Rotation.from_quat(qw[burn_in:, [1, 2, 3, 0]]).as_matrix()
        vp_s = vp[burn_in:]
        vg_s = vg[burn_in:]
        vv_s = np.maximum(vv[burn_in:], 1e-8)
        pg_s = pg[burn_in:]
        m = len(vp_s)

        vw_pred = np.einsum("tij,tj->ti", rot_wb, vp_s)
        cov_body = ep.get("cov_mat")
        if cov_body is not None:
            cb_s = np.asarray(cov_body[burn_in:], dtype=np.float64)
            cov_w = np.einsum("tij,tjk,tlk->til", rot_wb, cb_s, rot_wb)
        else:
            cov_w = np.einsum("tij,tj,tkj->tik", rot_wb, vv_s, rot_wb)

        p_hat = np.empty_like(pg_s)
        p_hat[0] = pg_s[0]
        p_indep = np.empty((m, 3, 3), dtype=np.float64)
        p_corr = np.empty((m, 3, 3), dtype=np.float64)
        p_indep[0] = np.eye(3) * 1e-8
        p_corr[0] = np.eye(3) * 1e-8

        dt2 = dt * dt
        interior_cov_sum = np.zeros((3, 3), dtype=np.float64)
        for k in range(m - 1):
            p_hat[k + 1] = p_hat[k] + 0.5 * (vw_pred[k] + vw_pred[k + 1]) * dt
            # 严格梯形独立方差权重：首末点权重 T/2（方差系数 T^2/4），中间点权重 T（方差系数 T^2）
            if k >= 1:
                interior_cov_sum = interior_cov_sum + cov_w[k]
            indep_acc = (0.25 * dt2) * (cov_w[0] + cov_w[k + 1]) + dt2 * interior_cov_sum
            p_indep[k + 1] = indep_acc + np.eye(3, dtype=np.float64) * 1e-8
            p_corr[k + 1] = corr_factor * indep_acc + np.eye(3, dtype=np.float64) * 1e-8

        pos_err = p_hat[1:] - pg_s[1:]
        p_i_eval = p_indep[1:]
        p_c_eval = p_corr[1:]

        if m > rpe_steps:
            dp_pred = p_hat[rpe_steps:] - p_hat[:-rpe_steps]
            dp_gt = pg_s[rpe_steps:] - pg_s[:-rpe_steps]
            rpe_err = dp_pred - dp_gt
        else:
            rpe_err = np.empty((0, 3), dtype=np.float64)

        path_len = float(np.sum(np.linalg.norm(pg_s[1:] - pg_s[:-1], axis=-1)))
        end_drift = float(np.linalg.norm(pos_err[-1]))

        records.append({
            "terrain": terrain,
            "vel_err": vp_s - vg_s,
            "vel_var": vv_s,
            "pos_err": pos_err,
            "pos_cov_indep": p_i_eval,
            "pos_cov_corr": p_c_eval,
            "rpe_err": rpe_err,
            "end_drift": end_drift,
            "path_len": path_len,
        })

    if not records:
        return {"corr_time_s": round(float(corr_time_val), 5), "corr_factor": round(float(corr_factor), 4), "overall": {"frames": 0}, "per_terrain": {}}

    def _aggregate(recs):
        ve = np.concatenate([r["vel_err"] for r in recs], axis=0)
        vv = np.concatenate([r["vel_var"] for r in recs], axis=0)
        pe = np.concatenate([r["pos_err"] for r in recs], axis=0)
        pi = np.concatenate([r["pos_cov_indep"] for r in recs], axis=0)
        pc = np.concatenate([r["pos_cov_corr"] for r in recs], axis=0)
        rpes = [r["rpe_err"] for r in recs if len(r["rpe_err"]) > 0]
        rpe_arr = np.concatenate(rpes, axis=0) if rpes else np.empty((0, 3), dtype=np.float64)

        vel_rmse = float(np.sqrt(np.mean(np.sum(ve ** 2, axis=-1))))
        vel_mae = float(np.mean(np.abs(ve)))
        vel_bias_vec = ve.mean(axis=0)
        vel_bias_norm = float(np.linalg.norm(vel_bias_vec))
        vel_nees = np.sum((ve ** 2) / vv, axis=-1)
        vel_rms_std = float(np.sqrt(np.mean(np.sum(vv, axis=-1))))
        vel_rho = _safe_spearman(np.linalg.norm(ve, axis=-1), np.sqrt(np.sum(vv, axis=-1)))

        ate_rmse = float(np.sqrt(np.mean(np.sum(pe ** 2, axis=-1))))
        ate_xy_rmse = float(np.sqrt(np.mean(np.sum(pe[:, :2] ** 2, axis=-1))))
        rpe_1s = float(np.sqrt(np.mean(np.sum(rpe_arr ** 2, axis=-1)))) if len(rpe_arr) else None

        total_path = sum(r["path_len"] for r in recs)
        total_end_drift = sum(r["end_drift"] for r in recs)
        mean_path = total_path / len(recs)
        mean_drift = total_end_drift / len(recs)
        drift_pct = (100.0 * total_end_drift / total_path) if total_path > 0.1 else None

        nees_i = _solve_nees_3d(pe, pi)
        nees_c = _solve_nees_3d(pe, pc)
        pos_rms_std_i = float(np.sqrt(np.mean(np.trace(pi, axis1=-2, axis2=-1))))
        pos_rms_std_c = float(np.sqrt(np.mean(np.trace(pc, axis1=-2, axis2=-1))))
        pos_rho = _safe_spearman(
            np.linalg.norm(pe, axis=-1),
            np.sqrt(np.maximum(np.trace(pc, axis1=-2, axis2=-1), 1e-10)),
        )

        return {
            "episodes": len(recs),
            "frames": int(len(ve)),
            "vel_rmse": round(vel_rmse, 5),
            "vel_mae": round(vel_mae, 5),
            "vel_bias_norm": round(vel_bias_norm, 5),
            "vel_bias_vec": [round(float(x), 5) for x in vel_bias_vec],
            "vel_nees_3d": round(float(np.mean(vel_nees)), 4),
            "vel_cov_95": round(float(np.mean(vel_nees <= 7.8147)), 4),
            "vel_std_over_err_ratio": round(vel_rms_std / max(vel_rmse, 1e-8), 4),
            "vel_spearman": round(vel_rho, 4),
            "ate_rmse_m": round(ate_rmse, 5),
            "ate_xy_rmse_m": round(ate_xy_rmse, 5),
            "rpe_1s_m": round(rpe_1s, 5) if rpe_1s is not None else None,
            "mean_path_length_m": round(mean_path, 4),
            "mean_endpoint_drift_m": round(mean_drift, 5),
            "drift_pct": round(float(drift_pct), 3) if drift_pct is not None else None,
            "pos_nees_indep": round(float(np.mean(nees_i)), 4),
            "pos_cov95_indep": round(float(np.mean(nees_i <= 7.8147)), 4),
            "pos_std_over_err_indep": round(pos_rms_std_i / max(ate_rmse, 1e-8), 4),
            "pos_nees_corr": round(float(np.mean(nees_c)), 4),
            "pos_cov95_corr": round(float(np.mean(nees_c <= 7.8147)), 4),
            "pos_std_over_err_corr": round(pos_rms_std_c / max(ate_rmse, 1e-8), 4),
            "pos_spearman": round(pos_rho, 4),
        }

    per_terrain = {}
    for t in sorted({r["terrain"] for r in records}):
        per_terrain[t] = _aggregate([r for r in records if r["terrain"] == t])

    return {
        "corr_time_s": round(float(corr_time_val), 5),
        "corr_factor": round(float(corr_factor), 4),
        "overall": _aggregate(records),
        "per_terrain": per_terrain,
    }
