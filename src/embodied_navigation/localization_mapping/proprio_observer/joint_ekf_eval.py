"""联合 EKF（6D / 9D / 12D-OU）统一轨迹对比、短窗增量校准与公平 LiDAR 盲区评测模块。

从 joint_ekf.py 拆分独立，严格遵守纯 NumPy/SciPy 顶层导入边界（仅在显式提取特征函数内
按需导入 torch）。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from embodied_navigation.localization_mapping.proprio_observer.joint_ekf import (
    _EYE3,
    ColoredSlipEkf12D,
    JointPvEkf6D,
    TightCoupledEkf9D,
    quat_wxyz_to_rot_wb,
)
from embodied_navigation.localization_mapping.proprio_observer.trajectory_eval import (
    _solve_nees_3d,
    estimate_error_corr_time,
    evaluate_trajectory_metrics,
)


def _compute_direct_pos_metrics(
    ep_results: list[dict[str, np.ndarray]],
    dt: float = 0.02,
    burn_in: int = 4,
) -> dict[str, Any]:
    """基于滤波内部直接输出的 (p_w, v_w, P_pp, P_vv) 按与 trajectory_eval 相同口径汇总。"""
    from scipy.stats import spearmanr

    vel_errs_list: list[np.ndarray] = []
    vel_covs_list: list[np.ndarray] = []
    pos_errs_list: list[np.ndarray] = []
    pos_covs_list: list[np.ndarray] = []
    rpe_errs_list: list[np.ndarray] = []
    ba_errs_list: list[np.ndarray] = []
    total_path = 0.0
    total_end_drift = 0.0
    valid_eps = 0

    step_1s = max(1, int(round(1.0 / dt)))
    chi2_95_3d = 7.814727903251179

    for ep in ep_results:
        p_hat = np.asarray(ep["pos_pred"], dtype=np.float64)[burn_in:]
        p_gt = np.asarray(ep["pos_gt"], dtype=np.float64)[burn_in:]
        p_pp = np.asarray(ep["pos_cov"], dtype=np.float64)[burn_in:]
        v_hat = np.asarray(ep["vel_pred"], dtype=np.float64)[burn_in:]
        v_gt = np.asarray(ep["vel_gt"], dtype=np.float64)[burn_in:]
        p_vv = np.asarray(ep["vel_cov"], dtype=np.float64)[burn_in:]

        if len(p_hat) <= 8:
            continue

        valid_eps += 1
        p_hat_rel = p_hat - p_hat[0:1] + p_gt[0:1]
        p_err = p_hat_rel - p_gt
        v_err = v_hat - v_gt

        vel_errs_list.append(v_err)
        vel_covs_list.append(p_vv)

        pos_errs_list.append(p_err[1:])
        pos_covs_list.append(p_pp[1:])

        if ep.get("ba_gt") is not None and ep.get("ba_hist") is not None:
            ba_errs_list.append(np.asarray(ep["ba_hist"], dtype=np.float64)[-1] - np.asarray(ep["ba_gt"], dtype=np.float64)[-1])

        total_path += float(np.sum(np.linalg.norm(p_gt[1:] - p_gt[:-1], axis=-1)))
        total_end_drift += float(np.linalg.norm(p_err[-1]))

        if len(p_hat) > step_1s:
            dp_hat = p_hat_rel[step_1s:] - p_hat_rel[:-step_1s]
            dp_gt = p_gt[step_1s:] - p_gt[:-step_1s]
            rpe_errs_list.append(dp_hat - dp_gt)

    if valid_eps == 0:
        return {"episodes": 0, "frames": 0}

    ve = np.concatenate(vel_errs_list, axis=0)
    vc = np.concatenate(vel_covs_list, axis=0)
    pe = np.concatenate(pos_errs_list, axis=0)
    pc = np.concatenate(pos_covs_list, axis=0)
    rpe_arr = np.concatenate(rpe_errs_list, axis=0) if rpe_errs_list else np.empty((0, 3), dtype=np.float64)

    vel_rmse = float(np.sqrt(np.mean(np.sum(ve ** 2, axis=-1))))
    vel_mae = float(np.mean(np.abs(ve)))
    vel_bias_norm = float(np.linalg.norm(np.mean(ve, axis=0)))
    vel_nees = _solve_nees_3d(ve, vc)
    vel_rms_std = float(np.sqrt(np.mean(np.trace(vc, axis1=-2, axis2=-1))))
    ve_norm = np.linalg.norm(ve, axis=-1)
    vs_norm = np.sqrt(np.maximum(np.trace(vc, axis1=-2, axis2=-1), 1e-10))
    v_spear = float(spearmanr(ve_norm, vs_norm).statistic) if np.std(ve_norm) > 1e-8 and np.std(vs_norm) > 1e-8 else 0.0

    ate_rmse = float(np.sqrt(np.mean(np.sum(pe ** 2, axis=-1))))
    ate_xy_rmse = float(np.sqrt(np.mean(np.sum(pe[:, :2] ** 2, axis=-1))))
    rpe_1s = float(np.sqrt(np.mean(np.sum(rpe_arr ** 2, axis=-1)))) if len(rpe_arr) else 0.0
    drift_pct = (100.0 * total_end_drift / total_path) if total_path > 0.1 else 0.0

    pos_nees = _solve_nees_3d(pe, pc)
    pos_rms_std = float(np.sqrt(np.mean(np.trace(pc, axis1=-2, axis2=-1))))
    pe_norm = np.linalg.norm(pe, axis=-1)
    ps_norm = np.sqrt(np.maximum(np.trace(pc, axis1=-2, axis2=-1), 1e-10))
    p_spear = float(spearmanr(pe_norm, ps_norm).statistic) if np.std(pe_norm) > 1e-8 and np.std(ps_norm) > 1e-8 else 0.0

    res = {
        "episodes": valid_eps,
        "frames": int(len(ve)),
        "vel_rmse": round(vel_rmse, 5),
        "vel_mae": round(vel_mae, 5),
        "vel_bias_norm_world": round(vel_bias_norm, 5),
        "vel_nees_3d": round(float(np.mean(vel_nees)), 4),
        "vel_cov_95": round(float(np.mean(vel_nees <= chi2_95_3d)), 4),
        "vel_std_over_err_ratio": round(vel_rms_std / max(vel_rmse, 1e-8), 4),
        "vel_spearman": round(0.0 if np.isnan(v_spear) else v_spear, 4),
        "ate_rmse_m": round(ate_rmse, 5),
        "ate_xy_rmse_m": round(ate_xy_rmse, 5),
        "rpe_1s_m": round(rpe_1s, 5),
        "drift_pct": round(drift_pct, 4),
        "pos_nees_3d": round(float(np.mean(pos_nees)), 4),
        "pos_cov_95": round(float(np.mean(pos_nees <= chi2_95_3d)), 4),
        "pos_std_over_err_ratio": round(pos_rms_std / max(ate_rmse, 1e-8), 4),
        "pos_spearman": round(0.0 if np.isnan(p_spear) else p_spear, 4),
    }
    if ba_errs_list:
        ba_err_arr = np.stack(ba_errs_list, axis=0)
        res["ba_err_rmse"] = round(float(np.sqrt(np.mean(np.sum(ba_err_arr ** 2, axis=-1)))), 5)
    return res


def _build_filter(mode: str, dt: float) -> Any:
    """按模式名实例化对应滤波器核心。"""
    if mode == "joint_6d":
        return JointPvEkf6D(dt=dt)
    if mode == "tight_9d_pure":
        return TightCoupledEkf9D(dt=dt, use_da_imu_feedforward=False)
    if mode == "tight_9d_res":
        return TightCoupledEkf9D(dt=dt, use_da_imu_feedforward=True)
    if mode == "tight_12d_ou":
        return ColoredSlipEkf12D(dt=dt, use_da_imu_feedforward=True)
    raise ValueError(f"不支持的滤波模式: {mode}")


def _step_filter(
    ekf: Any,
    ep: dict[str, np.ndarray],
    t: int,
    rot_wb: np.ndarray,
    cov_scale: float,
    meas_corr_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """统一分派单步滤波器更新，返回 (p_w, v_w, b_a, P_pp, P_vv)。"""
    if isinstance(ekf, JointPvEkf6D):
        pw, vw, ppp, pvv = ekf.step(
            ep["acc"][t], ep["pg"][t], ep["da_imu"][t], ep["log_q_imu"][t],
            ep["v_leg"][t], ep["dv_legs"][t], ep["log_r_legs"][t], ep["log_r_zupt"][t],
            rot_wb, cov_scale=cov_scale, meas_corr_scale=meas_corr_scale,
        )
        return pw, vw, np.zeros(3, dtype=np.float64), ppp, pvv
    return ekf.step(
        ep["acc"][t], ep["pg"][t], ep["log_q_imu"][t],
        ep["v_leg"][t], ep["dv_legs"][t], ep["log_r_legs"][t], ep["log_r_zupt"][t],
        rot_wb, da_imu_b=ep["da_imu"][t], cov_scale=cov_scale, meas_corr_scale=meas_corr_scale,
    )


def _evaluate_short_window_deltas(
    raw_episodes: list[dict[str, np.ndarray]],
    mode: str,
    dt: float = 0.02,
    burn_in: int = 4,
    window_steps: int = 5,
    meas_corr_scale: float = 1.0,
) -> dict[str, float]:
    """评估 0.1 s（5 步）短窗相对位移误差与 NEES，修正最短序列边界条件并逐序列读取 cov_scale。"""
    chi2_95_3d = 7.814727903251179
    dp_errs_all: list[np.ndarray] = []
    dp_covs_all: list[np.ndarray] = []

    for ep in raw_episodes:
        T = len(ep["acc"])
        if T < burn_in + window_steps + 1:
            continue
        rot_wb_seq = quat_wxyz_to_rot_wb(ep["quat_wxyz"])
        cov_scale = float(ep["cov_scale"])
        ekf = _build_filter(mode, dt=dt)

        t_anchor = burn_in
        for t in range(T):
            _step_filter(ekf, ep, t, rot_wb_seq[t], cov_scale, meas_corr_scale)
            if t == burn_in:
                ekf.reset_window_position(ep["pos_gt"][t])
                t_anchor = t
            elif t > burn_in and (t - t_anchor) == window_steps:
                dp_pred = ekf.x[:3] - ep["pos_gt"][t_anchor]
                dp_gt = ep["pos_gt"][t] - ep["pos_gt"][t_anchor]
                dp_errs_all.append(dp_pred - dp_gt)
                dp_covs_all.append(ekf.P[:3, :3].copy())
                ekf.reset_window_position(ep["pos_gt"][t])
                t_anchor = t

    if not dp_errs_all:
        return {"windows": 0, "dp_rmse_m": 0.0, "dp_nees_3d": 0.0, "dp_cov_95": 0.0, "dp_std_over_err": 0.0}

    errs = np.stack(dp_errs_all, axis=0)
    covs = np.stack(dp_covs_all, axis=0)
    nees = _solve_nees_3d(errs, covs)
    stds = np.sqrt(np.maximum(np.trace(covs, axis1=-2, axis2=-1), 1e-12))
    enorms = np.linalg.norm(errs, axis=-1)
    return {
        "windows": int(len(errs)),
        "dp_rmse_m": round(float(np.sqrt(np.mean(np.sum(errs ** 2, axis=-1)))), 6),
        "dp_nees_3d": round(float(np.mean(nees)), 4),
        "dp_cov_95": round(float(np.mean(nees <= chi2_95_3d)), 4),
        "dp_std_over_err": round(float(np.median(stds / np.maximum(enorms, 1e-6))), 4),
    }


def extract_v3_raw_outputs_torch(
    observer: Any,
    episodes: list[dict[str, np.ndarray]],
    device: str = "cuda:0",
    batch_size: int = 128,
) -> list[dict[str, np.ndarray]]:
    """按 batch 提取 V3 观测器全量原始观测与基线 3x3 预测（仅函数内延迟导入 torch）。"""
    import torch

    if not episodes:
        return []
    observer.eval()
    cov_scale = float(observer.cov_temp.detach().cpu().item()) if hasattr(observer, "cov_temp") else 1.0
    max_len = max(len(ep["phys"]) for ep in episodes)
    results: list[dict[str, np.ndarray]] = []

    with torch.no_grad():
        for start in range(0, len(episodes), batch_size):
            chunk = episodes[start : start + batch_size]
            bsz = len(chunk)
            phys_b = torch.zeros(bsz, max_len, chunk[0]["phys"].shape[-1], device=device)
            moe_b = torch.zeros(bsz, max_len, chunk[0]["moe"].shape[-1], device=device)
            acc_b = torch.zeros(bsz, max_len, 3, device=device)
            gyro_b = torch.zeros(bsz, max_len, 3, device=device)
            pg_b = torch.zeros(bsz, max_len, 3, device=device)
            v_leg_b = torch.zeros(bsz, max_len, 4, 3, device=device)
            for i, ep in enumerate(chunk):
                L = len(ep["phys"])
                phys_b[i, :L] = torch.as_tensor(ep["phys"], dtype=torch.float32, device=device)
                moe_b[i, :L] = torch.as_tensor(ep["moe"], dtype=torch.float32, device=device)
                acc_b[i, :L] = torch.as_tensor(ep["acc"], dtype=torch.float32, device=device)
                gyro_b[i, :L] = torch.as_tensor(ep["gyro"], dtype=torch.float32, device=device)
                pg_b[i, :L] = torch.as_tensor(ep["pg"], dtype=torch.float32, device=device)
                v_leg_b[i, :L] = torch.as_tensor(ep["v_leg"], dtype=torch.float32, device=device)

            out = observer(phys_b, acc_b, gyro_b, pg_b, v_leg_b, moe=moe_b)
            vel_np = out["vel_body"].detach().cpu().numpy()
            cov_np = out["cov_mat"].detach().cpu().numpy()
            var_np = out["var_vel"].detach().cpu().numpy()
            lr_legs_np = out["log_r_legs"].detach().cpu().numpy()
            dv_legs_np = out["dv_legs"].detach().cpu().numpy()
            lr_zupt_np = out["log_r_zupt"].detach().cpu().numpy()
            lq_imu_np = out["log_q_imu"].detach().cpu().numpy()
            da_imu_np = out["da_imu"].detach().cpu().numpy()

            for i, ep in enumerate(chunk):
                L = len(ep["phys"])
                rec = {
                    "acc": ep["acc"],
                    "gyro": ep["gyro"],
                    "pg": ep["pg"],
                    "v_leg": ep["v_leg"],
                    "v_gt": ep["v_gt"],
                    "pos_gt": ep["pos_gt"],
                    "quat_wxyz": ep["quat_wxyz"],
                    "terrain": ep.get("terrain", "unknown"),
                    "v3_vel_body": vel_np[i, :L],
                    "v3_cov_body": cov_np[i, :L],
                    "v3_var_body": var_np[i, :L],
                    "log_r_legs": lr_legs_np[i, :L],
                    "dv_legs": dv_legs_np[i, :L],
                    "log_r_zupt": lr_zupt_np[i, :L],
                    "log_q_imu": lq_imu_np[i, :L],
                    "da_imu": da_imu_np[i, :L],
                    "cov_scale": np.array(cov_scale, dtype=np.float64),
                }
                if "ba_gt" in ep and ep["ba_gt"] is not None:
                    rec["ba_gt"] = ep["ba_gt"]
                results.append(rec)
    return results


def _run_filter_on_raw_episode(
    ep: dict[str, np.ndarray],
    mode: str,
    dt: float = 0.02,
    burn_in: int = 4,
    meas_corr_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    """在单条原始特征序列上运行指定滤波模式，返回完整世界系轨线。"""
    T = len(ep["acc"])
    rot_wb_seq = quat_wxyz_to_rot_wb(ep["quat_wxyz"])
    v_gt_world = np.einsum("tij,tj->ti", rot_wb_seq, ep["v_gt"])
    cov_scale = float(ep["cov_scale"])
    ekf = _build_filter(mode, dt=dt)

    pos_pred = np.zeros((T, 3), dtype=np.float64)
    vel_pred_w = np.zeros((T, 3), dtype=np.float64)
    pos_cov = np.zeros((T, 3, 3), dtype=np.float64)
    vel_cov_w = np.zeros((T, 3, 3), dtype=np.float64)
    ba_hist = np.zeros((T, 3), dtype=np.float64)

    for t in range(T):
        pw, vw, ba, ppp, pvv = _step_filter(ekf, ep, t, rot_wb_seq[t], cov_scale, meas_corr_scale)
        if t == burn_in:
            ekf.reset_window_position(ep["pos_gt"][burn_in])
            pw = ekf.x[:3].copy()
            ppp = ekf.P[:3, :3].copy()
        pos_pred[t] = pw
        vel_pred_w[t] = vw
        pos_cov[t] = ppp
        vel_cov_w[t] = pvv
        ba_hist[t] = ba

    return {
        "pos_pred": pos_pred,
        "pos_gt": np.asarray(ep["pos_gt"], dtype=np.float64),
        "pos_cov": pos_cov,
        "vel_pred": vel_pred_w,
        "vel_gt": v_gt_world,
        "vel_cov": vel_cov_w,
        "ba_hist": ba_hist,
        "ba_gt": ep.get("ba_gt"),
    }


def evaluate_joint_ekf_suite(
    raw_episodes: list[dict[str, np.ndarray]],
    dt: float = 0.02,
    burn_in: int = 4,
    meas_corr_scales: tuple[float, ...] = (1.0, 4.0),
) -> dict[str, Any]:
    """统一评测基线 3x3（含独立留出 Bartlett 校准）、6D 联合 EKF、9D 紧耦合与 12D-OU 滤波。"""
    base_eps = []
    vel_errs_all = []
    for ep in raw_episodes:
        var_v = ep.get("v3_var_body")
        if var_v is None:
            var_v = np.clip(np.diagonal(ep["v3_cov_body"], axis1=-2, axis2=-1), 1e-7, None)
        base_eps.append(
            {
                "vel_pred": ep["v3_vel_body"],
                "vel_gt": ep["v_gt"],
                "var_vel": var_v,
                "cov_mat": ep.get("v3_cov_body"),
                "pos_gt": ep["pos_gt"],
                "quat_wxyz": ep["quat_wxyz"],
                "terrain": ep.get("terrain", "unknown"),
            }
        )
        if len(ep["v3_vel_body"]) > burn_in + 6:
            vel_errs_all.append(ep["v3_vel_body"][burn_in:] - ep["v_gt"][burn_in:])

    # 同世界系计算 3x3 基线均值偏差以便严格对齐对比
    v3_world_bias_list = []
    for ep in raw_episodes:
        if len(ep["v3_vel_body"]) <= burn_in + 8:
            continue
        rseq = quat_wxyz_to_rot_wb(ep["quat_wxyz"][burn_in:])
        vw_p = np.einsum("tij,tj->ti", rseq, ep["v3_vel_body"][burn_in:])
        vw_g = np.einsum("tij,tj->ti", rseq, ep["v_gt"][burn_in:])
        v3_world_bias_list.append(vw_p - vw_g)
    v3_world_bias_norm = round(
        float(np.linalg.norm(np.mean(np.concatenate(v3_world_bias_list, axis=0), axis=0))), 5
    ) if v3_world_bias_list else 0.0

    # 按前后半数回合拆分标定集与测试集，避免样本内 Bartlett 乐观偏差
    mid = max(1, len(base_eps) // 2)
    cal_errs = [np.asarray(ep["vel_pred"][burn_in:] - ep["vel_gt"][burn_in:], dtype=np.float64) for ep in base_eps[:mid] if len(ep["vel_pred"]) > burn_in + 6]
    corr_cal_split = estimate_error_corr_time(cal_errs, dt=dt, max_lag=25) if cal_errs else {"corr_factor": 1.0, "corr_time_s": dt}
    heldout_report = evaluate_trajectory_metrics(base_eps[mid:], dt=dt, corr_time_s=corr_cal_split["corr_time_s"], burn_in=burn_in)

    corr_cal_all = estimate_error_corr_time(vel_errs_all, dt=dt, max_lag=25)
    all_report = evaluate_trajectory_metrics(base_eps, dt=dt, corr_time_s=corr_cal_all["corr_time_s"], burn_in=burn_in)
    baseline_overall = dict(all_report["overall"])
    baseline_overall["vel_bias_norm_world"] = v3_world_bias_norm

    out: dict[str, Any] = {
        "corr_cal_all": corr_cal_all,
        "corr_cal_split": corr_cal_split,
        "baseline_3d": baseline_overall,
        "baseline_3d_heldout": heldout_report["overall"],
        "approaches": {},
    }

    # 1) 全部 4 种模型在纯物理零倍乘（r_scale=1.0）下运行，凸显 12D-OU 原生优势
    # 2) 其他敏感度倍率（如 4.0）运行于 6D 与 9D_res 作量化参照
    eval_specs: list[tuple[str, float, str]] = [
        ("joint_6d", 1.0, "joint_6d"),
        ("tight_9d_pure", 1.0, "tight_9d_pure"),
        ("tight_9d_res", 1.0, "tight_9d_res"),
        ("tight_12d_ou", 1.0, "tight_12d_ou"),
    ]
    for scale in meas_corr_scales:
        if abs(scale - 1.0) < 1e-6:
            continue
        eval_specs.append(("joint_6d", scale, f"joint_6d_rscale_{scale:g}"))
        eval_specs.append(("tight_9d_res", scale, f"tight_9d_res_rscale_{scale:g}"))

    for mode, scale, key in eval_specs:
        ep_res = [
            _run_filter_on_raw_episode(
                ep, mode=mode, dt=dt, burn_in=burn_in, meas_corr_scale=scale
            )
            for ep in raw_episodes
        ]
        traj_m = _compute_direct_pos_metrics(ep_res, dt=dt, burn_in=burn_in)
        win_m = _evaluate_short_window_deltas(
            raw_episodes,
            mode=mode,
            dt=dt,
            burn_in=burn_in,
            window_steps=5,
            meas_corr_scale=scale,
        )
        ba_final_rms = round(float(np.sqrt(np.mean([np.sum(r["ba_hist"][-1] ** 2) for r in ep_res]))), 5)
        out["approaches"][key] = {
            "trajectory": traj_m,
            "window_0.1s": win_m,
            "ba_final_rms": ba_final_rms,
        }

    return out


def evaluate_lidar_blackout_suite(
    raw_episodes: list[dict[str, np.ndarray]],
    dt: float = 0.02,
    burn_in: int = 4,
    lidar_every_steps: int = 5,
    lidar_std_m: float = 0.03,
    blackout_start_s: float = 1.5,
    blackout_end_s: float = 3.5,
    seed: int = 20261205,
) -> dict[str, Any]:
    """公平对比真松耦合（只送 0.1 s 相对位移）、共享位置 6D、9D 紧耦合与 12D-OU 紧耦合在盲区下的表现。"""
    rng = np.random.default_rng(seed)
    r_lidar = (lidar_std_m ** 2) * _EYE3
    chi2_95_3d = 7.814727903251179

    blk_start = int(round(blackout_start_s / dt))
    blk_end = int(round(blackout_end_s / dt))
    rec_end = min(blk_end + int(round(0.5 / dt)), blk_end + 25)
    long_eps = [ep for ep in raw_episodes if len(ep["acc"]) >= rec_end]
    if not long_eps:
        return {"episodes": 0}

    def _summarize(
        all_e: list[np.ndarray],
        all_c: list[np.ndarray],
        blk_e: list[np.ndarray],
        blk_c: list[np.ndarray],
        rec_e: list[np.ndarray],
        end_e: list[float],
        ba_e: list[np.ndarray],
    ) -> dict[str, Any]:
        err_cat = np.concatenate(all_e, axis=0)
        cov_cat = np.concatenate(all_c, axis=0)
        blk_cat = np.concatenate(blk_e, axis=0)
        blk_cov_cat = np.concatenate(blk_c, axis=0)
        rec_cat = np.concatenate(rec_e, axis=0)
        nees_all = _solve_nees_3d(err_cat, cov_cat)
        nees_blk = _solve_nees_3d(blk_cat, blk_cov_cat)
        summary: dict[str, Any] = {
            "ate_all_m": round(float(np.sqrt(np.mean(np.sum(err_cat ** 2, axis=-1)))), 5),
            "ate_blackout_m": round(float(np.sqrt(np.mean(np.sum(blk_cat ** 2, axis=-1)))), 5),
            "ate_recovery_0.5s_m": round(float(np.sqrt(np.mean(np.sum(rec_cat ** 2, axis=-1)))), 5),
            "blackout_end_err_m": round(float(np.mean(end_e)), 5),
            "all_pos_nees_3d": round(float(np.mean(nees_all)), 4),
            "all_pos_cov_95": round(float(np.mean(nees_all <= chi2_95_3d)), 4),
            "blackout_pos_nees_3d": round(float(np.mean(nees_blk)), 4),
            "blackout_pos_cov_95": round(float(np.mean(nees_blk <= chi2_95_3d)), 4),
        }
        if ba_e:
            ba_arr = np.stack(ba_e, axis=0)
            summary["ba_err_rmse"] = round(float(np.sqrt(np.mean(np.sum(ba_arr ** 2, axis=-1)))), 5)
        return summary

    names = ("true_loose_6d_odom_lidar", "shared_pos_6d_lidar", "tight_9d_res_lidar", "tight_12d_ou_lidar")
    stats: dict[str, dict[str, list[Any]]] = {
        k: {"all_e": [], "all_c": [], "blk_e": [], "blk_c": [], "rec_e": [], "end_e": [], "ba_e": []}
        for k in names
    }

    for ep in long_eps:
        T = len(ep["acc"])
        rot_wb_seq = quat_wxyz_to_rot_wb(ep["quat_wxyz"])
        cov_scale = float(ep["cov_scale"])
        lidar_noise = rng.normal(0.0, lidar_std_m, size=(T, 3))

        # 1) 真松耦合：前端 6D 独立运行在 0.1 s 增量窗内，全局 3D 融合器直接叠加完整 PSD 增量协方差，不反向修改前端速度
        ekf_loose_front = JointPvEkf6D(dt=dt)
        p_win_anchor = np.zeros(3, dtype=np.float64)
        P_win_anchor = np.eye(3, dtype=np.float64) * 1e-8

        # 2-4) 全状态共享位置 6D、9D 紧耦合、12D-OU 紧耦合
        ekf6_shared = JointPvEkf6D(dt=dt)
        ekf9_res = TightCoupledEkf9D(dt=dt, use_da_imu_feedforward=True)
        ekf12_ou = ColoredSlipEkf12D(dt=dt, use_da_imu_feedforward=True)

        p_buf = {k: np.zeros((T, 3), dtype=np.float64) for k in names}
        c_buf = {k: np.zeros((T, 3, 3), dtype=np.float64) for k in names}

        for t in range(T):
            ekf_loose_front.step(
                ep["acc"][t], ep["pg"][t], ep["da_imu"][t], ep["log_q_imu"][t],
                ep["v_leg"][t], ep["dv_legs"][t], ep["log_r_legs"][t], ep["log_r_zupt"][t],
                rot_wb_seq[t], cov_scale=cov_scale,
            )
            ekf6_shared.step(
                ep["acc"][t], ep["pg"][t], ep["da_imu"][t], ep["log_q_imu"][t],
                ep["v_leg"][t], ep["dv_legs"][t], ep["log_r_legs"][t], ep["log_r_zupt"][t],
                rot_wb_seq[t], cov_scale=cov_scale,
            )
            ekf9_res.step(
                ep["acc"][t], ep["pg"][t], ep["log_q_imu"][t],
                ep["v_leg"][t], ep["dv_legs"][t], ep["log_r_legs"][t], ep["log_r_zupt"][t],
                rot_wb_seq[t], da_imu_b=ep["da_imu"][t], cov_scale=cov_scale,
            )
            ekf12_ou.step(
                ep["acc"][t], ep["pg"][t], ep["log_q_imu"][t],
                ep["v_leg"][t], ep["dv_legs"][t], ep["log_r_legs"][t], ep["log_r_zupt"][t],
                rot_wb_seq[t], da_imu_b=ep["da_imu"][t], cov_scale=cov_scale,
            )

            if t == burn_in:
                anchor = np.asarray(ep["pos_gt"][burn_in], dtype=np.float64)
                p_win_anchor = anchor.copy()
                P_win_anchor = np.eye(3, dtype=np.float64) * 1e-8
                ekf_loose_front.reset_window_position(np.zeros(3, dtype=np.float64))
                ekf6_shared.reset_window_position(anchor)
                ekf9_res.reset_window_position(anchor)
                ekf12_ou.reset_window_position(anchor)
                p_loose_cur = p_win_anchor.copy()
                P_loose_cur = P_win_anchor.copy()
            elif t > burn_in:
                p_loose_cur = p_win_anchor + ekf_loose_front.x[:3]
                P_loose_cur = P_win_anchor + ekf_loose_front.P[:3, :3]
                P_loose_cur = 0.5 * (P_loose_cur + P_loose_cur.T)
                if (t - burn_in) % lidar_every_steps == 0:
                    # 窗末交接增量并清零前端局部原点；严禁把后续 LiDAR 残差回写前端状态
                    p_win_anchor = p_loose_cur.copy()
                    P_win_anchor = P_loose_cur.copy()
                    ekf_loose_front.reset_window_position(np.zeros(3, dtype=np.float64))
            else:
                p_loose_cur = ekf_loose_front.x[:3].copy()
                P_loose_cur = ekf_loose_front.P[:3, :3].copy()

            in_blackout = blk_start <= t < blk_end
            has_lidar = (t > burn_in) and (not in_blackout) and ((t - burn_in) % lidar_every_steps == 0)
            if has_lidar:
                p_lidar = np.asarray(ep["pos_gt"][t], dtype=np.float64) + lidar_noise[t]
                # 真松耦合：仅更新全局位置融合器，绝不触碰 ekf_loose_front
                s_l = P_win_anchor + r_lidar + 1e-12 * _EYE3
                k_l = np.linalg.solve(s_l.T, P_win_anchor.T).T
                p_win_anchor = p_win_anchor + k_l @ (p_lidar - p_win_anchor)
                ikh_l = _EYE3 - k_l
                P_win_anchor = ikh_l @ P_win_anchor @ ikh_l.T + k_l @ r_lidar @ k_l.T
                P_win_anchor = 0.5 * (P_win_anchor + P_win_anchor.T)
                p_loose_cur = p_win_anchor.copy()
                P_loose_cur = P_win_anchor.copy()

                ekf6_shared.update_position(p_lidar, r_lidar)
                ekf9_res.update_position(p_lidar, r_lidar)
                ekf12_ou.update_position(p_lidar, r_lidar)

            p_buf["true_loose_6d_odom_lidar"][t] = p_loose_cur
            c_buf["true_loose_6d_odom_lidar"][t] = P_loose_cur
            p_buf["shared_pos_6d_lidar"][t] = ekf6_shared.x[:3]
            c_buf["shared_pos_6d_lidar"][t] = ekf6_shared.P[:3, :3]
            p_buf["tight_9d_res_lidar"][t] = ekf9_res.x[:3]
            c_buf["tight_9d_res_lidar"][t] = ekf9_res.P[:3, :3]
            p_buf["tight_12d_ou_lidar"][t] = ekf12_ou.x[:3]
            c_buf["tight_12d_ou_lidar"][t] = ekf12_ou.P[:3, :3]

        sl_all = slice(burn_in + 1, T)
        sl_blk = slice(blk_start, blk_end)
        sl_rec = slice(blk_end, min(rec_end, T))
        for k in names:
            err_ep = p_buf[k] - np.asarray(ep["pos_gt"], dtype=np.float64)
            stats[k]["all_e"].append(err_ep[sl_all])
            stats[k]["all_c"].append(c_buf[k][sl_all])
            stats[k]["blk_e"].append(err_ep[sl_blk])
            stats[k]["blk_c"].append(c_buf[k][sl_blk])
            stats[k]["rec_e"].append(err_ep[sl_rec])
            stats[k]["end_e"].append(float(np.linalg.norm(err_ep[blk_end - 1])))

        if ep.get("ba_gt") is not None:
            ba_true = np.asarray(ep["ba_gt"][-1], dtype=np.float64)
            stats["tight_9d_res_lidar"]["ba_e"].append(ekf9_res.x[6:9] - ba_true)
            stats["tight_12d_ou_lidar"]["ba_e"].append(ekf12_ou.x[6:9] - ba_true)

    return {
        "episodes": len(long_eps),
        "blackout_window_s": [blackout_start_s, blackout_end_s],
        "lidar_hz": 1.0 / (lidar_every_steps * dt),
        "lidar_std_m": lidar_std_m,
        "methods": {
            k: _summarize(
                v["all_e"], v["all_c"], v["blk_e"], v["blk_c"], v["rec_e"], v["end_e"], v["ba_e"]
            )
            for k, v in stats.items()
        },
    }
