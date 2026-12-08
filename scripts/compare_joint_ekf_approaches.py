#!/usr/bin/env python3
"""对比 3x3 基线、6D 联合 EKF、9D 紧耦合（完整 Q_b）与 12D-OU 有色滑移滤波及公平盲区测试。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from embodied_navigation.localization_mapping.proprio_observer.fk_ekf_observer import (
    MOE_DIM,
    PHYS_DIM,
    build_fk_ekf_observer,
    build_phys_features_torch,
)
from embodied_navigation.localization_mapping.proprio_observer.go2_kinematics import (
    go2_leg_fk_velocity_np,
)
from embodied_navigation.localization_mapping.proprio_observer.joint_ekf_eval import (
    evaluate_joint_ekf_suite,
    evaluate_lidar_blackout_suite,
    extract_v3_raw_outputs_torch,
)
from embodied_navigation.robot.unitree.robogauge.contract import QDEFAULT, go2hv_torque
from embodied_navigation.simulation.proprio_rl_env import (
    ProprioRlVectorEnv,
    build_moe_features,
    reconstruct_projected_gravity,
    stratified_terrain_split,
)


def _load_offline_v2_episodes(dataset_dir: str, use_moe: bool = True) -> list[dict[str, np.ndarray]]:
    """读取 V2 离线验证集（53 条未见轨迹）原始物理特征序列。"""
    root = Path(dataset_dir)
    records = []
    for path in sorted(root.glob("*/episode.json")):
        if path.parent.name.startswith(".partial-"):
            continue
        meta = json.loads(path.read_text())
        if meta["frames"] >= 40:
            records.append(meta)
    _, val_ids = stratified_terrain_split(records, 0.2, 20261204)
    rec_map = {r["episode_id"]: r for r in records}
    qdef_np = QDEFAULT.astype(np.float32)

    episodes: list[dict[str, np.ndarray]] = []
    for eid in val_ids:
        ep_dir = root / eid
        feat = np.load(ep_dir / "features.npy")
        v_gt = np.load(ep_dir / "vel_body.npy")
        pos_gt = np.load(ep_dir / "pos_world.npy")
        quat_wxyz = np.load(ep_dir / "quat_wxyz.npy")
        pg_path = ep_dir / "projected_gravity.npy"
        pg = np.load(pg_path) if pg_path.is_file() else reconstruct_projected_gravity(quat_wxyz)

        acc, gyro = feat[:, 0:3], feat[:, 3:6]
        q, qd, act, cmd = feat[:, 6:18], feat[:, 18:30], feat[:, 30:42], feat[:, 42:45]
        p_foot, v_leg = go2_leg_fk_velocity_np(q, qd, gyro, pg)
        _, _, _, tau_est = go2hv_torque(qdef_np + 0.25 * act, q, qd)
        tau_proxy = (tau_est / 23.4).astype(np.float32)

        if use_moe and (ep_dir / "policy_latent.npy").is_file() and (ep_dir / "policy_gates.npy").is_file():
            moe_np = build_moe_features(
                np.load(ep_dir / "policy_latent.npy"), np.load(ep_dir / "policy_gates.npy")
            )
        else:
            moe_np = np.zeros((len(feat), MOE_DIM), dtype=np.float32)

        with torch.no_grad():
            q_off = torch.as_tensor(qdef_np).view(1, 1, 12)
            phys = build_phys_features_torch(
                torch.as_tensor(acc).unsqueeze(0),
                torch.as_tensor(gyro).unsqueeze(0),
                torch.as_tensor(pg).unsqueeze(0),
                torch.as_tensor(q).unsqueeze(0) - q_off,
                torch.as_tensor(qd).unsqueeze(0),
                torch.as_tensor(tau_proxy).unsqueeze(0),
                torch.as_tensor(cmd).unsqueeze(0),
                torch.as_tensor(p_foot).unsqueeze(0),
                torch.as_tensor(v_leg).unsqueeze(0),
            )[0].numpy()

        episodes.append(
            {
                "phys": phys,
                "moe": moe_np,
                "acc": acc.astype(np.float32),
                "gyro": gyro.astype(np.float32),
                "pg": pg.astype(np.float32),
                "v_leg": v_leg.astype(np.float32),
                "v_gt": v_gt.astype(np.float32),
                "pos_gt": pos_gt.astype(np.float32),
                "quat_wxyz": quat_wxyz.astype(np.float32),
                "terrain": str(rec_map[eid]["terrain"]),
            }
        )
    return episodes


def _collect_online_raw_episodes(
    num_envs: int,
    eval_envs: int,
    chunks: int,
    chunk_len: int,
    difficulty: float,
    device: str,
) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    """从 Isaac Lab 纯 GPU 仿真收集严格按观测采样时戳对齐的无中断轨迹，并回传质量 DR 核验。"""
    env = ProprioRlVectorEnv(num_envs=num_envs, eval_envs=eval_envs, seed=20261205, device=device)
    env.collect_chunk(chunk_len=32, difficulty=0.5, eval_difficulty=difficulty)

    eval_slice = slice(env.train_count, env.num_envs)
    terrains = env.terrains[env.train_count :]
    keys = (
        "phys",
        "moe",
        "acc",
        "gyro",
        "pg",
        "v_leg",
        "obs_v_gt",
        "obs_pos_world",
        "obs_quat_wxyz",
        "obs_accel_bias",
        "valid",
    )
    cat: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    for _ in range(chunks):
        c = env.collect_chunk(chunk_len=chunk_len, difficulty=0.7, eval_difficulty=difficulty)
        for k in keys:
            cat[k].append(c[k][eval_slice].detach().cpu().numpy())

    merged = {k: np.concatenate(v, axis=1) for k, v in cat.items()}
    episodes: list[dict[str, np.ndarray]] = []
    n_eval, seq_len = merged["valid"].shape
    for i in range(n_eval):
        # 仅切取 valid=True 的连续有效片段，彻底避免复位首帧在延迟队列中被双消费
        invalid_idx = np.flatnonzero(~merged["valid"][i]).tolist()
        bounds = [-1] + invalid_idx + [seq_len]
        for s_inv, e_inv in zip(bounds[:-1], bounds[1:]):
            a, b = s_inv + 1, e_inv
            if b - a >= 24:
                episodes.append(
                    {
                        "phys": merged["phys"][i, a:b],
                        "moe": merged["moe"][i, a:b],
                        "acc": merged["acc"][i, a:b],
                        "gyro": merged["gyro"][i, a:b],
                        "pg": merged["pg"][i, a:b],
                        "v_leg": merged["v_leg"][i, a:b],
                        "v_gt": merged["obs_v_gt"][i, a:b],
                        "pos_gt": merged["obs_pos_world"][i, a:b],
                        "quat_wxyz": merged["obs_quat_wxyz"][i, a:b],
                        "ba_gt": merged["obs_accel_bias"][i, a:b],
                        "terrain": terrains[i],
                    }
                )
    mass_info = {
        "mass_dr_verified": bool(getattr(env, "mass_dr_verified", False)),
        "mass_dr_stats": dict(getattr(env, "mass_dr_stats", {})),
    }
    return episodes, mass_info


def main() -> None:
    parser = argparse.ArgumentParser(description="对比 3x3 基线、6D 联合 EKF、9D 紧耦合与 12D-OU 滤波")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--offline-dataset", default="")
    parser.add_argument("--run-online-eval", action="store_true")
    parser.add_argument("--online-envs", type=int, default=300)
    parser.add_argument("--eval-envs", type=int, default=256)
    parser.add_argument("--chunks", type=int, default=4)
    parser.add_argument("--chunk-len", type=int, default=64)
    parser.add_argument("--difficulty", type=float, default=0.75)
    parser.add_argument("--meas-corr-scales", default="1.0,4.0")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scales = tuple(float(s.strip()) for s in args.meas_corr_scales.split(",") if s.strip())

    launcher = None
    if args.run_online_eval:
        from isaaclab.app import AppLauncher

        launcher = AppLauncher(headless=True, device=args.device)

    try:
        observer = build_fk_ekf_observer(phys_dim=PHYS_DIM, moe_dim=MOE_DIM, hidden_dim=128, use_moe=True)
        state_dict = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
        observer.load_state_dict(state_dict)
        observer.to(args.device)
        observer.eval()

        report: dict[str, Any] = {
            "checkpoint": str(args.checkpoint),
            "cov_temp": float(observer.cov_temp.detach().cpu().item()),
            "meas_corr_scales": list(scales),
        }

        if args.offline_dataset:
            v2_eps = _load_offline_v2_episodes(args.offline_dataset, use_moe=True)
            v2_raw = extract_v3_raw_outputs_torch(observer, v2_eps, device=args.device)
            report["offline_v2"] = {
                "joint_suite": evaluate_joint_ekf_suite(v2_raw, meas_corr_scales=scales),
                "lidar_blackout": evaluate_lidar_blackout_suite(v2_raw),
            }

        if args.run_online_eval:
            on_eps, mass_info = _collect_online_raw_episodes(
                num_envs=args.online_envs,
                eval_envs=args.eval_envs,
                chunks=args.chunks,
                chunk_len=args.chunk_len,
                difficulty=args.difficulty,
                device=args.device,
            )
            on_raw = extract_v3_raw_outputs_torch(observer, on_eps, device=args.device)
            report["online_mass_dr"] = {
                **mass_info,
                "joint_suite": evaluate_joint_ekf_suite(on_raw, meas_corr_scales=scales),
                "lidar_blackout": evaluate_lidar_blackout_suite(on_raw),
            }

        out_path = out_dir / "compare_report.json"
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(json.dumps(report, indent=2, ensure_ascii=False))
    finally:
        if launcher is not None:
            launcher.app.close()


if __name__ == "__main__":
    main()
