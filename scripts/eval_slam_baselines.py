#!/usr/bin/env python3
"""面向多算法 LIO / VIO / 定位基线的统一轨迹评测与汇总 CLI。"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from embodied_navigation.localization_mapping.backend.baseline_benchmark import (
    aggregate_benchmark_table,
    associate_trajectories,
    align_umeyama_se3,
    apply_transform,
    evaluate_tum_against_gt,
    load_tum_trajectory,
    trajectory_type_for_algo,
    quats_xyzw_to_matrices,
    write_flat_csv,
)
from embodied_navigation.localization_mapping.backend.consistency_metrics import MountCalibration


def _signed_z_error(z_est_aligned: np.ndarray, z_gt: np.ndarray) -> np.ndarray:
    """带符号高程误差 e_z = z_est - z_gt；不得用绝对高度冒充漂移。"""
    return np.asarray(z_est_aligned, dtype=float) - np.asarray(z_gt, dtype=float)


def _align_plot_trajectory(
    est_t: np.ndarray, est_p: np.ndarray, est_q: np.ndarray,
    gt_t: np.ndarray, gt_p: np.ndarray, max_diff_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """绘图复用与评分相同的时间关联阈值及全程 SE(3) 对齐。"""
    est_idx, gt_idx = associate_trajectories(est_t, gt_t, max_diff_s=max_diff_s)
    if len(est_idx) < 3:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0,))
    r_ume, t_ume = align_umeyama_se3(est_p[est_idx], gt_p[gt_idx])
    p_aligned, _ = apply_transform(est_p[est_idx], est_q[est_idx], 1.0, r_ume, t_ume)
    return p_aligned, gt_p[gt_idx], est_t[est_idx] - gt_t[0]


def _clipping_label(
    algo: str, p_aligned: np.ndarray, gt_matched: np.ndarray,
    xy_lim: tuple[tuple[float, float], tuple[float, float]], z_limit_m: float, status: str,
) -> str:
    """按实际视图轴限标注裁剪；发散仅取评分记录，不与轻微裁剪混淆。"""
    if len(p_aligned) == 0:
        return f"{algo} (diverged)" if status == "diverged" else algo
    (x_min, x_max), (y_min, y_max) = xy_lim
    outside_xy = (
        np.any((p_aligned[:, 0] < x_min) | (p_aligned[:, 0] > x_max))
        | np.any((p_aligned[:, 1] < y_min) | (p_aligned[:, 1] > y_max))
    )
    outside_z = np.any(np.abs(_signed_z_error(p_aligned[:, 2], gt_matched[:, 2])) > z_limit_m)
    if not (outside_xy or outside_z):
        return f"{algo} (diverged)" if status == "diverged" else algo
    peak_offset_m = float(np.max(np.linalg.norm(p_aligned - gt_matched, axis=1)))
    state = "diverged / clipped" if status == "diverged" else "clipped"
    return f"{algo} — {state} (peak offset {peak_offset_m:.1f} m)"


def _save_dataset_plot(
    dataset: str, gt_path: Path, algo_tums: dict[str, Path], out_dir: Path,
    max_diff_s: float = 0.05, algo_statuses: dict[str, str] | None = None, calibration_path: Path | None = None,
    scoring_as_of_ns: int | None = None,
) -> str | None:
    """为同一数据集绘制多算法 XY 与带符号 Z 误差叠加图。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    gt_t, gt_p, _ = load_tum_trajectory(gt_path)
    if len(gt_t) < 2:
        return None

    calibration = (MountCalibration.read(calibration_path, dataset, truth_path=gt_path,
                                         test_interval_ns=(round(float(gt_t[0]) * 1e9), round(float(gt_t[-1]) * 1e9)),
                                         scoring_as_of_ns=scoring_as_of_ns) if calibration_path else None)
    fig, (ax_xy, ax_z) = plt.subplots(1, 2, figsize=(13, 5.5))
    ax_xy.plot(gt_p[:, 0], gt_p[:, 1], "k--", linewidth=1.6, label="GT", zorder=10)
    ax_z.plot(gt_t - gt_t[0], np.zeros(len(gt_t)), "k--", linewidth=1.5, label="GT e_z=0", zorder=10)

    z_span = float(gt_p[:, 2].max() - gt_p[:, 2].min())
    pad_z = max(0.5, 0.25 * z_span)
    x_span = float(gt_p[:, 0].max() - gt_p[:, 0].min())
    y_span = float(gt_p[:, 1].max() - gt_p[:, 1].min())
    pad_xy = max(2.0, 0.15 * max(x_span, y_span))
    xy_lim = (
        (float(gt_p[:, 0].min()) - pad_xy, float(gt_p[:, 0].max()) + pad_xy),
        (float(gt_p[:, 1].min()) - pad_xy, float(gt_p[:, 1].max()) + pad_xy),
    )
    for algo, tum_path in sorted(algo_tums.items()):
        est_t, est_p, est_q = load_tum_trajectory(tum_path)
        if calibration:
            est_t = est_t + calibration.time_offset_s
            est_p = est_p + quats_xyzw_to_matrices(est_q) @ calibration.T_sensor_body[:3, 3]
        p_aligned, gt_matched, elapsed_s = _align_plot_trajectory(
            est_t, est_p, est_q, gt_t, gt_p, max_diff_s=max_diff_s,
        )
        if len(p_aligned) < 3:
            continue
        label = _clipping_label(
            algo, p_aligned, gt_matched, xy_lim, z_limit_m=pad_z,
            status=(algo_statuses or {}).get(algo, "unknown"),
        )
        ax_xy.plot(p_aligned[:, 0], p_aligned[:, 1], linewidth=1.1, alpha=0.85, label=label)
        ax_z.plot(elapsed_s, _signed_z_error(p_aligned[:, 2], gt_matched[:, 2]), linewidth=1.1, alpha=0.85, label=label)

    ax_xy.set_title(f"{dataset} - XY Trajectory (Umeyama SE3)")
    ax_xy.set_xlabel("X (m)")
    ax_xy.set_ylabel("Y (m)")
    ax_xy.set_aspect("equal", adjustable="box")
    ax_xy.set_xlim(*xy_lim[0])
    ax_xy.set_ylim(*xy_lim[1])
    ax_xy.grid(True, alpha=0.3)
    ax_xy.legend(fontsize=8)

    ax_z.set_title(f"{dataset} - Z Drift Profile (signed error)")
    ax_z.set_xlabel("Time (s)")
    ax_z.set_ylabel("Z Error e_z (m)")
    ax_z.axhline(0.0, color="k", linestyle="--", linewidth=1.5)
    ax_z.set_ylim(-pad_z, pad_z)
    ax_z.grid(True, alpha=0.3)
    ax_z.legend(fontsize=8)

    fig.tight_layout()
    out_png = out_dir / f"{dataset}_overlay.png"
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    return out_png.name


def _run_single(args: argparse.Namespace) -> int:
    meta = json.loads(args.meta_json.read_text(encoding="utf-8")) if args.meta_json else {}
    rec = evaluate_tum_against_gt(
        args.est_tum,
        args.gt_tum,
        dataset=args.dataset,
        algo=args.algo,
        max_diff_s=args.max_diff_s,
        init_window_s=args.init_window_s,
        eval_sim3=args.eval_sim3,
        ate_rmse_diverged_m=args.ate_rmse_diverged_m,
        trajectory_type=args.trajectory_type or meta.get("trajectory_type") or trajectory_type_for_algo(args.algo),
        scoring_protocol=args.scoring_protocol, calibration_path=args.calibration, covariance_path=args.covariance,
        scoring_as_of_ns=args.scoring_as_of_ns,
    )
    for key in ("runtime_wall_s", "failure_reason", "note", "mode"):
        if key in meta:
            rec[key] = meta[key]
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rec, indent=2, ensure_ascii=False))
    return 0


def _run_batch(args: argparse.Namespace) -> int:
    batch_dir = Path(args.batch_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    summary_dir = batch_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    as_of_ns = time.time_ns() if args.scoring_as_of_ns is None else args.scoring_as_of_ns
    records: list[dict] = []
    for ds_dir in sorted(p for p in batch_dir.iterdir() if p.is_dir() and p.name != "summary"):
        dataset = ds_dir.name
        gt_path = ds_dir / "gt.tum"
        if not gt_path.is_file() and cache_dir is not None:
            candidate = cache_dir / dataset / "gt.tum"
            if candidate.is_file():
                gt_path = candidate
        if not gt_path.is_file():
            continue

        calibration = ds_dir / "calibration.json"
        calibration_path = calibration if calibration.is_file() and args.scoring_protocol == "strict" else None
        algo_tums: dict[str, Path] = {}
        algo_statuses: dict[str, str] = {}
        for algo_dir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
            algo = algo_dir.name
            meta_path = algo_dir / "run_meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
            stage = meta.get("trajectory_type") or trajectory_type_for_algo(algo)
            tum_path = algo_dir / "traj.tum"
            eval_sim3 = bool(meta.get("eval_sim3", False) or "openvins" in algo or "mono" in algo)
            if tum_path.is_file() and tum_path.stat().st_size > 0:
                rec = evaluate_tum_against_gt(
                    tum_path,
                    gt_path,
                    dataset=dataset,
                    algo=algo,
                    max_diff_s=args.max_diff_s,
                    init_window_s=args.init_window_s,
                    eval_sim3=eval_sim3,
                    ate_rmse_diverged_m=args.ate_rmse_diverged_m,
                    trajectory_type=stage, scoring_protocol=args.scoring_protocol,
                    calibration_path=calibration_path, scoring_as_of_ns=as_of_ns,
                    covariance_path=algo_dir / meta["covariance_file"] if meta.get("covariance_file") else None,
                )
                if rec["status"] in ("ok", "diverged"):
                    algo_tums[algo] = tum_path
            else:
                rec = {
                    "dataset": dataset,
                    "algo": algo,
                    "trajectory_type": stage,
                    "rpe_frame": "unknown",
                    "orientation_metrics": {"aoe_rmse_deg": None, "tilt_rmse_deg": None, "yaw_rmse_deg": None, "rpe_rot_deg": None},
                    "status": meta.get("status", "missing_trajectory"),
                    "time_coverage_pct": 0.0,
                }
            for key in ("runtime_wall_s", "failure_reason", "note", "mode"):
                if key in meta:
                    rec[key] = meta[key]
            algo_statuses[algo] = str(rec["status"])
            (algo_dir / "eval.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
            records.append(rec)

        _save_dataset_plot(
            dataset, gt_path, algo_tums, summary_dir,
            max_diff_s=args.max_diff_s, algo_statuses=algo_statuses, calibration_path=calibration_path,
            scoring_as_of_ns=as_of_ns,
        )

    table_md, flat_rows = aggregate_benchmark_table(records)
    (summary_dir / "benchmark_table.md").write_text(table_md + "\n", encoding="utf-8")
    (summary_dir / "benchmark_summary.json").write_text(
        json.dumps({"max_diff_s": args.max_diff_s, "ate_rmse_diverged_m": args.ate_rmse_diverged_m, "records": records, "rows": flat_rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_flat_csv(summary_dir / "benchmark_summary.csv", flat_rows)
    print(table_md)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """构造统一评测 CLI 参数解析器。"""
    parser = argparse.ArgumentParser(description="多算法 LIO / VIO 基线统一轨迹评测 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_single = sub.add_parser("eval-one", help="评测单条估计 TUM 轨迹")
    p_single.add_argument("--est-tum", type=Path, required=True)
    p_single.add_argument("--gt-tum", type=Path, required=True)
    p_single.add_argument("--dataset", required=True)
    p_single.add_argument("--algo", required=True)
    p_single.add_argument("--max-diff-s", type=float, default=0.05)
    p_single.add_argument("--ate-rmse-diverged-m", type=float, default=10.0, help="超过此 ATE RMSE (m) 标记精度发散，默认 10 m")
    p_single.add_argument("--init-window-s", type=float, default=5.0)
    p_single.add_argument("--eval-sim3", action="store_true")
    p_single.add_argument("--meta-json", type=Path, default=None)
    p_single.add_argument("--output-json", type=Path, default=None)

    p_batch = sub.add_parser("batch", help="批量评测并生成横评汇总表与轨迹对比图")
    p_batch.add_argument("--batch-dir", type=Path, required=True)
    p_batch.add_argument("--cache-dir", type=Path, default=None)
    p_batch.add_argument("--max-diff-s", type=float, default=0.05)
    p_batch.add_argument("--ate-rmse-diverged-m", type=float, default=10.0, help="超过此 ATE RMSE (m) 标记精度发散，默认 10 m")
    p_batch.add_argument("--init-window-s", type=float, default=5.0)
    for command in (p_single, p_batch):
        command.add_argument("--scoring-as-of-ns", type=int, help="评分可知时刻（发布时钟），默认本次启动时刻")
        command.add_argument("--scoring-protocol", choices=("strict", "historical_fit"), default="strict")
    p_single.add_argument("--trajectory-type", choices=("causal_online", "global_final"))
    p_single.add_argument("--calibration", type=Path, help="含独立录制身份、时偏与右乘安装变换的标定文件")
    p_single.add_argument("--covariance", type=Path, help="含参考系变换及轨迹阶段的逐帧协方差包")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "eval-one":
        return _run_single(args)
    return _run_batch(args)


if __name__ == "__main__":
    raise SystemExit(main())
