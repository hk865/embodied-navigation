#!/usr/bin/env python3
"""面向多算法 LIO / VIO / 定位基线的统一轨迹评测与汇总 CLI。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.backend.baseline_benchmark import (
    aggregate_benchmark_table,
    associate_trajectories,
    align_umeyama_se3,
    apply_transform,
    evaluate_tum_against_gt,
    load_tum_trajectory,
    write_flat_csv,
)


def _save_dataset_plot(dataset: str, gt_path: Path, algo_tums: dict[str, Path], out_dir: Path) -> str | None:
    """为同一数据集绘制多算法 XY 与 Z 轨迹叠加图。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    gt_t, gt_p, _ = load_tum_trajectory(gt_path)
    if len(gt_t) < 2:
        return None

    fig, (ax_xy, ax_z) = plt.subplots(1, 2, figsize=(13, 5.5))
    ax_xy.plot(gt_p[:, 0], gt_p[:, 1], "k--", linewidth=1.6, label="GT", zorder=10)
    ax_z.plot(gt_t - gt_t[0], gt_p[:, 2], "k--", linewidth=1.5, label="GT", zorder=10)

    for algo, tum_path in sorted(algo_tums.items()):
        est_t, est_p, est_q = load_tum_trajectory(tum_path)
        est_idx, gt_idx = associate_trajectories(est_t, gt_t, max_diff_s=0.05)
        if len(est_idx) < 3:
            continue
        r_ume, t_ume = align_umeyama_se3(est_p[est_idx], gt_p[gt_idx])
        p_aligned, _ = apply_transform(est_p[est_idx], est_q[est_idx], 1.0, r_ume, t_ume)
        ax_xy.plot(p_aligned[:, 0], p_aligned[:, 1], linewidth=1.1, alpha=0.85, label=algo)
        ax_z.plot(est_t[est_idx] - gt_t[0], p_aligned[:, 2], linewidth=1.1, alpha=0.85, label=algo)

    ax_xy.set_title(f"{dataset} - XY Trajectory (Umeyama SE3)")
    ax_xy.set_xlabel("X (m)")
    ax_xy.set_ylabel("Y (m)")
    ax_xy.set_aspect("equal", adjustable="box")
    x_span = float(gt_p[:, 0].max() - gt_p[:, 0].min())
    y_span = float(gt_p[:, 1].max() - gt_p[:, 1].min())
    pad_xy = max(2.0, 0.15 * max(x_span, y_span))
    ax_xy.set_xlim(float(gt_p[:, 0].min()) - pad_xy, float(gt_p[:, 0].max()) + pad_xy)
    ax_xy.set_ylim(float(gt_p[:, 1].min()) - pad_xy, float(gt_p[:, 1].max()) + pad_xy)
    ax_xy.grid(True, alpha=0.3)
    ax_xy.legend(fontsize=8)

    ax_z.set_title(f"{dataset} - Z Drift Profile")
    ax_z.set_xlabel("Time (s)")
    ax_z.set_ylabel("Z (m)")
    z_span = float(gt_p[:, 2].max() - gt_p[:, 2].min())
    pad_z = max(0.5, 0.25 * z_span)
    ax_z.set_ylim(float(gt_p[:, 2].min()) - pad_z, float(gt_p[:, 2].max()) + pad_z)
    ax_z.grid(True, alpha=0.3)
    ax_z.legend(fontsize=8)

    fig.tight_layout()
    out_png = out_dir / f"{dataset}_overlay.png"
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    return out_png.name


def _run_single(args: argparse.Namespace) -> int:
    rec = evaluate_tum_against_gt(
        args.est_tum,
        args.gt_tum,
        dataset=args.dataset,
        algo=args.algo,
        max_diff_s=args.max_diff_s,
        init_window_s=args.init_window_s,
        eval_sim3=args.eval_sim3,
    )
    if args.meta_json and args.meta_json.is_file():
        meta = json.loads(args.meta_json.read_text(encoding="utf-8"))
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

        algo_tums: dict[str, Path] = {}
        for algo_dir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
            algo = algo_dir.name
            meta_path = algo_dir / "run_meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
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
                )
                algo_tums[algo] = tum_path
            else:
                rec = {
                    "dataset": dataset,
                    "algo": algo,
                    "status": meta.get("status", "missing_trajectory"),
                    "time_coverage_pct": 0.0,
                }
            for key in ("runtime_wall_s", "failure_reason", "note", "mode"):
                if key in meta:
                    rec[key] = meta[key]
            (algo_dir / "eval.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
            records.append(rec)

        _save_dataset_plot(dataset, gt_path, algo_tums, summary_dir)

    table_md, flat_rows = aggregate_benchmark_table(records)
    (summary_dir / "benchmark_table.md").write_text(table_md + "\n", encoding="utf-8")
    (summary_dir / "benchmark_summary.json").write_text(
        json.dumps({"records": records, "rows": flat_rows}, indent=2, ensure_ascii=False),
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
    p_single.add_argument("--init-window-s", type=float, default=5.0)
    p_single.add_argument("--eval-sim3", action="store_true")
    p_single.add_argument("--meta-json", type=Path, default=None)
    p_single.add_argument("--output-json", type=Path, default=None)

    p_batch = sub.add_parser("batch", help="批量评测并生成横评汇总表与轨迹对比图")
    p_batch.add_argument("--batch-dir", type=Path, required=True)
    p_batch.add_argument("--cache-dir", type=Path, default=None)
    p_batch.add_argument("--max-diff-s", type=float, default=0.05)
    p_batch.add_argument("--init-window-s", type=float, default=5.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "eval-one":
        return _run_single(args)
    return _run_batch(args)


if __name__ == "__main__":
    raise SystemExit(main())
