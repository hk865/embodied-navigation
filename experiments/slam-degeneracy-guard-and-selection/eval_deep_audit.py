#!/usr/bin/env python3
"""Wave 2C 跨数据集、压力边界与性能基准深度审计脚本。

复用 eval_local_degeneracy 的 ROSBAG V2.0 流式读取与 KDTree PCA 平面法向拟合，
以及 common.geometry.rigid.quaternion_matrix，执行五项证伪向实测。所有数据路径
均由 CLI 参数传入，源码不包含任何本机绝对路径。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
for _p in (str(REPO_ROOT / "src"), str(THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from embodied_navigation.common.geometry.rigid import quaternion_matrix  # noqa: E402
from embodied_navigation.localization_mapping.fast_livo2_source import stage_fast_livo2_source  # noqa: E402
from embodied_navigation.localization_mapping.midterm_map import (  # noqa: E402
    DegeneracyGuardConfig, FineStructureProtector, SurfaceElement,
    dalio_incremental_select, project_observable_subspace_update,
)
from eval_local_degeneracy import extract_planar_jacobians, iter_livox_scans  # noqa: E402

_CPP_BENCH = """#include "fast_livo2_core/backend/degeneracy_subspace_guard.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
int main(int argc, char** argv) {
  std::ifstream f(argv[1]); std::size_t n = 0, it = 0; f >> n >> it;
  std::vector<fastlivo_backend::Vec6> j(n); std::vector<double> v(n, 0.15);
  for (std::size_t i = 0; i < n; ++i) for (int c = 0; c < 6; ++c) f >> j[i][c];
  fastlivo_backend::Mat6 h{}, p{}; fastlivo_backend::Vec6 g{0.1, -0.1, 0.1, -5.0, 0.0, 0.0};
  for (int i = 0; i < 6; ++i) p[i * 6 + i] = 1.0;
  for (std::size_t k = 0; k < n; ++k) for (int r = 0; r < 6; ++r)
    for (int c = 0; c < 6; ++c) h[r * 6 + c] += j[k][r] * j[k][c] / 0.15;
  fastlivo_backend::DalioBatchSelector sel({true, 2.0, 64, 180.0, 45.0, 65.0});
  std::vector<double> ms; ms.reserve(it);
  for (std::size_t t = 0; t < it; ++t) {
    auto t0 = std::chrono::steady_clock::now();
    auto r = sel.select(j, v, false, 0, true);
    fastlivo_backend::Mat6 hp{}; fastlivo_backend::Vec6 gp{}, dx{};
    fastlivo_backend::project_observable_subspace(h, g, p, r, 2.0, hp, gp, dx);
    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(ms.begin(), ms.end()); double s = 0.0; for (double x : ms) s += x;
  std::cout << (s / ms.size()) << " " << ms[static_cast<std::size_t>(ms.size() * 0.95)] << "\\n";
  return 0;
}
"""


def _parse_spec(spec: str) -> tuple[str, Path, str, float, float | None, int, int]:
    """解析 label:path:topic_or_pcd:start_s:end_s:stride:max_frames 规格。"""
    ps = spec.split(":")
    return (ps[0], Path(ps[1]), ps[2], float(ps[3]) if len(ps) > 3 and ps[3] else 0.0,
            float(ps[4]) if len(ps) > 4 and ps[4] else None, int(ps[5]) if len(ps) > 5 and ps[5] else 10,
            int(ps[6]) if len(ps) > 6 and ps[6] else 40)


def load_kitti_pcd_sensor(pcd_path: Path) -> np.ndarray:
    """读取二进制 float32 .pcd 并按 VIEWPOINT 四元数变换到传感器系。"""
    raw = pcd_path.read_bytes()
    idx = raw.find(b"DATA binary\n")
    if idx < 0:
        raise ValueError(f"非 binary PCD 文件: {pcd_path}")
    hdr = {ln.split()[0]: ln.split()[1:] for ln in raw[:idx].decode("ascii", "ignore").splitlines() if ln.strip() and not ln.startswith("#")}
    n_pts, n_fields = int(hdr["POINTS"][0]), len(hdr["FIELDS"])
    vp = [float(x) for x in hdr.get("VIEWPOINT", ["0", "0", "0", "1", "0", "0", "0"])]
    xyz_w = np.frombuffer(raw, dtype="<f4", count=n_pts * n_fields, offset=idx + 12).reshape(n_pts, n_fields)[:, :3].astype(np.float64)
    return (xyz_w - np.asarray(vp[:3], dtype=np.float64)) @ quaternion_matrix(vp[3], vp[4], vp[5], vp[6])


def load_frames(spec: tuple[str, Path, str, float, float | None, int, int], *, max_points: int = 1200, max_range: float = 12.0) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """按规格加载点云并提取平面雅可比，保留原始扫描顺序。"""
    _, path, topic, start_s, end_s, stride, max_f = spec
    it = ((i, load_kitti_pcd_sensor(fp)) for i, fp in enumerate(sorted(path.glob("*.pcd"))[::stride][:max_f])) if topic == "pcd" else iter_livox_scans(path, topic, stride=stride, max_frames=max_f, start_s=start_s, end_s=end_s)
    out = []
    for fid, (_, raw_pts) in enumerate(it):
        pts, nrms, jac = extract_planar_jacobians(raw_pts, max_points=max_points, max_range=max_range)
        if jac.shape[0] >= 30:
            out.append((fid, pts, nrms, jac))
    return out


def _geom_metrics(h_full: np.ndarray, evec_min: np.ndarray) -> tuple[float, float, float, float, float]:
    """计算特征值比、条件数、平移子块最小特征值/比率及弱轴平移投影模长。"""
    ev = np.maximum(np.linalg.eigvalsh(0.5 * (h_full + h_full.T)), 0.0)
    ev_max = max(float(ev[-1]), 1e-12)
    tt = h_full[3:6, 3:6]
    tt_ev = np.maximum(np.linalg.eigvalsh(0.5 * (tt + tt.T)), 0.0)
    return float(ev[0]) / ev_max, ev_max / max(float(ev[0]), 1e-9), float(tt_ev[0]), float(tt_ev[0]) / max(float(tt_ev[-1]), 1e-12), float(np.linalg.norm(evec_min[3:6]))


def eval_sequence_audit(
    label: str, frames: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]], cfg: DegeneracyGuardConfig,
    *, variance: float, fixed_budget: int = 128, shuffle: bool = True, seed: int = 42, ratio_thr: float = 0.05,
) -> dict[str, object]:
    """统计 DALIO 指标、几何比率反例（误判/漏判）与细结构保护。"""
    rng, protector = np.random.default_rng(seed), FineStructureProtector(cfg)
    full_cfg, n_f, prev_deg = DegeneracyGuardConfig(**{**asdict(cfg), "lambda_early_stop": 1e18}), len(frames), False
    tot = tot_ok = tot_deg = full_deg = ok_f = fix_fp = dal_det = dal_fp = dal_starved = 0
    dal_early_ok = early_all = fix_pts = dal_pts = dal_pts_ok = dal_pts_deg = batch_sum = abs_deg_ok = abs_ok_deg = 0
    min_eigs, ratios, conds, tt_mins, tt_ratios, wt_norms, drift_r, drift_p, prot_r, ce_deg_ok, ce_ok_deg = ([] for _ in range(11))
    for fid, pts, nrms, jac in frames:
        if shuffle:
            perm = rng.permutation(jac.shape[0])
            pts, nrms, jac = pts[perm], nrms[perm], jac[perm]
        tot += jac.shape[0]
        _, full_an = dalio_incremental_select(jac, None, variance, full_cfg)
        gt_deg, ev_min = full_an.is_degenerate, float(full_an.eigenvalues[0])
        g_r, g_c, tt_m, tt_r, wt_n = _geom_metrics(full_an.H_candidate, full_an.eigenvectors[:, 0])
        geom_deg = (g_r < ratio_thr) or (tt_r < ratio_thr)
        ce = {"fid": fid, "pts": int(jac.shape[0]), "lam": round(ev_min, 2), "ratio": round(g_r, 4), "tt_ratio": round(tt_r, 4), "cond": round(g_c, 1)}
        if gt_deg and not geom_deg:
            abs_deg_ok += 1; ce_deg_ok += [ce] if len(ce_deg_ok) < 2 else []
        if (not gt_deg) and geom_deg:
            abs_ok_deg += 1; ce_ok_deg += [ce] if len(ce_ok_deg) < 2 else []
        min_eigs.append(ev_min); ratios.append(g_r); conds.append(g_c); tt_mins.append(tt_m); tt_ratios.append(tt_r); wt_norms.append(wt_n)
        full_deg += int(gt_deg); ok_f += int(not gt_deg); tot_deg += jac.shape[0] if gt_deg else 0; tot_ok += 0 if gt_deg else jac.shape[0]
        _, fix_an = dalio_incremental_select(jac, None, variance, cfg, max_selected_count=fixed_budget)
        fix_pts += fix_an.selected_count; fix_fp += int((not gt_deg) and (float(fix_an.eigenvalues[0]) < cfg.lambda_degenerate))
        _, dal_an = dalio_incremental_select(jac, None, variance, cfg, prev_degenerate=prev_deg)
        prev_deg = dal_an.is_degenerate; dal_pts += dal_an.selected_count; batch_sum += dal_an.used_batches
        early_all += int(dal_an.early_stopped); dal_starved += int(dal_an.is_budget_starved)
        if gt_deg:
            dal_pts_deg += dal_an.selected_count
            if dal_an.is_degenerate:
                dal_det += 1; u_w = dal_an.weak_basis_Uw[:, 0]
                g_d = np.array([0.0, 0.0, 0.0, *(u_w[3:6] * -5.0)], dtype=np.float64)
                prior, h_p = np.eye(6), (jac.T / variance) @ jac
                dx_r = -np.linalg.solve(prior + h_p, g_d)
                _, _, dx_p = project_observable_subspace_update(h_p, g_d, prior, dal_an)
                drift_r.append(abs(float(np.dot(dx_r[3:6], u_w[3:6])))); drift_p.append(abs(float(np.dot(dx_p[3:6], u_w[3:6]))))
                m_s = min(pts.shape[0], 300)
                surfs = [SurfaceElement(i + 1, "e", pts[i], nrms[i], 0.2, np.eye(3) * 1e-4, 15, source_frames=(fid,)) for i in range(m_s)]
                protector.update_frame_health(fid, is_degenerate=True)
                prot_r.append(len(protector.protect_surfaces(surfs, dal_an).protected_surface_ids) / m_s)
        else:
            dal_pts_ok += dal_an.selected_count; protector.update_frame_health(fid, is_degenerate=False)
            dal_early_ok += int(dal_an.early_stopped); dal_fp += int(dal_an.is_degenerate)
    mr, mp = (float(np.mean(drift_r)) if drift_r else 0.0), (float(np.mean(drift_p)) if drift_p else 0.0)
    return {
        "label": label, "frames": n_f, "avg_pts": round(tot / max(1, n_f), 1),
        "med_eig": round(float(np.median(min_eigs)), 2) if n_f else 0.0, "p10_eig": round(float(np.percentile(min_eigs, 10)), 2) if n_f else 0.0,
        "med_ratio": round(float(np.median(ratios)), 4) if n_f else 0.0, "med_tt_ratio": round(float(np.median(tt_ratios)), 4) if n_f else 0.0,
        "med_cond": round(float(np.median(conds)), 1) if n_f else 0.0, "med_tt_min": round(float(np.median(tt_mins)), 2) if n_f else 0.0,
        "med_weak_t_norm": round(float(np.median(wt_norms)), 3) if n_f else 0.0,
        "full_deg": full_deg, "full_ok": ok_f, "abs_deg_geom_ok": abs_deg_ok, "abs_ok_geom_deg": abs_ok_deg,
        "ce_deg_ok": ce_deg_ok, "ce_ok_deg": ce_ok_deg,
        "fix_pt_ratio": round(fix_pts / max(1, tot), 4), "fix_fp": round(fix_fp / ok_f, 4) if ok_f else None,
        "dal_recall": round(dal_det / full_deg, 4) if full_deg else None, "dal_fp": round(dal_fp / ok_f, 4) if ok_f else None,
        "dal_early_ok": round(dal_early_ok / ok_f, 4) if ok_f else None, "dal_early_all": round(early_all / max(1, n_f), 4),
        "dal_pt_all": round(dal_pts / max(1, tot), 4), "dal_pt_ok": round(dal_pts_ok / max(1, tot_ok), 4) if ok_f else None,
        "dal_pt_deg": round(dal_pts_deg / max(1, tot_deg), 4) if full_deg else None,
        "avg_batches": round(batch_sum / max(1, n_f), 2), "starved": dal_starved,
        "drift_supp": round(1.0 - mp / mr, 4) if mr > 1e-9 else None, "prot_ratio": round(float(np.mean(prot_r)), 4) if prot_r else None,
    }


def eval_order_sensitivity(label: str, frames: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]], cfg: DegeneracyGuardConfig, *, variance: float, seed: int = 42) -> dict[str, object]:
    """对比原始扫描顺序与固定种子打乱顺序下的早停、选点比、特征值误差与弱轴夹角偏差。"""
    full_cfg, rng = DegeneracyGuardConfig(**{**asdict(cfg), "lambda_early_stop": 1e18}), np.random.default_rng(seed)
    res = {k: {"early": [], "pt_r": [], "rel_err": [], "ang": [], "deg": [], "b": []} for k in ("raw", "shuf")}
    for _, _, _, jac_raw in frames:
        _, full_an = dalio_incremental_select(jac_raw, None, variance, full_cfg)
        lam_f, u_f = max(float(full_an.eigenvalues[0]), 1e-9), full_an.eigenvectors[:, 0]
        for mode, jac in (("raw", jac_raw), ("shuf", jac_raw[rng.permutation(jac_raw.shape[0])])):
            _, an = dalio_incremental_select(jac, None, variance, cfg); d = res[mode]
            d["early"].append(float(an.early_stopped)); d["pt_r"].append(an.selected_count / max(1, an.total_count))
            d["rel_err"].append(abs(float(an.eigenvalues[0]) - lam_f) / lam_f); d["deg"].append(float(an.is_degenerate))
            d["ang"].append(float(np.degrees(np.arccos(np.clip(abs(float(np.dot(an.eigenvectors[:, 0], u_f))), 0.0, 1.0))))); d["b"].append(float(an.used_batches))
    return {"label": label, "frames": len(frames), **{m: {
        "early_rate": round(float(np.mean(res[m]["early"])), 4), "pt_ratio": round(float(np.mean(res[m]["pt_r"])), 4),
        "avg_batches": round(float(np.mean(res[m]["b"])), 2), "med_eig_rel_err": round(float(np.median(res[m]["rel_err"])), 4),
        "p95_eig_rel_err": round(float(np.percentile(res[m]["rel_err"], 95)), 4), "med_axis_deg": round(float(np.median(res[m]["ang"])), 2),
        "p95_axis_deg": round(float(np.percentile(res[m]["ang"], 95)), 2), "deg_rate": round(float(np.mean(res[m]["deg"])), 4),
    } for m in ("raw", "shuf")}}


def eval_perf_benchmark(cfg: DegeneracyGuardConfig, sizes: tuple[int, ...] = (1200, 5000), iters: int = 80) -> list[dict[str, object]]:
    """实测 Python 与 C++17 (-O2) 在 N=1200/5000 退化与良态帧下的均值/P95 耗时(ms)。"""
    rng, results, gxx = np.random.default_rng(7), [], shutil.which("g++")
    with tempfile.TemporaryDirectory() as td:
        bin_p = Path(td) / "bench"
        if gxx:
            staged = stage_fast_livo2_source(REPO_ROOT / "third_party/fast_livo2", Path(td) / "stage")
            src_p = Path(td) / "bench.cpp"; src_p.write_text(_CPP_BENCH, encoding="utf-8")
            subprocess.run([gxx, "-std=c++17", "-O2", "-I", str(staged / "fast_livo2_core/include"), str(src_p), "-o", str(bin_p)], check=True)
        for n in sizes:
            for kind in ("degenerate", "healthy"):
                pts, nrms = rng.uniform(-5.0, 5.0, size=(n, 3)), np.zeros((n, 3))
                if kind == "degenerate": nrms[:, 1] = 1.0; nrms[::10, 2] = 1.0
                else: nrms[:] = np.eye(3)[np.arange(n) % 3]
                jac = np.hstack([np.cross(pts, nrms), nrms])
                h_pose, g_pose, prior, py_ms = (jac.T / 0.15) @ jac, np.array([0.1, -0.1, 0.1, -5.0, 0.0, 0.0]), np.eye(6), []
                for _ in range(iters):
                    t0 = time.perf_counter(); _, an = dalio_incremental_select(jac, None, 0.15, cfg)
                    project_observable_subspace_update(h_pose, g_pose, prior, an); py_ms.append((time.perf_counter() - t0) * 1e3)
                cpp_mean = cpp_p95 = None
                if gxx:
                    dat = Path(td) / f"in_{n}_{kind}.txt"
                    dat.write_text("\n".join([f"{n} {iters}"] + [" ".join(f"{x:.8g}" for x in r) for r in jac]) + "\n", encoding="utf-8")
                    cm, cp = subprocess.check_output([str(bin_p), str(dat)], text=True).strip().split()
                    cpp_mean, cpp_p95 = round(float(cm), 4), round(float(cp), 4)
                results.append({"N": n, "kind": kind, "py_mean_ms": round(float(np.mean(py_ms)), 4), "py_p95_ms": round(float(np.percentile(py_ms, 95)), 4), "cpp_mean_ms": cpp_mean, "cpp_p95_ms": cpp_p95})
    return results


def main() -> None:
    """汇总几何、顺序敏感性、噪声与性能审计结果。"""
    p = argparse.ArgumentParser(description="Wave 2C 跨数据集与压力边界深度审计")
    p.add_argument("--spec", action="append", default=[], help="label:path:topic_or_pcd:start_s:end_s:stride:max_frames")
    p.add_argument("--kitti-pcd-dir", type=Path, default=None); p.add_argument("--variance", type=float, default=0.15); p.add_argument("--output-json", type=Path, default=None)
    args = p.parse_args(); cfg = DegeneracyGuardConfig()
    loaded = {s[0]: load_frames(s) for s in (_parse_spec(x) for x in args.spec)}
    t1 = [eval_sequence_audit(k, v, cfg, variance=args.variance) for k, v in loaded.items()]
    t2 = []
    if args.kitti_pcd_dir is not None:
        for mp in (1200, 5000):
            for mr in (12.0, 40.0):
                kf = load_frames((f"kitti_{mp}_r{int(mr)}", args.kitti_pcd_dir, "pcd", 0.0, None, 3, 40), max_points=mp, max_range=mr)
                key = f"KITTI_00_N{mp}_r{int(mr)}"; t2.append(eval_sequence_audit(key, kf, cfg, variance=args.variance)); loaded[key] = kf
    t3 = [eval_order_sensitivity(k, v, cfg, variance=args.variance) for k, v in loaded.items() if k in ("Corridor02_start", "Corridor02_core", "Dynamic03_full", "KITTI_00_N1200_r12", "KITTI_00_N1200_r40", "KITTI_00_N5000_r40")]
    keep_t4 = ("med_eig", "p10_eig", "full_deg", "full_ok", "dal_early_ok", "dal_pt_all", "avg_batches", "abs_deg_geom_ok", "abs_ok_geom_deg")
    t4 = [{"label": k, "variance": var, **{kk: vv for kk, vv in eval_sequence_audit(k, loaded[k], cfg, variance=var).items() if kk in keep_t4}} for k in ("Corridor02_core", "Corridor02_start", "Dynamic03_full", "KITTI_00_N1200_r40") if k in loaded for var in (0.01, 0.05, 0.15, 0.50)]
    text = json.dumps({"config": asdict(cfg), "test1_sequences": t1, "test2_kitti": t2, "test3_order_sensitivity": t3, "test4_variance_sweep": t4, "test5_perf": eval_perf_benchmark(cfg)}, indent=2, ensure_ascii=False)
    print(text)
    if args.output_json is not None: args.output_json.parent.mkdir(parents=True, exist_ok=True); args.output_json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
