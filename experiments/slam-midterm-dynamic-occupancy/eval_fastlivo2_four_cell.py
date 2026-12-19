"""Wave 2A 阶段 3：原生 FAST-LIVO2 四格真闭环评测脚本（Online 与 Final 严格分表）。"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import yaml

_ARMS = {
    "Baseline": (False, False, False),
    "MapOnly": (True, False, True),
    "LioOnly": (True, True, False),
    "Both": (True, True, True),
}


def _load_tum(path: Path) -> np.ndarray:
    if not path.is_file() or path.stat().st_size == 0:
        return np.zeros((0, 8), dtype=np.float64)
    arr = np.loadtxt(path, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr[np.argsort(arr[:, 0])]


def _se3_align(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """无缩放 Umeyama SE(3) 刚体对齐（src -> dst）。"""
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    cov = ((dst - mu_d).T @ (src - mu_s)) / float(src.shape[0])
    u, _, vt = np.linalg.svd(cov)
    d = np.ones(3)
    if np.linalg.det(u @ vt) < 0:
        d[2] = -1.0
    rot = u @ np.diag(d) @ vt
    return rot, mu_d - rot @ mu_s


def _eval_traj(est: np.ndarray, gt: np.ndarray, calib_frac: float) -> dict[str, float | int]:
    """计算 Online/Final 无缩放 SE(3) ATE、前段冻结标定后段 ATE 及 1s/5s RPE。"""
    if est.shape[0] < 5 or gt.shape[0] < 5:
        return {"poses": int(est.shape[0]), "ate_m": float("nan")}
    # 将真值位置按时间线性插值到估计位姿时刻（仅取重叠区间）。
    t0, t1 = max(est[0, 0], gt[0, 0]), min(est[-1, 0], gt[-1, 0])
    mask = (est[:, 0] >= t0) & (est[:, 0] <= t1)
    e = est[mask]
    if e.shape[0] < 5:
        return {"poses": int(est.shape[0]), "ate_m": float("nan")}
    g_pos = np.column_stack([np.interp(e[:, 0], gt[:, 0], gt[:, c]) for c in (1, 2, 3)])
    e_pos = e[:, 1:4]
    rot_all, t_all = _se3_align(e_pos, g_pos)
    err_all = np.linalg.norm((e_pos @ rot_all.T + t_all) - g_pos, axis=1)
    out: dict[str, float | int] = {
        "poses": int(est.shape[0]), "matched": int(e.shape[0]),
        "duration_s": round(float(est[-1, 0] - est[0, 0]), 3),
        "max_gap_s": round(float(np.max(np.diff(est[:, 0]))), 4),
        "ate_m": round(float(np.sqrt(np.mean(err_all ** 2))), 4),
        "ate_max_m": round(float(np.max(err_all)), 4),
    }
    if 0.05 < calib_frac < 0.8 and e.shape[0] >= 20:
        cut = max(5, int(round(e.shape[0] * calib_frac)))
        rot_c, t_c = _se3_align(e_pos[:cut], g_pos[:cut])
        err_eval = np.linalg.norm((e_pos[cut:] @ rot_c.T + t_c) - g_pos[cut:], axis=1)
        out["holdout_ate_m"] = round(float(np.sqrt(np.mean(err_eval ** 2))), 4)
        out["holdout_calib_poses"] = cut
    for name, dt_s in (("rpe_1s_m", 1.0), ("rpe_5s_m", 5.0)):
        idx_j = np.searchsorted(e[:, 0], e[:, 0] + dt_s)
        valid = idx_j < e.shape[0]
        if np.any(valid):
            ii, jj = np.flatnonzero(valid), idx_j[valid]
            de = np.linalg.norm(e_pos[jj] - e_pos[ii], axis=1)
            dg = np.linalg.norm(g_pos[jj] - g_pos[ii], axis=1)
            out[name] = round(float(np.sqrt(np.mean((de - dg) ** 2))), 4)
    return out


def _read_metrics_csv(path: Path) -> dict[str, float | int]:
    """汇总 C++ mid-term 钩子导出的每帧过滤、清退与热切换微秒耗时。"""
    if not path.is_file():
        return {}
    occ_ms, swap_us, cl_dyn, trk_act = [], [], [], []
    tot_dyn = tot_reset = tot_vis = frames = 0
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            frames += 1
            tot_dyn += int(row["pts_dyn"]); tot_reset += int(row["reset_nodes"]); tot_vis += int(row["invalidated_visuals"])
            occ_ms.append(float(row["occ_ms"]))
            su = float(row["swap_us"])
            if su > 0.0: swap_us.append(su)
            if "clusters_dyn" in row and row["clusters_dyn"] != "": cl_dyn.append(int(row["clusters_dyn"]))
            if "tracks_active" in row and row["tracks_active"] != "": trk_act.append(int(row["tracks_active"]))
    out: dict[str, float | int] = {
        "frames": frames, "total_dyn_pts": tot_dyn, "total_reset_nodes": tot_reset,
        "total_invalidated_visuals": tot_vis,
        "occ_ms_avg": round(float(np.mean(occ_ms)), 3) if occ_ms else 0.0,
        "occ_ms_p95": round(float(np.percentile(occ_ms, 95)), 3) if occ_ms else 0.0,
        "swap_us_avg": round(float(np.mean(swap_us)), 2) if swap_us else 0.0,
        "swap_us_max": round(float(np.max(swap_us)), 2) if swap_us else 0.0,
    }
    if cl_dyn: out["mean_clusters"] = round(float(np.mean(cl_dyn)), 3)
    if trk_act: out["max_active_tracks"] = int(max(trk_act)); out["track_frames"] = int(sum(1 for x in trk_act if x > 0))
    return out


def _record_odom_main(out_dir: Path, lio_topic: str, vio_topic: str) -> None:
    """子进程入口：订阅 Online LIO 与 Post-VIO 里程计并实时写入 TUM。"""
    import rclpy
    from nav_msgs.msg import Odometry

    rclpy.init()
    node = rclpy.create_node("wave2a_odom_recorder")
    f_lio = (out_dir / "online_lio.tum").open("w", encoding="utf-8")
    f_vio = (out_dir / "post_vio.tum").open("w", encoding="utf-8")
    lock = threading.Lock()

    def _cb(fp):
        def inner(msg: Odometry) -> None:
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            with lock:
                fp.write(f"{t:.9f} {p.x:.6f} {p.y:.6f} {p.z:.6f} {q.x:.6f} {q.y:.6f} {q.z:.6f} {q.w:.6f}\n")
                fp.flush()
        return inner

    node.create_subscription(Odometry, lio_topic, _cb(f_lio), 200)
    node.create_subscription(Odometry, vio_topic, _cb(f_vio), 200)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        f_lio.close()
        f_vio.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def _write_arm_params(base_yaml: Path, out_yaml: Path, arm: str, args: argparse.Namespace, metrics_csv: Path) -> None:
    cfg = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))
    rp = cfg["/**"]["ros__parameters"]
    for stale in ("unified_map", "live_map", "control"):
        rp.pop(stale, None)
    for key, inner in (("backend", ("snapshot_directory", "")), ("publish", ("pub_plane_en", False)), ("evo", ("pose_output_en", False)), ("pcd_save", ("pcd_save_en", False)), ("image_save", ("img_save_en", False))):
        if key in rp and isinstance(rp[key], dict):
            rp[key][inner[0]] = inner[1]
    en, flt, cln = _ARMS[arm]
    rp["midterm_dynamic"] = {"enable": en, "filter_lio_input": flt, "clean_map": cln, "enable_tracker": True, "cooldown_s": args.cooldown_s, "profile_id": args.profile_id, "min_free_votes": args.min_free_votes, "retire_free_streak": args.retire_free_streak, "retire_min_span_s": args.retire_min_span_s, "metrics_log_path": str(metrics_csv), "tracks_log_path": str(metrics_csv.with_name("midterm_tracks.csv"))}
    out_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def _run_arm(arm: str, args: argparse.Namespace, env: dict[str, str]) -> dict[str, object]:
    arm_dir = args.out_dir / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    params_yaml = arm_dir / "params.yaml"
    metrics_csv = arm_dir / "midterm_metrics.csv"
    _write_arm_params(args.base_params, params_yaml, arm, args, metrics_csv)

    rec = subprocess.Popen([sys.executable, "-B", __file__, "--_record", str(arm_dir), args.lio_topic, args.vio_topic], env=env, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    bb = None if args.camera_yaml is None else subprocess.Popen(["ros2", "run", "demo_nodes_cpp", "parameter_blackboard", "--ros-args", "--params-file", str(args.camera_yaml)], env=env, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    mapper_bin = args.binary_prefix / "lib" / "fast_livo2_ros" / "fastlivo_mapping"
    mapper_log = (arm_dir / "mapper.log").open("w", encoding="utf-8")
    mapper = subprocess.Popen(["taskset", "-c", str(args.cpu_core), str(mapper_bin), "--ros-args", "--params-file", str(params_yaml)], env=env, start_new_session=True, stdout=mapper_log, stderr=subprocess.STDOUT)
    time.sleep(2.5)
    t0 = time.monotonic()
    bag_rc = subprocess.run(["ros2", "bag", "play", str(args.mcap_dir), "--rate", str(args.rate), "--storage", "mcap"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    time.sleep(2.5)
    wall_s = time.monotonic() - t0
    os.killpg(mapper.pid, signal.SIGUSR1)
    try: mapper_rc = mapper.wait(timeout=15)
    except subprocess.TimeoutExpired: os.killpg(mapper.pid, signal.SIGKILL); mapper_rc = -9
    mapper_log.close()
    for p in (rec, bb):
        if p is not None and p.poll() is None:
            os.killpg(p.pid, signal.SIGINT)
            try: p.wait(timeout=5)
            except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL)

    res: dict[str, object] = {
        "arm": arm, "bag_rc": bag_rc, "mapper_rc": mapper_rc, "wall_s": round(wall_s, 2),
        "midterm_metrics": _read_metrics_csv(metrics_csv),
    }
    if args.gt_tum is not None and args.gt_tum.is_file():
        gt = _load_tum(args.gt_tum)
        res["online_lio"] = _eval_traj(_load_tum(arm_dir / "online_lio.tum"), gt, args.holdout_calib_frac)
        res["final_post_vio"] = _eval_traj(_load_tum(arm_dir / "post_vio.tum"), gt, args.holdout_calib_frac)
    else:
        res["online_lio"] = {"poses": int(_load_tum(arm_dir / "online_lio.tum").shape[0])}
        res["final_post_vio"] = {"poses": int(_load_tum(arm_dir / "post_vio.tum").shape[0])}
    (arm_dir / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return res


def main() -> None:
    if len(sys.argv) == 5 and sys.argv[1] == "--_record":
        _record_odom_main(Path(sys.argv[2]), sys.argv[3], sys.argv[4])
        return
    p = argparse.ArgumentParser(description="FAST-LIVO2 Wave 2A 四格真闭环评测")
    for flag, kw in [
        ("--binary-prefix", {"type": Path, "required": True}), ("--dependency-prefix", {"type": Path, "required": True}),
        ("--mcap-dir", {"type": Path, "required": True}), ("--base-params", {"type": Path, "required": True}),
        ("--camera-yaml", {"type": Path, "default": None}), ("--gt-tum", {"type": Path, "default": None}),
        ("--out-dir", {"type": Path, "required": True}),
        ("--arms", {"nargs": "+", "default": list(_ARMS.keys()), "choices": list(_ARMS.keys())}),
        ("--profile-id", {"type": int, "default": 2}), ("--cooldown-s", {"type": float, "default": 0.4}),
        ("--min-free-votes", {"type": int, "default": -1}), ("--retire-free-streak", {"type": int, "default": 4}),
        ("--retire-min-span-s", {"type": float, "default": 0.3}), ("--rate", {"type": float, "default": 1.0}),
        ("--cpu-core", {"type": int, "default": 3}), ("--ros-domain-id", {"type": int, "default": 181}),
        ("--holdout-calib-frac", {"type": float, "default": 0.0}),
        ("--transport-xml", {"type": Path, "default": None}),
        ("--lio-topic", {"default": "/aft_mapped_to_init"}), ("--vio-topic", {"default": "/post_vio_odometry"}),
    ]:
        p.add_argument(flag, **kw)
    args = p.parse_args()

    env = dict(os.environ)
    env["ROS_DOMAIN_ID"] = str(args.ros_domain_id)
    env["OMP_NUM_THREADS"] = "1"
    ld = [str(args.binary_prefix / "lib"), str(args.dependency_prefix / "lib")]
    if env.get("LD_LIBRARY_PATH"):
        ld.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld)
    env["AMENT_PREFIX_PATH"] = f"{args.binary_prefix}:{args.dependency_prefix}:/opt/ros/jazzy"
    if args.transport_xml is not None:
        env["FASTRTPS_DEFAULT_PROFILES_FILE"] = str(args.transport_xml)
        env["FASTDDS_DEFAULT_PROFILES_FILE"] = str(args.transport_xml)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = [_run_arm(a, args, env) for a in args.arms]
    payload = {"mcap": args.mcap_dir.name, "rate": args.rate, "cpu_core": args.cpu_core, "arms": results}
    txt = json.dumps(payload, ensure_ascii=False, indent=2)
    (args.out_dir / "four_cell_summary.json").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
