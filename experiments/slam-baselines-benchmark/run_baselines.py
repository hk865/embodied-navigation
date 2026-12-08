#!/usr/bin/env python3
"""统一调度 Docker 基线镜像，在冻结数据集上逐一运行各 LIO / VIO 算法并落盘 TUM 轨迹与元数据。"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

# 仓库内基准配置目录（不写入任何本机绝对路径）
BENCH_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = BENCH_DIR / "configs"

DATASET_SENSORS = {
    "M3DGR_Dynamic01": {
        "glim_profile": "m3dgr_mid360",
        "fast_lio_cfg": "m3dgr_mid360.yaml",
        "voxelmap_cfg": "m3dgr_mid360.yaml",
        "ig_lio_cfg": "m3dgr_mid360.yaml",
        "openvins_dir": "m3dgr_d435i",
        "orb_mono_cfg": "m3dgr_mono_imu.yaml",
        "orb_rgbd_cfg": "m3dgr_rgbd_imu.yaml",
        "kiss_topic": "/livox/mid360/points",
        "ros1_rate": 2.0,
        "ros1_duration_hint_s": 175.0,
    },
    "M3DGR_Dynamic03": {
        "glim_profile": "m3dgr_mid360",
        "fast_lio_cfg": "m3dgr_mid360.yaml",
        "voxelmap_cfg": "m3dgr_mid360.yaml",
        "ig_lio_cfg": "m3dgr_mid360.yaml",
        "openvins_dir": "m3dgr_d435i",
        "orb_mono_cfg": "m3dgr_mono_imu.yaml",
        "orb_rgbd_cfg": "m3dgr_rgbd_imu.yaml",
        "kiss_topic": "/livox/mid360/points",
        "ros1_rate": 2.0,
        "ros1_duration_hint_s": 285.0,
    },
    "Isaac_TwoFloor_Explore": {
        "glim_profile": "isaac_os1_32",
        "fast_lio_cfg": "isaac_os1_32.yaml",
        "voxelmap_cfg": "isaac_os1_32.yaml",
        "ig_lio_cfg": "isaac_os1_32.yaml",
        "openvins_dir": "isaac_cam",
        "orb_mono_cfg": "isaac_mono_imu.yaml",
        "orb_rgbd_cfg": None,
        "kiss_topic": "/dynanav/lidar_rtx",
        "ros1_rate": 5.0,
        "ros1_duration_hint_s": 1805.0,
    },
}


def _strip_json_comments(text: str) -> str:
    """移除 GLIM 默认 JSON 中的 // 与 /* ... */ 注释以供 Python json.loads 解析。"""
    out_lines: list[str] = []
    in_block = False
    for line in text.splitlines():
        i = 0
        buf: list[str] = []
        in_str = False
        while i < len(line):
            ch = line[i]
            if not in_block:
                if ch == '"' and (i == 0 or line[i - 1] != "\\"):
                    in_str = not in_str
                    buf.append(ch)
                elif not in_str and line[i : i + 2] == "/*":
                    in_block = True
                    i += 1
                elif not in_str and line[i : i + 2] == "//":
                    break
                else:
                    buf.append(ch)
            else:
                if line[i : i + 2] == "*/":
                    in_block = False
                    i += 1
            i += 1
        out_lines.append("".join(buf))
    return "\n".join(out_lines)


def _prepare_glim_config(src_glim_cfg_dir: Path, dst_cfg_dir: Path, profile_name: str, global_mapping: bool) -> None:
    """基于上游 GLIM 默认 CPU 配置模板生成指定数据集的纯 JSON 配置目录。"""
    profiles = json.loads((CONFIGS_DIR / "glim" / "datasets.json").read_text(encoding="utf-8"))
    prof = profiles[profile_name]
    dst_cfg_dir.mkdir(parents=True, exist_ok=True)

    for fname in (
        "config.json",
        "config_logging.json",
        "config_viewer.json",
        "config_sensors.json",
        "config_preprocess.json",
        "config_ros.json",
        "config_odometry_cpu.json",
        "config_sub_mapping_cpu.json",
        "config_global_mapping_cpu.json",
    ):
        raw = (src_glim_cfg_dir / fname).read_text(encoding="utf-8")
        data = json.loads(_strip_json_comments(raw))

        if fname == "config.json":
            data["global"]["config_odometry"] = "config_odometry_cpu.json"
            data["global"]["config_sub_mapping"] = "config_sub_mapping_cpu.json"
            data["global"]["config_global_mapping"] = "config_global_mapping_cpu.json"
        elif fname == "config_ros.json":
            g = data["glim_ros"]
            g["enable_local_mapping"] = True
            g["enable_global_mapping"] = True
            g["extension_modules"] = []
            g["imu_topic"] = prof["imu_topic"]
            g["points_topic"] = prof["points_topic"]
            g["acc_scale"] = prof["acc_scale"]
            g["ang_scale"] = 1.0
            g["playback_speed"] = 100.0
        elif fname == "config_global_mapping_cpu.json":
            gm = data["global_mapping"]
            gm["enable_optimization"] = bool(global_mapping)
        elif fname == "config_sensors.json":
            s = data["sensors"]
            s["T_lidar_imu"] = prof["T_lidar_imu"]
            s["imu_acc_noise"] = prof["imu_acc_noise"]
            s["imu_gyro_noise"] = prof["imu_gyro_noise"]
            s["imu_bias_noise_acc"] = prof["imu_bias_noise_acc"]
            s["imu_bias_noise_gyro"] = prof["imu_bias_noise_gyro"]
            s["autoconf_perpoint_times"] = False
            s["perpoint_relative_time"] = prof["perpoint_relative_time"]
            s["perpoint_time_scale"] = prof["perpoint_time_scale"]
            s["intensity_field"] = "intensity"
            s["ring_field"] = "ring"
        elif fname == "config_preprocess.json":
            p = data["preprocess"]
            p["distance_near_thresh"] = prof["distance_near_thresh"]
            p["distance_far_thresh"] = prof["distance_far_thresh"]
            p["downsample_resolution"] = prof["downsample_resolution"]
            p["random_downsample_target"] = prof["random_downsample_target"]
            p["num_threads"] = 4
        elif fname == "config_odometry_cpu.json":
            o = data["odometry_estimation"]
            o["registration_type"] = "VGICP"
            o["vgicp_resolution"] = prof["vgicp_resolution"]
            o["num_threads"] = 4

        (dst_cfg_dir / fname).write_text(json.dumps(data, indent=2), encoding="utf-8")


def _run_cmd(cmd: list[str], log_path: Path, timeout_s: int = 1800) -> tuple[int, float]:
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT, timeout=timeout_s, check=False)
    return int(proc.returncode), float(time.perf_counter() - t0)


def _write_meta(out_dir: Path, dataset: str, algo: str, status: str, wall_s: float, mode: str, note: str, failure_reason: str = "") -> None:
    meta = {
        "dataset": dataset,
        "algo": algo,
        "status": status,
        "runtime_wall_s": round(wall_s, 3),
        "mode": mode,
        "note": note,
        "eval_sim3": ("openvins" in algo or "mono" in algo),
    }
    if failure_reason:
        meta["failure_reason"] = failure_reason
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def run_kiss_icp(dataset: str, cache_dir: Path, run_dir: Path) -> None:
    out_dir = run_dir / dataset / "kiss_icp"
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = DATASET_SENSORS[dataset]
    bag_in = "/data/sensors_mcap" if dataset.startswith("M3DGR") else "/data/sensors_lio_mcap"
    for stale in (out_dir / "kiss_raw", out_dir / "results"):
        if stale.exists():
            shutil.rmtree(stale)

    uid_gid = f"{os.getuid()}:{os.getgid()}"
    # RosbagDataset 默认取 bag log_time；这里覆写 __getitem__ 改为取 msg.header.stamp，保证与 GT 同一时间基准
    script = f"""source /opt/ros/jazzy/setup.bash
python3 - <<'PY'
from pathlib import Path
import kiss_icp.datasets.rosbag as rb
import kiss_icp.pipeline as kp

def _getitem(self, idx):
    conn, _ts, raw = next(self.msgs)
    msg = self.bag.deserialize(raw, conn.msgtype)
    self.timestamps.append(float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9)
    return self.read_point_cloud(msg)

rb.RosbagDataset.__getitem__ = _getitem
ds = rb.RosbagDataset(data_dir=Path("{bag_in}"), topic="{spec['kiss_topic']}")
kp.OdometryPipeline(dataset=ds).run()
PY"""
    cmd = [
        "docker", "run", "--rm", "-u", uid_gid,
        "-v", f"{cache_dir / dataset}:/data:ro",
        "-v", f"{out_dir}:/out",
        "-w", "/out",
        "slam-bench-glim-kiss:local",
        "bash", "-lc", script,
    ]
    rc, wall_s = _run_cmd(cmd, out_dir / "run.log", timeout_s=1800)
    tum_files = sorted((out_dir / "results").rglob("*_poses_tum.txt")) if (out_dir / "results").exists() else []
    if rc == 0 and tum_files:
        shutil.copy2(tum_files[-1], out_dir / "traj.tum")
        _write_meta(out_dir, dataset, "kiss_icp", "ok", wall_s, "lidar_only", "KISS-ICP 纯激光点到点里程计基线")
    else:
        _write_meta(out_dir, dataset, "kiss_icp", "failed", wall_s, "lidar_only", "KISS-ICP 运行失败", f"rc={rc}, tum_found={len(tum_files)}")


def run_glim(dataset: str, cache_dir: Path, run_dir: Path, src_glim_cfg_dir: Path, *, global_mapping: bool) -> None:
    algo = "glim_global" if global_mapping else "glim_odom"
    out_dir = run_dir / dataset / algo
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = DATASET_SENSORS[dataset]

    cfg_dir = out_dir / "glim_cfg"
    _prepare_glim_config(src_glim_cfg_dir, cfg_dir, spec["glim_profile"], global_mapping=global_mapping)
    dump_dir = out_dir / "dump"
    if dump_dir.exists():
        shutil.rmtree(dump_dir)
    dump_dir.mkdir(parents=True, exist_ok=True)

    bag_in = "/data/sensors_mcap" if dataset.startswith("M3DGR") else "/data/sensors_lio_mcap"
    uid_gid = f"{os.getuid()}:{os.getgid()}"
    script = (
        "source /opt/ros/jazzy/setup.bash && source /opt/glim_ros/setup.bash && "
        f"ros2 run glim_ros glim_rosbag {bag_in} "
        "--ros-args -p config_path:=/cfg -p auto_quit:=true -p dump_path:=/dump"
    )
    cmd = [
        "docker", "run", "--rm", "-u", uid_gid,
        "-v", f"{cache_dir / dataset}:/data:ro",
        "-v", f"{cfg_dir}:/cfg:ro",
        "-v", f"{dump_dir}:/dump",
        "slam-bench-glim-kiss:local",
        "bash", "-lc", script,
    ]
    rc, wall_s = _run_cmd(cmd, out_dir / "run.log", timeout_s=2400)
    traj_imu = dump_dir / "traj_imu.txt"
    if rc == 0 and traj_imu.is_file() and traj_imu.stat().st_size > 0:
        shutil.copy2(traj_imu, out_dir / "traj.tum")
        mode = "lio_factor_graph_global" if global_mapping else "lio_factor_graph_odom"
        desc = "GLIM CPU-VGICP 因子图+全局回环优化" if global_mapping else "GLIM CPU-VGICP 局部滑窗因子图里程计"
        _write_meta(out_dir, dataset, algo, "ok", wall_s, mode, desc)
    else:
        _write_meta(out_dir, dataset, algo, "failed", wall_s, "lio", "GLIM 运行失败", f"rc={rc}")


def run_ros1_lio(dataset: str, algo: str, cache_dir: Path, run_dir: Path) -> None:
    out_dir = run_dir / dataset / algo
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = DATASET_SENSORS[dataset]

    if algo == "fast_lio2":
        cfg_rel = f"fast_lio/{spec['fast_lio_cfg']}"
        node_cmd = "rosrun fast_lio fastlio_mapping __name:=slam_node"
        odom_topic = "/Odometry"
        desc = "FAST-LIO2 ikd-Tree IEKF LIO 标准参考基线"
    elif algo == "voxelmap":
        cfg_rel = f"voxelmap/{spec['voxelmap_cfg']}"
        node_cmd = "rosrun voxel_map voxel_mapping_odom __name:=slam_node"
        odom_topic = "/aft_mapped_to_init"
        desc = "VoxelMap 自适应概率平面体素 LIO"
    elif algo == "ig_lio":
        cfg_rel = f"ig_lio/{spec['ig_lio_cfg']}"
        node_cmd = "rosrun ig_lio ig_lio_node __name:=slam_node"
        odom_topic = "/lio_odom"
        desc = "IG-LIO 增量 GICP + 体素紧耦合 LIO"
    else:
        raise ValueError(algo)

    rate = spec["ros1_rate"]
    uid_gid = f"{os.getuid()}:{os.getgid()}"
    inner = f"""
set -e
source /opt/ros/noetic/setup.bash
source /ws/devel/setup.bash
roscore -p 11311 &
ROSCORE_PID=$!
sleep 2
rosparam set /use_sim_time true
rosparam load /cfg/{cfg_rel}
python3 /opt/record_odom_tum.py --topic {odom_topic} --output /out/traj.tum &
REC_PID=$!
{node_cmd} &
NODE_PID=$!
sleep 2
rosbag play --clock -r {rate} /data/sensors.bag
sleep 4
kill -INT $NODE_PID $REC_PID 2>/dev/null || true
wait $REC_PID 2>/dev/null || true
kill $ROSCORE_PID 2>/dev/null || true
"""
    extra_mounts: list[str] = []
    if algo == "ig_lio":
        (out_dir / "ig_lio_result").mkdir(parents=True, exist_ok=True)
        (out_dir / "ig_lio_log").mkdir(parents=True, exist_ok=True)
        extra_mounts = [
            "-v", f"{out_dir / 'ig_lio_result'}:/ws/src/ig_lio/result",
            "-v", f"{out_dir / 'ig_lio_log'}:/ws/src/ig_lio/log",
        ]
    cmd = [
        "docker", "run", "--rm", "-u", uid_gid,
        "-e", "HOME=/tmp", "-e", "ROS_HOME=/tmp/.ros",
        "-v", f"{cache_dir / dataset}:/data:ro",
        "-v", f"{CONFIGS_DIR}:/cfg:ro",
        "-v", f"{out_dir}:/out",
        *extra_mounts,
        "slam-bench-lio-vio-noetic:local",
        "bash", "-lc", inner,
    ]
    timeout_s = max(600, int(spec["ros1_duration_hint_s"] / max(rate, 0.5) * 3.0) + 120)
    rc, wall_s = _run_cmd(cmd, out_dir / "run.log", timeout_s=timeout_s)
    traj = out_dir / "traj.tum"
    if traj.is_file() and traj.stat().st_size > 0:
        _write_meta(out_dir, dataset, algo, "ok", wall_s, "lio", f"{desc} (bag 回放 {rate}x)")
    else:
        _write_meta(out_dir, dataset, algo, "failed", wall_s, "lio", f"{desc} 失败", f"rc={rc}, empty_traj")


def run_openvins(dataset: str, cache_dir: Path, run_dir: Path) -> None:
    out_dir = run_dir / dataset / "openvins"
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = DATASET_SENSORS[dataset]
    ov_dir = spec["openvins_dir"]
    uid_gid = f"{os.getuid()}:{os.getgid()}"
    inner = f"""
set -e
source /opt/ros/noetic/setup.bash
source /ws/devel/setup.bash
roscore -p 11311 &
ROSCORE_PID=$!
sleep 2
python3 /opt/record_odom_tum.py --topic /ov_msckf/odomimu --output /out/traj.tum &
REC_PID=$!
sleep 1
rosrun ov_msckf ros1_serial_msckf __name:=ov_msckf \
  _path_bag:=/data/sensors.bag \
  _bag_start:=0.0 \
  _bag_durr:=-1 \
  _verbosity:=INFO \
  _config_path:=/cfg/openvins/{ov_dir}/estimator_config.yaml \
  _use_stereo:=false \
  _max_cameras:=1 \
  _save_total_state:=false \
  _record_timing_information:=false || true
sleep 2
kill -INT $REC_PID 2>/dev/null || true
wait $REC_PID 2>/dev/null || true
kill $ROSCORE_PID 2>/dev/null || true
"""
    cmd = [
        "docker", "run", "--rm", "-u", uid_gid,
        "-e", "HOME=/tmp", "-e", "ROS_HOME=/tmp/.ros",
        "-v", f"{cache_dir / dataset}:/data:ro",
        "-v", f"{CONFIGS_DIR}:/cfg:ro",
        "-v", f"{out_dir}:/out",
        "slam-bench-lio-vio-noetic:local",
        "bash", "-lc", inner,
    ]
    rc, wall_s = _run_cmd(cmd, out_dir / "run.log", timeout_s=1800)
    traj = out_dir / "traj.tum"
    if traj.is_file() and traj.stat().st_size > 0:
        _write_meta(out_dir, dataset, "openvins", "ok", wall_s, "vio_msckf", "OpenVINS MSCKF 单目惯性离线串行评测（含在线外参标定）")
    else:
        _write_meta(out_dir, dataset, "openvins", "failed", wall_s, "vio_msckf", "OpenVINS 运行失败", f"rc={rc}")


def run_orbslam3(dataset: str, cache_dir: Path, run_dir: Path, *, mode: str) -> None:
    algo = f"orbslam3_{mode}"
    spec = DATASET_SENSORS[dataset]
    cfg_file = spec["orb_rgbd_cfg"] if mode == "rgbd_imu" else spec["orb_mono_cfg"]
    if not cfg_file:
        return
    out_dir = run_dir / dataset / algo
    out_dir.mkdir(parents=True, exist_ok=True)
    uid_gid = f"{os.getuid()}:{os.getgid()}"
    cmd = [
        "docker", "run", "--rm", "-u", uid_gid,
        "-v", f"{cache_dir / dataset / 'orbslam3'}:/ds:ro",
        "-v", f"{CONFIGS_DIR / 'orbslam3'}:/cfg:ro",
        "-v", f"{out_dir}:/out",
        "slam-bench-orbslam3:local",
        "/opt/ORB_SLAM3/orbslam3_bench_runner",
        mode,
        "/opt/ORB_SLAM3/Vocabulary/ORBvoc.txt",
        f"/cfg/{cfg_file}",
        "/ds",
        "/out/traj.tum",
        "/out/traj_kf.tum",
    ]
    rc, wall_s = _run_cmd(cmd, out_dir / "run.log", timeout_s=1800)
    traj = out_dir / "traj.tum"
    if rc == 0 and traj.is_file() and traj.stat().st_size > 0:
        desc = "ORB-SLAM3 RGB-D 惯性离线评测" if mode == "rgbd_imu" else "ORB-SLAM3 单目惯性离线评测"
        _write_meta(out_dir, dataset, algo, "ok", wall_s, mode, desc)
    else:
        _write_meta(out_dir, dataset, algo, "failed", wall_s, mode, f"ORB-SLAM3 ({mode}) 运行失败", f"rc={rc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="运行多算法 LIO/VIO 基线对比")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--src-glim-cfg", type=Path, required=True, help="src_repos/glim/config 路径")
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_SENSORS.keys()))
    parser.add_argument(
        "--algos",
        nargs="+",
        default=["kiss_icp", "glim_odom", "glim_global", "fast_lio2", "voxelmap", "ig_lio", "openvins", "orbslam3_mono_imu", "orbslam3_rgbd_imu"],
    )
    args = parser.parse_args()

    for ds in args.datasets:
        if ds not in DATASET_SENSORS:
            raise ValueError(f"未知数据集: {ds}")
        for algo in args.algos:
            print(f"[RUN] dataset={ds} algo={algo}", flush=True)
            if algo == "kiss_icp":
                run_kiss_icp(ds, args.cache_dir, args.run_dir)
            elif algo == "glim_odom":
                run_glim(ds, args.cache_dir, args.run_dir, args.src_glim_cfg, global_mapping=False)
            elif algo == "glim_global":
                run_glim(ds, args.cache_dir, args.run_dir, args.src_glim_cfg, global_mapping=True)
            elif algo in ("fast_lio2", "voxelmap", "ig_lio"):
                run_ros1_lio(ds, algo, args.cache_dir, args.run_dir)
            elif algo == "openvins":
                run_openvins(ds, args.cache_dir, args.run_dir)
            elif algo == "orbslam3_mono_imu":
                run_orbslam3(ds, args.cache_dir, args.run_dir, mode="mono_imu")
            elif algo == "orbslam3_rgbd_imu":
                run_orbslam3(ds, args.cache_dir, args.run_dir, mode="rgbd_imu")
            else:
                raise ValueError(f"未知算法: {algo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
