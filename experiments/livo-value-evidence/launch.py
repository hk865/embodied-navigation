"""在独立目录运行单组真实 FAST-LIVO2 回放并记录发布与写图证据。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import resource
import subprocess
import time

import numpy as np
import yaml


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("install", "library", "bag", "template", "output"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--seconds", type=float, default=0.0)
    p.add_argument("--fraction", type=float, default=0.65)
    p.add_argument("--uncertain", type=float, default=0.25)
    p.add_argument("--map-stride", type=int, default=1)
    p.add_argument("--extra", type=Path)
    return p.parse_args()


def prepare(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    for name in ("camera.yaml", "transport.xml"):
        shutil.copyfile(args.template / name, out / name)
    cfg = yaml.safe_load((args.template / "frontend.yaml").read_text())
    params = cfg["/**"]["ros__parameters"]
    params.get("unified_map", {}).pop("observation_stream_path", None)
    params["experiment"] = dict(mcap=str(args.bag), seconds=args.seconds, record=True)
    if args.arm != "ref":
        s, d, v = args.arm
        params["experiment"].update(
            support=bool(int(s)), dynamic=int(d), visual="OGWM".index(v),
            fraction=args.fraction, uncertain=args.uncertain, map_stride=args.map_stride)
    if args.extra:
        params["experiment"].update(yaml.safe_load(args.extra.read_text()))
    (out / "frontend.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return params["experiment"]


def execute(args, env, report):
    out = args.output
    server = Path(shutil.which("ros2")).parents[1] / "lib/demo_nodes_cpp/parameter_blackboard"
    exe = args.install / "fast_livo2_ros/lib/fast_livo2_ros/fastlivo_mapping"
    lib = args.library/"libfast_livo2_core.so"
    ldd = subprocess.check_output(["ldd", str(exe)], env=env, text=True)
    if str(lib) not in ldd:
        raise RuntimeError("unexpected library selection")
    report.update(binary=sha(exe), library=sha(lib))
    camera = ["--ros-args", "--params-file", "camera.yaml"]
    with (out / "camera.log").open("w") as log:
        board = subprocess.Popen([server, *camera], cwd=out, env=env,
                                 stdout=log, stderr=subprocess.STDOUT)
        try:
            time.sleep(.25)
            if board.poll() is not None:
                raise RuntimeError("camera server failed")
            with (out / "frontend.log").open("w") as log2:
                cmd = [exe, *camera, "--params-file", "frontend.yaml"]
                t = time.monotonic()
                child = subprocess.run(cmd, cwd=out, stdout=log2, stderr=subprocess.STDOUT, env=env)
                report.update(peak_child_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, elapsed_s=time.monotonic()-t, code=child.returncode)
                child.check_returncode()
        finally:
            if board.poll() is None:
                board.send_signal(signal.SIGINT)
                try:
                    board.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    board.kill()
                    board.wait()
            report.update(board=board.returncode)


def audit(args, report):
    out = args.output
    def csv(f):
        return np.genfromtxt(out/f, names=True, delimiter=",", encoding="utf8", dtype=None)

    raw = csv("input.csv")
    report["input"] = dict(zip(raw.dtype.names, raw.tolist()))
    if args.seconds == 0:
        meta = yaml.safe_load((args.bag/"metadata.yaml").read_text())["rosbag2_bagfile_information"]
        expected = sum(t["message_count"] for t in meta["topics_with_message_count"])
        if sum(report["input"][k] for k in ("imu","lidar","image")) != expected:
            raise ValueError("record count mismatch")
    for key in ("aft_mapped_to_init", "post_vio_odometry"):
        path = out/(key+".tum")
        pose = np.loadtxt(path, ndmin=2)
        if not len(pose) or not np.isfinite(pose).all() or (np.diff(pose[:, 0]) <= 0).any():
            raise ValueError("invalid pose output")
        report[key] = dict(n=len(pose), start=pose[0,0], end=pose[-1,0], sha256=sha(path))
    updates = np.atleast_1d(csv("image_updates.csv"))
    if len(updates) != report["post_vio_odometry"]["n"]:
        raise ValueError("incomplete VIO status")
    report.update(applied=int(updates["updated"].sum()), windows=sha(out/"windows.csv"),
                  calib=sha(out/"camera.yaml"), frontend=sha(out/"frontend.yaml"))
    t = csv("processing.csv")
    report["timing_ms"] = {str(stage): np.percentile(t["cost_ms"][t["stage"]==stage],
                                                       [50,95,99,100]).tolist()
                            for stage in np.unique(t["stage"])}
    report["complete"] = True


def main():
    args = arguments()
    output = args.output
    report = dict(arm=args.arm, data=str(args.bag), complete=False,
                  cpu=sorted(os.sched_getaffinity(0)), domain=os.environ["ROS_DOMAIN_ID"])
    report["config"] = prepare(args)
    env = dict(os.environ, TMPDIR=str(output), ROS_HOME=str(output/"ros"),
               ROS_LOG_DIR=str(output/"logs"), FASTRTPS_DEFAULT_PROFILES_FILE=str(output/"transport.xml"),
               LD_LIBRARY_PATH=str(args.library)+":"+os.environ["LD_LIBRARY_PATH"])
    try:
        execute(args, env, report)
        audit(args, report)
    finally:
        (output / "receipt.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
        print(output.name, report.get("elapsed_s"), report.get("post_vio_odometry",{}).get("n"),
              report.get("applied"), report["complete"], flush=True)


if __name__ == "__main__":
    main()
