"""冻结输入和代码身份后回放两序列、两种窗和三种原生反馈。评分在独立进程中进行。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import os
from pathlib import Path
import subprocess
import time

from embodied_navigation.localization_mapping.fast_livo2_source import FAST_LIVO2_BUILD_PATCHES
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEQUENCES = ("Corridor02", "Dynamic03")
CASES = tuple(product(("fifo", "adaptive"), ("1", "2", "3")))


def revision(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def save(path, payload):
    atomic_write_json(path, payload, indent=2, ensure_ascii=False, allow_nan=False)


def run_case(executable, directory, output, mode, arm):
    output.mkdir(parents=True, exist_ok=False)
    environment = dict(os.environ, DEMO_RUN_DIR=str(output), ROS_LOG_DIR=str(output / "roslog"),
                       ROS_AUTOMATIC_DISCOVERY_RANGE="OFF", ROS_DOMAIN_ID=str(160 + int(arm) + 4*(mode == "fifo")))
    command = ["time", "-o", str(output / "resources.txt"), "-f", "%e %M",
               str(executable), str(directory / "input.bin"), str(output), mode, arm,
               "--ros-args", "--params-file", str(directory / "config.yaml")]
    start = time.monotonic()
    with (output / "run.log").open("xb") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
    record = dict(returncode=result.returncode, seconds=time.monotonic() - start, command=command,
                  files={p.name: sha256_file(p) for p in sorted(output.glob("*.txt"))})
    save(output / "receipt.json", record)
    print(directory.name, mode, arm, result.returncode, round(record["seconds"], 2), flush=True)
    return record["returncode"]


def run(binary, inputs, output, workers):
    output.mkdir(parents=True, exist_ok=False)
    local = ROOT / "src/embodied_navigation/localization_mapping/midterm_map/native"
    sources = [*local.glob("*.*"), HERE / "input.hpp", HERE / "replay.cpp", HERE / "CMakeLists.txt",
               HERE / "matrix.py", *(ROOT / "third_party/fast_livo2/patches" / name for name in FAST_LIVO2_BUILD_PATCHES),
               local.parents[1] / "backend/_cpp/slam_backend_accel.cpp"]
    receipt = dict(
        branch=revision("branch", "--show-current"), commit=revision("rev-parse", "HEAD"),
        status=revision("status", "--short"), workers=workers, executable=sha256_file(binary),
        library=sha256_file(binary.parents[1] / "install/ros/lib/libfast_livo2_core.so"),
        sources={str(p.relative_to(ROOT)): sha256_file(p) for p in sources},
        inputs={}, results={}, state="running", frame="IMU", stamp="相机测量时刻，整数纳秒",
        report=str((HERE / "REPORT.md").relative_to(ROOT)),
    )
    manifest = output / "manifest.json"
    save(manifest, receipt)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name in SEQUENCES:
            directory = inputs / name
            meta = load_json(directory / "manifest.json")
            for filename, key in (("input.bin", "input_sha256"), ("config.yaml", "config_sha256")):
                if sha256_file(directory / filename) != meta[key]:
                    raise ValueError(f"{name} 冻结输入不符 {filename}")
            receipt["inputs"][name] = meta
            jobs = {
                f"{mode}-{arm}": pool.submit(run_case, binary, directory, output / name / f"{mode}-{arm}", mode, arm)
                for mode, arm in CASES
            }
            receipt["results"][name] = {key: task.result() for key, task in jobs.items()}
            save(manifest, receipt)
    failed = any(code for row in receipt["results"].values() for code in row.values())
    receipt["state"] = "failed" if failed else "complete"
    save(manifest, receipt)
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="原生回放可执行文件")
    parser.add_argument("inputs", type=Path, help="两个已冻结输入的父目录")
    parser.add_argument("output", type=Path, help="新建本次矩阵目录")
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 7))
    args = parser.parse_args()
    raise SystemExit(run(args.binary.resolve(), args.inputs.resolve(), args.output.resolve(), args.workers))
