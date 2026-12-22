"""从录包导出、前端标定和 MapStore 重建可视化场景。无需原生逐束归档或仿真评分文件。"""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file


def recording_receipt(mission, sensors):
    """同一录包的插值派生版与原版不能共用 IMU 摘要。"""
    return dict(map=sha256_file(mission/"map/map.json"), calibration=sha256_file(mission/"observer/preflight.json"),
                recording=sha256_file(sensors/"recording.json"), mount=sha256_file(sensors/"mount.json"),
                post=sha256_file(sensors/"post_vio_odometry.npz"), imu=sha256_file(sensors/"imu.npz"),
                scans=sha256_file(sensors/"scans.json") if (sensors/"scans.json").is_file() else None)


def prepare_surveys(invoke, project, visits, frames, region, samples, test_count, budget):
    """每趟独立取帧、隔离留出集和恢复扫内运动，最后仅拼接训练数据。"""
    scan = frames/"fusion"
    sources = []
    for index, (mission, sensors) in enumerate(visits):
        group = frames if len(visits) == 1 else frames/f"walk_{index}"
        source = group/"fusion"
        invoke(project/"robot_stream.py", mission, sensors, group, "--region", *region,
               "--samples", samples, "--test-count", test_count)
        invoke(project/"render_clock.py", sensors, group, source, "--clock", "inertial", "--initial", "imu")
        sources.append(source)
    if len(sources) == 1:
        invoke(project/"map_refine.py", scan, scan/"camera.json", scan/"planes.json")
        invoke(project/"camera_poses.py", scan, scan/"planes.json", scan, scan/"photo.json")
    else:
        extra = ["--additional", *sources[2:]] if len(sources) > 2 else []
        invoke(project/"join_visits.py", *sources[:2], scan, "--budget", budget, *extra)
    return scan


def rebuild(mission, sensors, output, region, samples, test_count, revisit=(), budget="all"):
    """按阶段启动已有入口，及时释放大数组和显存。重建不运行评分进程。"""
    project = Path(__file__).resolve().parent
    surface = project.parent / "isaac-surface-reconstruction"
    frames = output / "survey"
    visits = [(mission, sensors), *revisit]
    # 调用者只需配置仓库和依赖。不同实验目录的模块搜索顺序由入口统一设置。
    env = os.environ.copy()
    paths = [str(project), str(surface), str(project.parents[1]/"src"), env.get("PYTHONPATH")]
    env["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
    model = output / "models/fusion"
    field, fit = model / "field", model / "fit"
    look = output / "look/fusion"
    delivery = output / "delivery/fusion"
    output.mkdir(parents=True)
    model.mkdir(parents=True)
    runs = []
    receipts = [recording_receipt(src, recording) for src, recording in visits]

    def invoke(script, *args):
        command = [str(a) for a in (script, *args)]
        started = time.monotonic()
        subprocess.run([sys.executable, "-B", *command], check=True, env=env)
        runs.append(dict(script=script.name, seconds=time.monotonic()-started))

    scan = prepare_surveys(invoke, project, visits, frames, region, samples, test_count, budget)
    invoke(surface/"reconstruct.py", scan, field, "--sensor", "laser", "--pitch", .024, "--poses", scan/"planes.json")
    invoke(surface/"surface_adjust.py", scan, field, fit, "--poses", scan/"planes.json", "--ratio", .25)
    invoke(surface/"bind_disks.py", scan, fit/"refined.npz", look, "--poses", scan/"photo.json", "--spacing", .019)
    invoke(surface/"texture_atlas.py", scan, look, scan/"photo.json", look/"baked", "--spacing", .0069)
    invoke(surface/"atlas_filter.py", look/"baked", look/"filtered")
    invoke(surface/"export_scene.py", delivery, "--binding", look, "--atlas", look/"filtered")
    atomic_write_json(output/"rebuild.json", dict(
        samples=len(load_json(scan/"training.json")["keys"]), held=test_count*len(visits),
        region=region, steps=runs, visits=receipts, budget=budget,
        **(receipts[0] if len(visits) == 1 else {}),
        mesh=sha256_file(fit/"refined.npz"), scene=sha256_file(delivery/"scene.glb")), indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mission", "sensors", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--region", nargs=6, type=float, required=True)
    parser.add_argument("--revisit", nargs=2, type=Path, action="append", default=[], metavar=("MISSION", "SENSORS"),
                        help="相同起点配置下的另一次独立行走，允许多次指定")
    parser.add_argument("--budget", choices=["all", "shared"], default="all",
                        help="使用所有训练帧，或让各趟共用单趟帧数预算")
    parser.add_argument("--samples", type=int, default=299)
    parser.add_argument("--test-count", type=int, default=90)
    rebuild(**vars(parser.parse_args()))
