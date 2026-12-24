"""评分侧检查每束的相对运动误差。实收量程不变，分别消去每个扫描参考系的绝对位姿。"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points
from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from observations import Training, optical_axes, read_beams
from shutter import exposure_pose
from render_clock import wire_ticks
from robot_stream import archive_inputs
from embodied_navigation.localization_mapping.midterm_map import MidtermSpatialMap
from sweep_alignment import align_packet, sweep_path


def error_summary(arrays):
    """按逐束误差数组汇总相对运动偏差。"""
    values = np.concatenate(arrays)
    median, tail = np.percentile(values, [50, 95])
    return dict(n=len(values), median_mm=float(median), p95_mm=float(tail),
                mean_mm=float(np.mean(values, dtype=np.float64)), within_cm=float((values <= 10).mean()))


def evaluate(survey, reference, controls, archive, output):
    """在各扫自身参考系中比较归档光束和对照运动。"""
    source = Training.open(survey/"fusion")
    ideal = reference/"ideal"
    with np.load(ideal/"path.npz") as truth, np.load(reference/"truth.npz") as poses:
        full = np.concatenate([truth["history"], truth["camera"]])
        offset = len(truth["history"])
        exposure = np.stack([exposure_pose(full, i+offset) for i in range(len(truth["camera"]))])
        camera = truth["camera"]
        body = poses["body"]
    with np.load(survey/"stream.npz") as stream:
        header = body @ inverse_transform(stream["T_cb"])
        times = wire_ticks(stream["stamp_ns"])
    ix = np.asarray(list(map(int, source.keys)))
    clock = load_json(controls/"rigid/stamps.json")
    sweeps = load_json(controls/"rigid/sweeps.json")
    paths, _, stamps = archive_inputs(archive)
    np.testing.assert_array_equal(times, wire_ticks(stamps))
    max_skew = 0
    errors = defaultdict(lambda: defaultdict(list))
    for j, (k, i) in enumerate(zip(source.keys, ix)):
        # 参考光束在渲染关键点系中。按各条轨迹的比较时刻转到曝光系或消息系。
        gt = read_beams(ideal, k)
        lengths = np.linalg.norm(gt[0]-gt[1], axis=1)
        native = MidtermSpatialMap().ingest_snapshot_bridge_dir(paths[i])
        with np.load(source.root/"laser"/(k+".npz")) as packet:
            np.testing.assert_array_equal(native.source_indices, packet["raw_index"])
            t_scan = native.stamp_ns + native.point_time_offsets_ns
            t_bag = packet["stamp_ns"] + packet["dt_ns"].astype(np.int64)
            max_skew = max(max_skew, int(np.abs(t_scan-t_bag).max()))

        def collect(label, pair, base):
            distance = np.linalg.norm(pair[0]-pair[1], axis=1)
            # 原生臂补入的光心杆臂由测得角速度插值，和前端积分存在小量程差，单列实测值。
            if label != "native":
                np.testing.assert_allclose(distance, lengths, rtol=2.e-6, atol=3.e-6)
            errors[label]["range"].append(np.abs(distance-lengths)*1000)
            transform = inverse_transform(base) @ camera[i]
            for name, points, target in zip(("endpoint", "origin"), pair, gt):
                delta = np.linalg.norm(points-transform_points(transform, target), axis=1)
                errors[label][name].append((delta*1000).astype(np.float32))

        collect("fusion", read_beams(source.root, k), camera[i])
        collect("native", read_beams(survey/"trajectory", k), header[i])
        for arm in ("rigid", "local", "repeated", "odometry"):
            collect(arm, read_beams(controls/arm, k), exposure[i])
        with np.load(controls/"rigid/laser"/(k+".npz")) as raw:
            # 参考机位给旧运动模型，单独测固定窗口和抽帧间隔带来的偏差。
            for name, stamps, path, idx, width in (
                ("sparse_cubic", times[ix], exposure[ix], j, 13),
                ("dense_cubic", times, exposure, i, 13),
                ("dense_linear", times, exposure, i, 0),
            ):
                frame = sweep_path(path, stamps, idx, sweeps[k][0], clock[k][1], width)
                rays = align_packet(k, raw, clock[k][1], sweeps[k], frame)
                collect(name, (optical_axes(rays.points_lidar), optical_axes(rays.ray_origins_lidar)), exposure[i])
    results = {}
    for arm, terms in errors.items():
        results[arm] = {name: error_summary(samples) for name, samples in terms.items()}
        print(arm, *(round(results[arm][name][key], 3) for name in ("origin", "endpoint")
                      for key in ("median_mm", "p95_mm", "within_cm")), flush=True)
    results["max_native_time_error_ns"] = max_skew
    atomic_write_json(output, results, indent=2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("survey", "reference", "controls", "archive", "output"):
        cli.add_argument(name, type=Path)
    evaluate(**vars(cli.parse_args()))
