"""测量短窗的边界测试和独立反查。"""
import argparse
from decimal import Decimal
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from extract import SEQUENCES, TOPIC, Trajectory, measure
from embodied_navigation.common.runtime_io import load_json, sha256_file


class InputTests(unittest.TestCase):
    def setUp(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pose.tum"
            path.write_text("1.000000000 0 0 0 0 0 0 1\n"
                            "1.100000000 1 0 0 0 0 1 0\n"
                            "1.300000000 1 0 0 0 0 1 0\n")
            self.trace = Trajectory(path)

    def test_pose_gap(self):
        ns = np.array([999999999, 1000000000, 1100000000, 1100000001, 1300000000, 1300000001])
        np.testing.assert_array_equal(self.trace.valid(ns), [False, True, True, False, True, False])

    def test_footprint_and_stamp(self):
        pts = np.zeros(8, dtype=[("t", "<u4"), ("ring", "u1"), ("intensity", "f4"),
                                 ("x", "f4"), ("y", "f4"), ("z", "f4")])
        pts["x"] = [1., 1., 0.5, 12., 12.01, np.nan, 0.49, 1.]
        pts["t"][:2] = [50_000_000, 60_000_000]
        pts["ring"][-1] = 4
        cfg = dict(preprocess=dict(scan_line=4),
                   extrin_calib=dict(extrinsic_T=[1., 0., 0.], extrinsic_R=np.eye(3)))
        values, count = measure(pts, 10**9, 1_060_000_000, self.trace, cfg)
        self.assertEqual(count, (8, 3, 3, 3))
        np.testing.assert_array_equal(values["sample"], [0, 2, 3])
        np.testing.assert_array_equal(values["time_ns"], [1_050_000_000, 10**9, 10**9])
        np.testing.assert_allclose(values["origin"][0], [.5, 1., 0.], atol=1e-14)
        np.testing.assert_allclose(values["xyz"][0], [.5, 2., 0.], atol=1e-14)


def verify(data, output, name):
    """逐条回取 MCAP，另以相对旋转向量复算每帧抽取的五个世界坐标。"""
    import rosbag2_py as ros
    from sensor_msgs.msg import PointCloud2
    from rclpy.serialization import deserialize_message
    from sensor_msgs_py.point_cloud2 import read_points

    meta = load_json(output / f"{name}.json")
    path = output / f"{name}.npz"
    if sha256_file(path) != meta["sha256"]:
        raise ValueError("输入摘要不符")
    sources = meta["sources"]
    bag = next(data / k for k in sources if k.endswith(".mcap")).parent
    trace = next(data / k for k in sources if k.endswith(".tum"))
    motion = np.loadtxt(trace, dtype=str)
    stamps = np.array([int(Decimal(v) * 10**9) for v in motion[:, 0]])
    pos = motion[:, 1:4].astype(float)
    quats = Rotation.from_quat(motion[:, 4:].astype(float))
    ext = meta["extrinsic"]
    calib = np.reshape(ext["extrinsic_R"], (3, 3))

    def pose(t):
        b = int(np.searchsorted(stamps, t))
        a = b - 1
        u = (t - stamps[a]) / (stamps[b] - stamps[a])
        rel = (quats[a].inv() * quats[b]).as_rotvec()
        return pos[a] * (1 - u) + pos[b] * u, quats[a] * Rotation.from_rotvec(u * rel)

    with np.load(path, allow_pickle=False) as arrays:
        z = dict(arrays)
    np.testing.assert_array_equal(z["window"], np.repeat(range(3), 30))
    np.testing.assert_array_equal(z["offsets"][[0, -1]], [0, len(z["xyz"])])
    if not np.all(np.diff(z["frame"]) > 0):
        raise ValueError("原始包号有重复")
    reader = ros.SequentialReader()
    reader.open(ros.StorageOptions(uri=str(bag), storage_id="mcap"), ros.ConverterOptions("", ""))
    reader.set_filter(ros.StorageFilter(topics=[TOPIC]))
    i, error = 0, 0.
    for packet in range(int(z["frame"][-1]) + 1):
        _, buf, stamp = reader.read_next()
        if packet != z["frame"][i]:
            continue
        frame = read_points(deserialize_message(buf, PointCloud2), skip_nans=False)
        a, b = z["offsets"][i:i + 2]
        indices = z["sample"][a:b]
        if stamp != z["stamp_ns"][i] or not 0 < b - a <= 8000 or not np.all(np.diff(indices) > 0):
            raise ValueError("时间、长度或样本索引异常")
        rows = frame[indices]
        lidar = np.column_stack([rows[k] for k in "xyz"])
        times = stamp + rows["t"].astype(np.int64)
        np.testing.assert_array_equal(z["lidar"][a:b], lidar)
        np.testing.assert_array_equal(z["time_ns"][a:b], times)
        np.testing.assert_array_equal(z["ring"][a:b], rows["ring"])
        start = meta["start_ns"][z["window"][i]]
        if times.min() < start or times.max() >= start + 6 * 10**9:
            raise ValueError("观测越窗")
        p, r = pose(stamp)
        np.testing.assert_allclose(z["T_world_body"][i, :3], np.column_stack([r.as_matrix(), p]), atol=1e-11, rtol=0.)
        for k in np.linspace(0, len(rows) - 1, 5, dtype=int):
            p, r = pose(times[k])
            org = p + r.apply(ext["extrinsic_T"])
            xyz = org + r.apply(calib @ lidar[k])
            error = max(error, np.linalg.norm(org - z["origin"][a+k]), np.linalg.norm(xyz - z["xyz"][a+k]))
        i += 1
    if not np.isfinite(z["xyz"]).all() or not np.isfinite(z["origin"]).all() or error > 1e-10:
        raise ValueError("世界系端点或光心复核失败")
    print(name, "frames", i, "rays", len(z["sample"]), "max_error_m", error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", nargs=2, type=Path)
    args = parser.parse_args()
    if args.verify:
        for seq in SEQUENCES:
            verify(*args.verify, seq)
    else:
        unittest.main()
