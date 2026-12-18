"""用原始 Pandar、IMU、图像光流和有支撑的参考位姿交叉检查 Hilti 时序。"""

from __future__ import annotations

import json

import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.geometry.rigid import transform_points
from embodied_navigation.perception.livo_recording import MESSAGE_TYPES, read_mcap


def _check_timestamps(bag, frames, points):
    """对每扫首尾和每 31 个点取一，直接比较原始浮点秒和相对纳秒。"""
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    store = get_typestore(Stores.ROS1_NOETIC)
    errors = []
    count = 0
    with Reader(bag) as reader:
        channels = [c for c in reader.connections if c.topic == "/hesai/pandar"]
        for i, (conn, stamp, raw) in enumerate(reader.messages(connections=channels)):
            msg = store.deserialize_ros1(raw, conn.msgtype)
            if stamp != frames["scan_ns"][i] or msg.point_step != 48:
                raise ValueError("scan source clock or point layout mismatch")
            offset = next(f.offset for f in msg.fields if f.name == "timestamp")
            seconds = np.ndarray(msg.width, dtype="<f8", buffer=msg.data, offset=offset, strides=(48,))
            idx = np.unique(np.r_[np.arange(0, msg.width, 31), msg.width-1])
            observed = points["t"][frames["offsets"][i] + idx].astype(np.int64)
            errors.append(float(np.abs((stamp+observed)/1e9 - seconds[idx]).max()))
            count += len(idx)
    return dict(raw_scans=len(errors), raw_samples=count, max_absolute_time_difference_s=max(errors))


def _track(previous, current, features):
    """正反两次稀疏 LK，拒绝图像范围外或往返误差超过一像素的对应。"""
    import cv2

    if features is None:
        return np.empty((0, 2)), np.empty((0, 2))
    forward, valid, _ = cv2.calcOpticalFlowPyrLK(previous, current, features, None)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(current, previous, forward, None)
    good = (valid[:, 0] > 0) & (reverse[:, 0] > 0)
    good &= (np.linalg.norm(back - features, axis=2)[:, 0] < 1.)
    good &= np.all((forward[:, 0] >= 0) & (forward[:, 0] < current.shape[::-1]), axis=1)
    return features[good, 0], forward[good, 0]


class _Projection:
    """只在同一扫有真实参考时使用线性平移和球面旋转插值。"""

    def __init__(self, reference, cfg, camera, cam):
        self.time = reference[:, 0]
        self.position = interp1d(self.time, reference[:, 1:4], axis=0)
        self.attitude = Slerp(self.time, Rotation.from_quat(reference[:, 4:]))
        self.offset = cfg["time_offset"]["img_time_offset"]
        self.camera = PinholeCamera(*(camera["cam_" + name] for name in ("fx", "fy", "cx", "cy")))
        ext = cfg["extrin_calib"]
        self.T_IL = np.eye(4)
        self.T_IL[:3, :3] = np.array(ext["extrinsic_R"]).reshape(3, 3)
        self.T_IL[:3, 3] = ext["extrinsic_T"]
        self.T_CI = np.array(cam["T_cam_imu"])

    def _pose(self, t):
        pose = np.eye(4)
        pose[:3, :3] = self.attitude(t).as_matrix()
        pose[:3, 3] = self.position(t)
        return pose

    def supported(self, start, end):
        a = np.searchsorted(self.time, start, side="right") - 1
        b = np.searchsorted(self.time, end)
        return a >= 0 and b < len(self.time) and np.diff(self.time[a:b+1]).max() <= 0.15

    def _depth(self, sweep, scan_t, image_t, pixels):
        xyz = np.column_stack([sweep[k] for k in "xyz"])
        local = transform_points(self.T_IL, xyz)
        rough = transform_points(self.T_CI, local)
        # 多留视场边界，避免粗筛丢弃旋转后进入画面的量测。
        keep = ((rough[:, 2] > .25) & (rough[:, 2] < 25.)
                & (np.abs(rough[:, 0]) < rough[:, 2]*2.))
        t = scan_t + sweep["t"][keep] * 1e-9
        world = self.attitude(t).apply(local[keep]) + self.position(t)
        optical = transform_points(self.T_CI @ np.linalg.inv(self._pose(image_t)), world)
        optical = optical[(optical[:, 2] >= .6) & (optical[:, 2] <= 15.)]
        projected = self.camera.project(optical)
        distances, ids = cKDTree(projected).query(pixels)
        mask = distances <= 8.
        return mask, optical[ids[mask], 2]

    def compare(self, sweep, scan_t, first, second, points, matches):
        mask, depth = self._depth(sweep, scan_t, first+self.offset, points)
        if not len(depth):
            return None
        start = self.camera.backproject(*points[mask].T, depth)
        options = [(self.offset, self.T_CI), (0., self.T_CI), (-self.offset, self.T_CI),
                   (self.offset-.1, self.T_CI), (self.offset+.1, self.T_CI),
                   (self.offset, np.linalg.inv(self.T_CI))]
        errors = []
        for shift, extrinsic in options:
            relative = np.linalg.inv(self._pose(second+shift)) @ self._pose(first+shift)
            camera_delta = extrinsic @ relative @ np.linalg.inv(extrinsic)
            prediction = self.camera.project(transform_points(camera_delta, start))
            errors.append(np.linalg.norm(prediction - matches[mask], axis=1))
        return np.column_stack(errors)


def _visual(output, frames, points, cfg, proj):
    import cv2
    from rosbags.typesys import get_typestore, Stores

    cv2.setNumThreads(1)
    store = get_typestore(Stores.ROS2_JAZZY)
    topics = tuple(cfg["common"][k] for k in ("imu_topic", "lid_topic", "img_topic"))
    origin = frames["scan_ns"][1]
    scan = (frames["scan_ns"] - origin) * 1e-9
    stats, errors = [], []
    previous = None
    for topic, data, stamp in read_mcap(output / "sensors_livo_10hz_mcap", topics):
        if topic != topics[2]:
            continue
        msg = store.deserialize_cdr(data, MESSAGE_TYPES[2])
        current = msg.data.reshape(480, 640, 3)[:, :, 0].copy()
        t = (stamp-origin)*1e-9
        if previous is not None:
            features = cv2.goodFeaturesToTrack(previous, maxCorners=400, qualityLevel=.01, minDistance=8)
            a, b = _track(previous, current, features)
            n = 0 if features is None else len(features)
            stats.append([prev_t, n, len(a), float(previous.mean()), float(previous.std())])
            i = np.searchsorted(scan, prev_t+proj.offset, side="right") - 1
            if i > 0 and len(a) and proj.supported(prev_t-.11, t+.11):
                sweep = points[frames["offsets"][i]:frames["offsets"][i+1]:5]
                residuals = proj.compare(sweep, scan[i], prev_t, t, a, b)
                if residuals is not None:
                    errors.append((prev_t, residuals))
        previous, prev_t = current, t
    return np.asarray(stats), errors


def _interval(frames, stats, errors, start, end):
    imu = (frames["imu_ns"] - frames["scan_ns"][1]) * 1e-9
    laser = (frames["scan_ns"] - frames["scan_ns"][1]) * 1e-9
    mask = (imu >= start) & (imu < end)
    scans = (laser >= start) & (laser < end)
    images = stats[(stats[:, 0] >= start) & (stats[:, 0] < end)]
    supported = [err for t, err in errors if start <= t < end]
    result = dict(imu_count=int(mask.sum()), max_imu_gap_ms=float(np.diff(imu[mask]).max()*1e3),
                  gyro_norm_rad_s=np.percentile(np.linalg.norm(frames["gyro"][mask], axis=1), [50, 99]).tolist(),
                  accel_norm_m_s2=np.percentile(np.linalg.norm(frames["accel"][mask], axis=1), [5, 50, 95]).tolist(),
                  scans=int(scans.sum()), image_pairs=len(images),
                  median_corners_tracked_mean_std=np.median(images[:, 1:], axis=0).tolist(),
                  supported_pairs=len(supported))
    if supported:
        samples = np.vstack(supported)
        result.update(points=len(samples), median_residual_px=np.median(samples, axis=0).tolist(),
                      p90_residual_px=np.percentile(samples, 90, axis=0).tolist())
    return result


def audit_timing(bag, cache, calibration, output):
    import yaml

    meta = json.loads((cache / "manifest.json").read_text())
    frames = dict(np.load(cache / "frames.npz"))
    points = np.memmap(cache / "points.bin", mode="r",
                       dtype=np.dtype([tuple(item) for item in meta["point_dtype"]]))
    res = _check_timestamps(bag, frames, points)
    cfg = yaml.safe_load((output / "frontend.yaml").read_text())["/**"]["ros__parameters"]
    intrinsics = yaml.safe_load((output / "camera.yaml").read_text())["/**"]["ros__parameters"]
    camera = yaml.safe_load((calibration / "calib_3_cam0-1-camchain-imucam.yaml").read_text())["cam0"]
    ref = np.loadtxt(output / "gt.tum")
    ref[:, 0] -= float(frames["scan_ns"][1]) * 1e-9
    proj = _Projection(ref, cfg, intrinsics, camera)
    stats, errors = _visual(output, frames, points, cfg, proj)
    bins = [(0, 60), (60, 70), (70, 80), (80, 90), (90, 110), (0, 110)]
    res.update(columns=["published", "zero", "negative", "minus100ms", "plus100ms", "inverse_extrinsic"],
               intervals={f"{a}-{b}": _interval(frames, stats, errors, a, b) for a, b in bins})
    return res
