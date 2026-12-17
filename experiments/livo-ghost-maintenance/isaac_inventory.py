"""只读核验旧 Isaac 输入的逐点时标和光心，不把三帧样本当作成对场景。"""
import argparse
import json
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.simulation.dynanav.truth_deskew import TruthPoseBuffer, _rotate_vectors_wxyz


def inventory(folder):
    cap = folder/"capture"
    def rows(file):
        return [json.loads(line) for line in (cap/file).read_text().splitlines()]
    truth = rows("truth_scoring_stream.jsonl")
    metadata = rows("rtx_lidar_frames.jsonl")
    cameras = rows("camera_frames.jsonl")
    people = rows("dynamic_pedestrians_stream.jsonl")
    setting = json.loads((cap/"result.json").read_text())
    extrinsic = setting["sensor_installation"]
    arm = np.array(extrinsic["lidar"]["lidar_translation_in_IMU"])
    buffer = TruthPoseBuffer(extrinsic["imu_translation_in_base"], capacity=len(truth), max_clamp_ns=0)
    for row in truth:
        buffer.record(round(row["time"]*1e9), row["position"], row["quat_wxyz"])
    scans = []
    for file in sorted(cap.glob("rtx_scan_*.npz")):
        with np.load(file) as npz:
            pts = npz["points"]
            t = int(npz["stamp_ns"])+pts["t"].astype("i8")
        position, quat = buffer.interpolate_imu_poses(t)
        offset = _rotate_vectors_wxyz(quat, np.broadcast_to(arm,position.shape))
        end = np.column_stack([pts[k] for k in "xyz"]).astype(float)
        world = position+_rotate_vectors_wxyz(quat,end)
        dist = np.linalg.norm(world-(position+offset),axis=1)
        truth_mm = pts["range"].astype(float)
        err = np.abs(dist*1000-truth_mm)
        wrong = np.abs(np.linalg.norm(world-position,axis=1)*1000-truth_mm)
        scans.append(dict(path=file.name, points=len(t), sha256=sha256_file(file),
                          first_ns=int(t.min()), last_ns=int(t.max()),
                          origin_corrected_mm=np.percentile(err,[50,95,100]).tolist(),
                          imu_origin_mm=np.percentile(wrong,[50,95,100]).tolist(),
                          fields=list(pts.dtype.names)))
    return dict(truth_samples=len(truth), lidar_metadata=len(metadata), published=setting["published"],
                camera_metadata=len(cameras), camera_tail=len(setting["camera_rows"]),
                pedestrian_log=len(people), mount=arm.tolist(), mount_m=float(np.linalg.norm(arm)),
                scans=scans, source_sha={name:sha256_file(cap/name) for name in
                   ("result.json","rtx_lidar_frames.jsonl","truth_scoring_stream.jsonl",
                    "camera_frames.jsonl","dynamic_pedestrians_stream.jsonl")})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(json.dumps(inventory(p.parse_args().folder),indent=2,ensure_ascii=False))
