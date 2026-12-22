"""将独立订阅者收到的每一帧与对应物理步比对，并重放相同索引的不校正对照。"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from inertial_support import IMU_PERIOD_NS
from native_receipt import decode, validate
from online_prediction import InertialFollower
from score_pacing import confirm_paced
from score_prediction import metrics, physical_reference
from visits import VISITS


def matched(stamps, samples, raw, states, rows, offset):
    """同一个交付时序上，保持本地里程计坐标和地图系修正分开。"""
    observer = InertialFollower()
    result = []
    for i, (stamp, sample) in enumerate(zip(stamps, samples)):
        if i >= offset:
            while observer.count <= rows[i-offset]:
                j = observer.count
                observer.correct(int(raw[j, 0]), states[j])
        pose = observer.step(stamp, sample)
        if i >= offset:
            result.append(pose.copy())
    return np.asarray(result)


def emitted_poses(poses):
    """按与接收端一致的库和消息表示核验。矩阵到单位四元数的转换会消除累积正交误差。"""
    from geometry_msgs.msg import Pose
    from embodied_navigation.localization_mapping.backend.node import write_pose, pose_matrix

    message = Pose()
    converted = np.empty_like(poses)
    for i, pose in enumerate(poses):
        write_pose(message, pose)
        converted[i] = pose_matrix(message)
    return converted


def evaluate(source, run, visit, key):
    root = run/"inside"/"follower"/visit/key
    control = run/"inside"/"bridge"/visit/key
    native = confirm_paced(root, control, visit)
    info, raw = validate(root)
    sensor = source/VISITS[visit]/"sensors"/"imu.npz"
    receipt = load_json(root/"listener.json")
    path = root/"listener.npz"
    if (sha256_file(path) != receipt["sha256"] or receipt["imu"] != sha256_file(sensor)
            or receipt["measured"] != info["handoff"]["imu_stream"]):
        raise ValueError("惯导监听器与原生流使用的实测样本不符")
    with np.load(root/"world"/(visit+".npz")) as corrections:
        world = corrections["poses"]
    with np.load(path) as results, np.load(sensor) as measured:
        stamps = measured["stamp_ns"]
        samples = measured["samples"]
        t, c, outputs = results["timing"], results["corrections"], results["outputs"]
        tick, row, valid, due, begin, sent, done = t.T
        offset = np.searchsorted(stamps, tick[0])
        np.testing.assert_array_equal(tick, stamps[offset:])
        np.testing.assert_array_equal(due, results["start"]+np.arange(offset, len(stamps))*IMU_PERIOD_NS)
    np.testing.assert_array_equal(c[:, 0], raw[:, 0])
    if ((c[row, 2] > sent).any() or (c[:, 1] > c[:, 2]).any() or (raw[row, 0]-tick > IMU_PERIOD_NS//2).any()
            or (np.diff(t[:, 3:], axis=1) < 0).any() or (np.diff(row) < 0).any()):
        raise ValueError("订阅顺序或更新因果性不成立")
    local = decode(raw)
    check = matched(stamps, samples, raw, world, row, offset)
    np.testing.assert_array_equal(outputs, emitted_poses(check))
    uncorrected = emitted_poses(matched(stamps, samples, raw, local, row, offset))
    truth, moving = physical_reference(source, visit, tick)
    cases = dict(local_hold=local[row], world_hold=world[row], local_predict=uncorrected, published=outputs)
    positions, angles = {}, {}
    for name, current in cases.items():
        delta = current[:, :3, 3]-truth[:, :3, 3]
        spin = current[:, :3, :3] @ truth[:, :3, :3].transpose(0, 2, 1)
        positions[name] = metrics(np.linalg.norm(delta, axis=1)*1000, moving)
        angles[name] = metrics(np.degrees(Rotation.from_matrix(spin).magnitude()), moving)

    def percentiles(values):
        return np.percentile(values/1.e6, [50, 95, 99, 100]).tolist()

    jumped = np.r_[False, row[1:] != row[:-1]]
    result = dict(arm=key, visit=visit, native=native, receipt=receipt, offset=int(offset), rows=len(tick),
                  updates=int(jumped.sum())+1, moving=int(moving.sum()), held=int((valid == 0).sum()),
                  late=int((done-due > IMU_PERIOD_NS).sum()), publication_ms=percentiles(done-sent),
                  loop_ms=percentiles(done-begin), scheduled_ms=percentiles(done-due),
                  revised_ms=percentiles(done[jumped]-due[jumped]),
                  age_ms=percentiles(tick-raw[row, 0]), position_mm=positions, degrees=angles)
    print(visit, key, len(tick), result["late"], result["scheduled_ms"],
          {k: round(v["rms"], 3) for k, v in positions.items()})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("visit", choices=("B", "C", "D"))
    parser.add_argument("key", choices=("output", "budget_fixed"))
    args = parser.parse_args()
    score = evaluate(**vars(args))
    atomic_write_json(args.run/"score"/f"stream_{args.visit}_{args.key}.json", score, indent=2)
