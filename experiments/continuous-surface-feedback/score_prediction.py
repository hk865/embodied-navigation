"""只在输出封存后，用每个物理步的参考轨迹评估最新可用位姿的时效和精度。"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry.rigid import pose_from_xyz_yaw
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.backend.evaluation import load_truth_stream
from clock_pairing import align_events, freshness
from native_receipt import decode, validate
from score_pacing import confirm_paced
from visits import VISITS


def metrics(distance, moving):
    """分别汇总全程与行走时刻的位置误差。"""
    def rms(values):
        return float(np.sqrt(np.mean(np.square(values))))
    return dict(rms=rms(distance), moving=rms(distance[moving]), still=rms(distance[~moving]),
                p95=float(np.percentile(distance, 95)), peak=float(distance.max()))


def physical_reference(source, visit, tick):
    """在指定物理步读取独立参考位姿。"""
    owner = source/VISITS[visit]
    movement = load_truth_stream(owner/"mission"/"capture"/"truth_scoring_stream.jsonl")
    mount = load_json(owner/"sensors"/"mount.json")
    with np.load(source/VISITS["A"]/"evaluation"/"truth.npz") as origin:
        ref = origin["anchor"] @ movement.interpolate(tick*1.e-9) @ pose_from_xyz_yaw(mount["imu_translation_in_base"])
    position = ref[:, :3, 3]
    speed = np.linalg.norm(np.gradient(position[:, :2], tick*1.e-9, axis=0), axis=1)
    moving = speed > .1
    return ref, moving


def evaluate(source, run, visit, scheme):
    """按物理时钟比较最新可用预测的时效与精度。"""
    root = run/"inside"/"pacing"/scheme/visit/"budget_fixed"
    owner = source/VISITS[visit]
    spec, raw = validate(root)
    receipt = load_json(root/"prediction.json")
    files = dict(states=root/"states.txt", poses=root/"world"/(visit+".npz"), timing=root/"arrival.npz",
                 imu=owner/"sensors"/"imu.npz", index=run/"streams"/visit/"arrivals.npz",
                 sha256=root/"prediction.npz")
    for name, path in files.items():
        if sha256_file(path) != receipt[name]:
            raise ValueError(f"评分输入与实际外推时不同 {name}")
    if spec["handoff"]["pacing"]["scheme"] != scheme or receipt["visit"] != visit:
        raise ValueError("计时方法或路线错误")
    control = run/"inside"/"bridge"/visit/"budget_fixed"
    score = confirm_paced(root, control, visit)
    with np.load(files["sha256"]) as archive:
        data = dict(archive)
    tick, row = data["stamp"], data["row"]
    with np.load(files["poses"]) as trace:
        poses = trace["poses"]
    with np.load(files["timing"]) as arrival, np.load(files["index"]) as events:
        ns = arrival["events"]
        indexes = align_events(events, ns, scheme)
        score.update(**freshness(events, ns, raw, scheme))
        complete = ns[raw[:, 1].astype(int)-1, 2]
        release = ns[indexes, 0]
        stamps = events["imu"][:, 0]
        offset = np.searchsorted(stamps, tick[0])
        np.testing.assert_array_equal(tick, stamps[offset:])
        if (complete[row] > release[offset:]).any() or (raw[row, 0]-tick > 2500000).any():
            raise ValueError("使用了尚未交付或晚于查询时刻的状态")
    span = (tick-raw[row, 0])/1.e6
    ref, moving = physical_reference(source, visit, tick)
    position = ref[:, :3, 3]
    local = decode(raw)[row]
    held = poses[row]
    locations = dict(local_hold=local[:, :3, 3], world_hold=held[:, :3, 3],
                     **{k: data[k] for k in ("linear", "native", "mapped", "fit", "joint")})
    rotations = dict(local_hold=local[:, :3, :3], world_hold=held[:, :3, :3], mapped=data["spin"])
    result = dict(inputs=receipt, timing=score, ticks=len(tick), start_at=int(offset), moving=int(moving.sum()),
                  age_ms=np.percentile(span, [50, 95, 99, 100]).tolist(),
                  position_mm={k: metrics(1.e3*np.linalg.norm(v-position, axis=1), moving) for k, v in locations.items()},
                  degrees={k: metrics(np.degrees(Rotation.from_matrix(v @ ref[:, :3, :3].transpose(0, 2, 1)).magnitude()),
                                      moving) for k, v in rotations.items()})
    print(visit, scheme, len(tick), result["age_ms"], {k: round(v["rms"], 3) for k,v in result["position_mm"].items()})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("visit", choices=("B", "C", "D"))
    parser.add_argument("scheme", choices=("imu", "recorded"))
    args = parser.parse_args()
    score = evaluate(**vars(args))
    atomic_write_json(args.run/"score"/f"prediction_{args.visit}_{args.scheme}.json", score, indent=2)
