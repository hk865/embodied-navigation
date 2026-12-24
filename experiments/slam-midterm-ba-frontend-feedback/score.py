"""检查原生换图、重锚和时间轴收据。Online 只读首发，Final 才读取后续修订。"""

import argparse
import json
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import load_json, sha256_file
from embodied_navigation.localization_mapping.backend.evaluation import TruthTrajectory
from m3dgr_metrics import Reference
from matrix import CASES, SEQUENCES, save
from stream_metrics import poses, stats
from audit import check_publication, paired_change, pair_identity, sensor_times


def final_poses(t, online, updates):
    """每个关键帧取最后一次优化结果，向非关键帧插值其相对首发的左修正量。"""
    keys, last = np.unique(updates[::-1, 1].astype(np.int64), return_index=True)
    np.testing.assert_array_equal(keys, t[::5])
    revised = poses(updates[::-1][last, 2:].astype(float))
    delta = revised @ np.linalg.inv(online[::5])
    clock = (t - t[0]) * 1e-9
    corrections = TruthTrajectory(clock[::5], delta[:, :3, 3], Rotation.from_matrix(delta[:, :3, :3]))
    final = corrections.interpolate(np.minimum(clock, clock[::5][-1])) @ online
    np.testing.assert_allclose(final[::5], revised, atol=1e-9, rtol=0)
    return final


def read_case(path, manifest, mode, arm):
    """核对单臂文件、时间轴、换图和重锚记录，分离首发与修订轨迹。"""
    if not __debug__:
        raise RuntimeError("评分依赖完整断言，请移除解释器优化选项")
    record = load_json(path / "receipt.json")
    if record["returncode"] != 0:
        raise ValueError(f"{path} 回放未完成")
    for name, expected in record["files"].items():
        if sha256_file(path / name) != expected:
            raise ValueError(f"{path} 结果已变动 {name}")
    complete = re.search(r"回放完成 (\d+) (\d+) (\d+) (\d+) (\d+)", (path / "run.log").read_text())
    imu, scans, images, frames, keys = map(int, complete.groups())
    assert dict(I=imu, O=scans, C=images) == manifest["counts"]
    raw = np.loadtxt(path / "online.txt", dtype=str)
    t = raw[:, 0].astype(np.int64)
    data = raw[:, 1:].astype(float)
    assert len(t) == frames and np.all(np.diff(t) > 0)
    online, correction, live = [poses(data[:, i:i+7]) for i in (0, 7, 14)]
    np.testing.assert_allclose(online, correction @ live, atol=1e-8, rtol=0)

    revisions = np.loadtxt(path / "revisions.txt", dtype=str)
    dates = revisions[:, :2].astype(np.int64)
    assert np.all(dates[:, 1] <= dates[:, 0])
    assert len(np.unique(dates, axis=0)) == len(dates)
    issue, count = np.unique(dates[:, 0], return_counts=True)
    np.testing.assert_array_equal(issue, t[::5])
    np.testing.assert_array_equal(count, np.minimum(np.arange(1, keys+1), 10))
    first = dates[:, 0] == dates[:, 1]
    np.testing.assert_array_equal(dates[first, 1], issue)
    np.testing.assert_allclose(poses(revisions[first, 2:].astype(float)), online[::5], atol=1e-8, rtol=0)
    final = final_poses(t, online, revisions)
    event = np.genfromtxt(path / "events.txt", names=True, dtype=None, encoding="utf-8")
    np.testing.assert_array_equal(event["stamp"], issue)
    np.testing.assert_array_equal(event["count"], count)
    assert max(event["resident"]) <= (10 if mode == "fifo" else 37)
    if mode == "fifo":
        for i, end in enumerate(np.cumsum(count)):
            np.testing.assert_array_equal(dates[end-count[i]:end, 1], issue[max(0, i-9):i+1])
    anchors = event["anchor"] != 0
    assert np.all(event["weak"][anchors])
    assert set(zip(issue[anchors], event["anchor"][anchors])).issubset(set(map(tuple, dates)))
    swapped = event["swap_ns"] > 0
    resets = event["reanchored"] > 0
    assert not np.any(resets & ~swapped)
    assert np.all(event["voxels"][swapped] > 0)
    assert np.all((np.flatnonzero(swapped)+1) % 4 == 0)
    if arm == "1":
        assert not swapped.any()
    if arm != "3":
        assert not resets.any()
    for i in np.flatnonzero(resets):
        support = event[i-2:i+1]
        assert len(support) == 3 and not np.any(support["weak"])
        assert np.all(support["retained"]) and np.all(support["support"] >= 200)
        assert np.all((support["drift"] > .035) & (support["drift"] <= .25))
        np.testing.assert_allclose(correction[i*5], np.eye(4), atol=1e-10)
    assert np.all(np.diff(issue[resets]) >= 10_000_000_000)
    np.testing.assert_allclose(correction, correction[::5][np.arange(frames)//5], atol=1e-10)
    metrics = dict(
        frames=frames, visual_updates=int(data[:, -1].sum()), keys=keys, weak=int(event["weak"].sum()),
        pinned=int(anchors.sum()), max_resident=int(event["resident"].max()),
        reactivated=int(event["reactivated"].sum()), accepted=int(event["retained"].sum()),
        swaps=int(swapped.sum()), reanchors=int(resets.sum()), visual=stats(event["visual"][swapped]),
        swap_us=stats(event["swap_ns"][swapped]/1000), select_ms=stats(event["select_ms"]),
        ba_ms=stats(event["ba_ms"]), total_ms=stats(event["total_ms"]),
        prepare_ms=stats(event["prepare_ms"][swapped]), retire_ms=stats(event["retire_ms"][swapped]),
        over_budget=int((event["swap_ns"] >= 1_000_000).sum()),
        rss_mib=int((path / "resources.txt").read_text().split()[1])/1024,
        elapsed_s=record["seconds"], max_drift_m=float(event["drift"].max()),
        first_swap=int(5*np.flatnonzero(swapped)[0]) if swapped.any() else frames,
        first_reset=int(5*np.flatnonzero(resets)[0]) if resets.any() else frames,
        weak_swaps=int((swapped & (event["weak"]>0)).sum()),
    )
    return t, online, final, live, metrics


def evaluate(inputs, results):
    """逐序列核对各臂时间轴与反馈前状态，分别汇总在线、最终和原生轨迹。"""
    receipt = load_json(results / "manifest.json")
    if receipt["state"] != "complete":
        raise ValueError("矩阵未完成")
    output = {"online": {}, "final": {}, "runtime": {}, "native": {}, "agreement": {}}
    for name in SEQUENCES:
        reference = Reference(inputs / name)
        meta = receipt["inputs"][name]
        if meta != load_json(inputs / name / "manifest.json"):
            raise ValueError("冻结输入身份变动")
        times = None
        native = {}
        sensor = sensor_times(inputs / name, meta)
        incremental = "revisions" in load_json(results / name / "fifo-1" / "receipt.json")
        for mode, arm in CASES:
            key = f"{mode}-{arm}"
            t, online, final, live, metrics = read_case(results / name / key, meta, mode, arm)
            if times is None:
                times = t
            np.testing.assert_array_equal(times, t)
            output["runtime"].setdefault(name, {})[key] = metrics
            native[key] = live
            case = results / name / key
            identity = pair_identity(case, live, meta["input_sha256"])
            if incremental:
                high = check_publication(case, t, online, live, metrics, sensor, reference, arm)
                for stage, values in high.items():
                    output.setdefault(stage, {}).setdefault(name, {})[key] = values
            trajectories = {"online": online, "final": final}
            if arm == "1":
                trajectories["native"] = live
            for stage, trajectory in trajectories.items():
                output[stage].setdefault(name, {})[key] = reference.score(
                    t, trajectory[:, :3, 3], trajectory[:, :3, :3])
                output[stage][name][key]["identity"] = identity
            if arm == "1":
                output.setdefault("paired_online", {}).setdefault(name, {})[key] = paired_change(
                    output["native"][name][key], output["online"][name][key])
        # 两窗外置臂比较全程。各增量臂同外置臂比较至首次有效换图，含提交帧。
        pairs = [("fifo-1", "adaptive-1", len(times))]
        for mode in ("fifo", "adaptive"):
            if incremental:
                for arm in ("2", "3"):
                    key = f"{mode}-{arm}"
                    end = min(len(times), output["runtime"][name][key]["first_swap"] + 1)
                    pairs.append((f"{mode}-1", key, end))
                continue
            for i, label in ((2, "first_swap"), (3, "first_reset")):
                key = f"{mode}-{i}"
                end = output["runtime"][name][key][label]
                # 纯换图的提交帧仍应与外置臂相同，重锚帧本身已经换系。
                if i == 2 and end < len(times):
                    end += 1
                pairs.append((f"{mode}-{i-1}", key, end))
        checks = {}
        for left, right, end in pairs:
            a, b = native[left][:end], native[right][:end]
            error = np.linalg.norm(a[:, :3, 3] - b[:, :3, 3], axis=1)
            checks[f"{left}/{right}"] = dict(
                frames=end, identical=bool(np.array_equal(a, b)), maximum_m=float(error.max()),
                rms_m=float(np.sqrt(np.mean(error**2))))
        if (incremental or "pairing" in receipt) and not all(x["identical"] for x in checks.values()):
            raise ValueError(f"{name} 配对后原生轨迹仍有差异 {checks}")
        output["agreement"][name] = checks
    output["sources"] = {f: sha256_file(Path(__file__).with_name(f))
                         for f in ("score.py", "m3dgr_metrics.py", "stream_metrics.py", "audit.py")}
    output["manifest_sha256"] = sha256_file(results / "manifest.json")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    scores = evaluate(args.inputs, args.results)
    save(args.results / "scores.json", scores)
    for stage, data in scores.items():
        print(stage, json.dumps(data, ensure_ascii=False, indent=2))
