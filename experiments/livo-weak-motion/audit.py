"""核验当前重放相对于原库的首发、改动时序和独立窗口运动。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from embodied_navigation.localization_mapping.livo_research.effects import timing
from embodied_navigation.localization_mapping.livo_research.receipts import files
from embodied_navigation.localization_mapping.livo_research.map_query import snapshots
from embodied_navigation.localization_mapping.livo_research.rollup import digest, table
from embodied_navigation.localization_mapping.livo_research.trajectory import (
    camera_poses, csv, identity, score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src/embodied_navigation/localization_mapping"))
from livo_motion_metrics import (
    check_replacement, decision_digest, forward_metrics, forward_windows,
    sampled_update_digest, verify_position,
)


def hashes(folder):
    result = files(folder)
    for key in ("visual.csv", "image_updates.csv", "camera.yaml"):
        result[key] = digest(folder/key)
    for key in ("ghost.csv", "laser.csv"):
        if (folder/key).exists():
            result[key+"-decisions"] = decision_digest(folder/key)
    return result


def visual_check(obs, held, lo, hi, trajectory):
    """只取在独立窗口内同时有两个相邻位移的样本，单独披露分母。"""
    time = obs["time"] - .5 * obs["dt"]
    good = obs["status"] == 8
    scores = []
    assess, _, reverse = forward_windows(held, obs["time"][0], trajectory, lo, hi)
    for i in np.flatnonzero(assess):
        a, b = held["t"][i]
        velocity = held["pnp_speed"][i]
        take = good & (time >= a) & (time < b)
        if take.sum() != 2:
            continue
        estimate = obs["dz"][take].sum()/obs["dt"][take].sum()
        scores.append((estimate, abs(estimate-velocity), estimate-velocity, reverse[i]))
    out = dict(local_windows=len(scores))
    if scores:
        values = np.array(scores)
        out.update(reverse_supported=int(values[:, 3].sum()),
                   reverse_correct=int(((values[:, 3] == 1) & (values[:, 0] > .4)).sum()),
                   local_neg=int((values[:, 0] < 0).sum()),
                   local_bias=np.median(values[:, 2]), local_error_median=np.median(values[:, 1]),
                   local_error_p95=np.percentile(values[:, 1], 95))
    return out


def direction(folder, trace, held):
    zero = trace[0, 0]
    test = camera_poses(folder, {"arm": trace}, held["t"].ravel())[2]["arm"]
    details = forward_metrics(held, zero, test)
    late = forward_metrics(held, zero, test, 180., 230.)
    t = np.array([50., 117., 180., 230.]) + zero
    ok, p, r = camera_poses(folder, {"arm": trace}, t)[2]["arm"]
    if not ok.all():
        raise ValueError("missing endpoints")
    d1, d2 = np.sum((p[1::2]-p[::2])*r[::2, :, 2], axis=1)
    return test, dict(front_m=d1, late_m=d2, **details, **{"late_"+k: v for k, v in late.items()})


def reference(data, cpu, family, seq, arm):
    if family == "dynamic":
        base = data/"livo-ghost-frontend/20261216-causal"/f"dev2-temporal-{cpu}"
    elif family == "grid":
        group = "cross-P" if cpu == "P" else "matrix"
        base = data/"livo-joint-frontend/20261216-closed-loop"/group
    else:
        base = data/"livo-ghost-frontend/20261216-causal"/f"channels-{family}-{cpu}"
    return base/seq/arm


def subsequent_changes(old, folder, zero):
    """按时间戳查找最早发生变化的激光首发和树叶记录。"""
    a, b = (np.loadtxt(d/"aft_mapped_to_init.tum") for d in (old, folder))
    if not np.array_equal(a[:, 0], b[:, 0]):
        raise ValueError("different LIO timestamps")
    changed = np.flatnonzero((a[:, 1:] != b[:, 1:]).any(axis=1))
    first = a[changed[0], 0]-zero if len(changed) else None
    first_leaf = None
    streams = (snapshots(d/"planes.bin") for d in (old, folder))
    count = 0
    for (start, u), (end, v) in zip(*streams, strict=True):
        if start != end:
            raise ValueError("different snapshot timestamps")
        if first_leaf is None and not np.array_equal(u, v):
            first_leaf = start-zero
        count += 1
    return dict(first_lio_s=first, first_plane_s=first_leaf, snapshots=count)


def compare(root, folder, held, peak, journal):
    seq, arm = folder.parent.name, folder.name
    group = folder.parent.parent.name
    policy, family, cpu = group.split("-")
    stride = 1 if policy in ("observe", "conflict") and family != "dynamic" else 10
    bundle = "coupled" if policy in ("direct", "opposed", "compare") else "bundle"
    if policy == "compare":
        policy = "observe"
    runs = root.parents[1]
    old = reference(runs, cpu, family, seq, arm)
    if identity(old) != identity(folder):
        raise ValueError("different input")
    record = json.loads((folder/"receipt.json").read_text())
    ref = json.loads((old/"receipt.json").read_text())
    if record["config"] != {**ref["config"], "adjacent_motion": policy, "map_stride": stride}:
        raise ValueError("different experiment")
    if record["library"] != digest(root/bundle/"frozen/adjacent/libfast_livo2_core.so"):
        raise ValueError("wrong library")
    if not all((n < 8) == (cpu == "P") for n in ref["cpu"] + record["cpu"]):
        raise ValueError("different core type")
    before, after = hashes(old), hashes(folder)
    original_digest = before["updates.bin"]
    if stride > 1:
        before["updates.bin"] = sampled_update_digest(old/"updates.bin", csv(old, "laser")["points"], stride)
    identical = before == after
    if policy == "observe" and not identical:
        raise ValueError(f"{folder}: different outputs {set(after.items()) ^ set(before.items())}")
    motion = csv(folder, "motion")
    traces = [np.loadtxt(p/"post_vio_odometry.tum") for p in (old, folder)]
    details = check_replacement(motion, csv(folder, "visual"), *traces, policy)
    details.update(verify_position(motion, np.loadtxt(folder/"aft_mapped_to_init.tum"), traces[1], policy))
    details.update(subsequent_changes(old, folder, traces[0][0, 0]))
    path = (root/"cost"/group/seq/arm).with_suffix(".txt")
    stats = dict(group=group, cpu=cpu, stride=stride, identical=identical, **details, **timing(folder),
                 peak_mib=peak(path), runtime_s=record["elapsed_s"])
    if (folder/"ghost.csv").exists():
        events = journal(folder)
        for k in ("softened", "visual_old", "visual_new", "retired"):
            stats[k] = events[k]
    if seq == "Corridor02":
        sensors = runs/"livo-replay-evidence/20261216-sensors/M3DGR_Corridor02"
        poses = score(seq, {"parent": old, "arm": folder}, sensors)
        trajectories = {}
        for label, tr in zip(("parent", "arm"), traces):
            trajectories[label], report = direction(folder, tr, held)
            for field, short in (("post_vio_odometry", "vio"), ("aft_mapped_to_init", "lio")):
                anchors = poses[field+"_anchors"][label]["T_Cend_Cstart"]
                report[short+"_end_m"] = anchors["position_mm"]/1000
                report[short+"_angle_deg"] = anchors["angle_deg"]
            stats.update({label+"_"+k: v for k, v in report.items()})
        elapsed = motion["time"] - motion["time"][0]
        for lo, hi, prefix in ((50., 117., "early_"), (180., 230., "late_")):
            take = (elapsed >= lo) & (elapsed < hi)
            arm = visual_check(motion, held, lo, hi, trajectories["arm"])
            arm.update(weak=int(motion["weak"][take].sum()),
                       ready=int((motion["status"][take] == 8).sum()),
                       conflict=int(motion["conflict"][take].sum()),
                       applied=int(motion["applied"][take].sum()))
            stats.update({prefix+k: v for k, v in arm.items()})
        stats["jump_m"] = poses["diag"]["arm"]["max_jump1s_m"]
    else:
        sensors = runs.parent/"cache/slam_baselines/M3DGR_Dynamic01"
        poses = score(seq, {"parent": old, "arm": folder}, sensors)
        for label in ("parent", "arm"):
            for field, short in (("post_vio_odometry", "vio"), ("aft_mapped_to_init", "lio")):
                values = poses[field][label]["common"]
                stats[f"{label}_{short}_rmse_mm"] = values["rmse_mm"]
                stats[f"{label}_{short}_delta_mm"] = values["delta1s_mm"]
        stats["jump_m"] = poses["diag"]["arm"]["max_jump1s_m"]
    return stats, dict(parent=str(old), result=str(folder), parent_hashes=before,
                       stride=stride, original_updates_sha256=original_digest,
                       result_hashes=after, identical=identical, library=record["library"],
                       old_cpu=ref["cpu"], cpu=record["cpu"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "ghost", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("groups", nargs="+", help="结果目录名称")
    a = p.parse_args()
    sys.path.insert(0, str(a.ghost/"src/embodied_navigation/localization_mapping"))
    from ghost_research.records import journal, peak
    geo = a.root.parents[1]/"livo-temporal-ghost-geometry/20261216-corridor"
    with np.load(geo/"heldraw.npz") as raw:
        if np.intersect1d(np.load(geo/"input_image_ns.npy"), raw["pairs"]).size:
            raise ValueError("overlapping holdout frames")
    with np.load(geo/"heldmotion.npz") as values:
        held = {k: values[k] for k in ("t", "pnp_good", "pnp_speed", "gyro_good", "speed")}
    checks, rows = {}, []
    for group in a.groups:
        receipt, = (a.root/group).glob("*/*/receipt.json")
        row, checks[group] = compare(a.root, receipt.parent, held, peak, journal)
        print(group, row["identical"], row["replaced"], row.get("arm_vio_end_m"),
              row.get("arm_reverse"), flush=True)
        rows.append(row)
    a.output.mkdir(parents=True, exist_ok=False)
    table(a.output/"motion.csv", rows)
    (a.output/"equivalence.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()
