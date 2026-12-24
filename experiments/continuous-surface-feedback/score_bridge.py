"""以同一组三路传感器输入分别评估原生局部状态、发布轨迹和新图第一次生效的时刻。"""

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from pose_eval import trajectory
from score_native import compare
from native_receipt import validate
from score_feedback import reference, position_mm


def processing_ms(raw, trace):
    """前端更新和中端处理时间之和。后者已包含读包建束，未计传输与排队。"""
    return raw[:, 2]+trace["runtime_ms"]


def verify_prefix(raw, baseline, issued):
    """新图只能影响下一次估计。只改发布坐标系时全段原生量必须一致。"""
    sent = np.flatnonzero(issued)
    changed = np.flatnonzero((raw[:, 9:] != baseline[:, 9:]).any(1))
    before = sent[0]+1 if len(sent) else len(raw)
    np.testing.assert_array_equal(raw[:before, 9:], baseline[:before, 9:])
    return dict(issued=len(sent), first_revision=int(sent[0]) if len(sent) else None,
                first_effect=int(changed[0]) if len(changed) else None,
                different_states=len(changed), identical_prefix=int(before))


def evaluate(source, folder, control, budget, visit, keys):
    """分开评估原生内部状态、发布轨迹和换图生效时刻。"""
    local = compare(source, folder, visit, keys, control)
    ref = reference(source, visit)
    if len(ref) != local["timing"]["count"] or len(ref) != local["timing"]["returned"]:
        raise ValueError("对外发布必须与参考一一对齐")
    result = dict(local=local, world={})
    for key in keys:
        root = folder/visit/key
        info, raw = validate(root)
        spec = info["handoff"]
        path = root/"world"/(visit+".npz")
        if sha256_file(path) != spec["sha256"] or spec["arm"] != key:
            raise ValueError("地图坐标系轨迹与收据不一致")
        with np.load(path) as records:
            trace = records["trace"]
            poses = records["poses"]
        np.testing.assert_array_equal(trace["stamp"], raw[:, 0])
        np.testing.assert_array_equal(trace["trigger"], raw[:, 1])
        if (trace["available"] > trace["trigger"]).any() or (trace["revision_sent"] & ~trace["applied"]).any():
            raise ValueError("引用晚到观测或应用了被拒绝的提议")
        arm = info["arm"]
        prior = "original" if arm == "local" else arm
        base, states = validate((budget if prior == "budget" else control)/visit/prior)
        if (base["cpu"] != info["cpu"] or base["prior"] != info["prior"]
                or spec["changes"] != int(trace["revision_sent"].sum())):
            raise ValueError("对照绑核组、初始地图或修订次数不符")
        effects = verify_prefix(raw, states, trace["revision_sent"])
        cost = processing_ms(raw, trace)
        world = trajectory(poses, ref)
        world.update(**effects, peak_mm=float(position_mm(poses, ref).max()), states=spec["states"],
                     processing_ms=np.percentile(cost, [50, 95, 99, 100]).tolist(),
                     over_period=int((cost > 100.).sum()))
        result["world"][key] = world
        print(visit, key, len(poses), f'局部 {local[key]["anchor_rmse_mm"]:.3f}',
              f'发布 {world["anchor_rmse_mm"]:.3f}', f'单步 {world["per_step"]["mm"]:.3f}',
              effects["issued"], effects["first_effect"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "folder", "control", "budget", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--visits", nargs="+", default=["B", "C", "D"])
    parser.add_argument("--keys", nargs="+", default=["output", "fixed", "follow", "revisit", "limited", "window",
                            "local_window", "fixed_window", "rigid_window", "budget_fixed"])
    cli = parser.parse_args()
    result = {v: evaluate(cli.source, cli.folder, cli.control, cli.budget, v, cli.keys) for v in cli.visits}
    atomic_write_json(cli.out, result, indent=2)
