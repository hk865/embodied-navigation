"""核验视觉选行是否真实改变求解，独立汇总固定候选和闭环。"""

from collections import defaultdict

import numpy as np

from embodied_navigation.common.runtime_io import load_json, sha256_file

POLICIES = ("all", "uniform", "weak", "view")
ARMS = ("sparse", *POLICIES)
CASES = ("Dynamic01", "Dynamic03", "Corridor02", "Hilti_Exp18", "corridor-120/Corridor02")
EQUAL = ("windows.csv", "image_updates.csv", "aft_mapped_to_init.tum", "post_vio_odometry.tum")


def retained(steps):
    """按帧和金字塔层分别回滚最近一次迭代，不能跨层撤销。"""
    used = defaultdict(list)
    for f, level, _, n, valid, rollback in steps:
        level_steps = used[f, level]
        if rollback:
            if level_steps:
                level_steps.pop()
        else:
            if not valid:
                raise ValueError("nonfinite or empty visual solve")
            level_steps.append(n)
    return {f for (f, _), kept in used.items() if kept}, sum(map(sum, used.values()))


def options(path, mode):
    """每层的第一次求解必须与掩码数一致；同候选分支的预算、证据条数必须配对。"""
    rows = np.genfromtxt(path/"visual_options.csv", names=True, delimiter=",")
    steps = np.genfromtxt(path/"visual_steps.csv", names=True, delimiter=",", dtype=int)
    updates = np.genfromtxt(path/"image_updates.csv", names=True, delimiter=",", dtype=int)
    frames, measurements = retained(steps)
    if set(np.flatnonzero(updates["updated"])) != frames:
        raise ValueError(f"visual effect mismatch: {path}")
    ids = (mode,) if mode else range(len(POLICIES))
    stats = {}
    reference = rows[rows["arm"] == mode]
    selected = {(r["frame"], r["level"]): r["kept"] for r in reference if r["kept"] > 0}
    first = {(r["frame"], r["level"]): r["patches"] for r in steps if r["iteration"] == 0}
    if selected != first:
        raise ValueError(f"solver mask mismatch: {path}")
    for i in ids:
        sel = rows[rows["arm"] == i]
        for col in ("frame", "level", "valid", "all", "test", "weak_ratio"):
            if not np.array_equal(reference[col], sel[col]):
                raise ValueError(f"unpaired candidates: {path}")
        budget = np.ceil(sel["valid"] * 5/8) if i else sel["valid"]
        if not np.array_equal(sel["kept"], budget):
            raise ValueError(f"budget mismatch: {path}")
        fine = sel[sel["level"] == 0]
        held = fine[fine["test"] > 0]
        stats[POLICIES[i]] = dict(frames=len(fine), valid=int(fine["valid"].sum()),
                                   selected=int(fine["kept"].sum()), cells=int(fine["cells"].sum()),
                                   trace=float(fine["info"].sum()),
                                   ncc=float(fine["ncc"].sum()/fine["kept"].sum()),
                                   held=int(held["test"].sum()), evaluated=len(held),
                                   positive=int((held["benefit"] > 0).sum()),
                                   per_test=float(held["benefit"].sum()/held["test"].sum()))
    return dict(options=stats, visual_updates=len(frames), first_steps=len(first),
                rollbacks=int(steps["rollback"].sum()), retained_patch_steps=int(measurements))


def audit(folder):
    """对照全量旁观臂与原始控制，核验窗口、轨迹、图像更新和近场平面。"""
    data = {}
    for name in ARMS:
        path = folder/name
        report = load_json(path/"receipt.json")
        hashes = {f: sha256_file(path/f) for f in (*EQUAL, "planes.bin", "receipt.json")}
        data[name] = dict(hashes=hashes, peak_child_kib=report["peak_child_kib"],
                          library=report["library"], binary=report["binary"])
        if name != "sparse":
            data[name].update(options(path, POLICIES.index(name)))
            for f in ("visual_steps.csv", "visual_options.csv"):
                hashes[f] = sha256_file(path/f)
    for f in (*EQUAL, "planes.bin"):
        if data["sparse"]["hashes"][f] != data["all"]["hashes"][f]:
            raise ValueError(f"observer changed behavior: {f}")
    if (folder/"control"/"receipt.json").exists():
        for f in EQUAL:
            if sha256_file(folder/"control"/f) != data["sparse"]["hashes"][f]:
                raise ValueError(f"snapshot changed behavior: {f}")
    return data
