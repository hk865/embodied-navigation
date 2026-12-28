"""可选的前端单核亲和性收据。只读已就绪的估计器，不接触仿真、控制或录包进程。"""

from __future__ import annotations

import os
from pathlib import Path

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file


def require_cpu(cpu):
    """复播机器可能更换或进程受限于分配的核心，不能静默回退到另一组核。"""
    if cpu is not None and (type(cpu) is not int or cpu not in os.sched_getaffinity(0)):
        raise ValueError("指定的估计器逻辑核不在本进程允许集合内")


def read_threads(pid):
    counts = {}
    for tid in (Path("/proc") / str(pid) / "task").iterdir():
        try:
            mask = tuple(sorted(os.sched_getaffinity(int(tid.name))))
        except ProcessLookupError:
            # 线程可在枚举和查询之间正常退出。另行核验主线程存在。
            continue
        counts[mask] = counts.get(mask, 0) + 1
    return [dict(cpus=list(mask), threads=count) for mask, count in sorted(counts.items())]


def read_libraries(pid):
    paths = set()
    for line in (Path("/proc") / str(pid) / "maps").read_text().splitlines():
        fields = line.split(None, 5)
        if len(fields) < 6:
            continue
        path = Path(fields[-1])
        if path.name.startswith(("libopencv_", "libtbb", "libomp", "libgomp", "libstdc++", "libfast_livo")):
            paths.add(path)
    return {p.name: sha256_file(p) for p in sorted(paths)}


def record_affinity(observer, cpu):
    """仅计订阅就绪时存在的线程和已加载的库，不能证明每个库在整个会话中只建一条线程。"""
    ready = load_json(observer / "ready.json")
    pid = ready["mapper_pid"]
    process = Path("/proc") / str(pid)
    run = load_json(observer / "launch.json")
    if (sha256_file(process / "exe") != run["runner_sha256"]
            or run["command"][:3] != ["taskset", "--cpu-list", str(cpu)]):
        raise ValueError("前端对应的进程或逻辑核启动参数不符")
    masks = read_threads(pid)
    if (os.sched_getaffinity(pid) != {cpu} or not masks or any(m["cpus"] != [cpu] for m in masks)):
        raise ValueError("订阅就绪时估计器并非约定的单核亲和性")
    proof = dict(cpu=cpu, pid=pid, masks=masks, libraries=read_libraries(pid),
                 runner_sha256=run["runner_sha256"], phase="subscriptions_ready")
    atomic_write_json(observer / "affinity.json", proof, ensure_ascii=False, indent=2)


def affinity_evidence(folders, launches):
    """双侧无指定亲和时兼容既有场次。出现过绑核要求时缺少一侧证据也不能比对。"""
    pinned = [r.get("command", [])[:2] == ["taskset", "--cpu-list"] for r in launches]
    paths = [folder / "affinity.json" for folder in folders]
    if not any(pinned) and not any(p.exists() for p in paths):
        return {}
    if not all(pinned) or not all(p.is_file() for p in paths):
        return dict(mapper_affinity=False)
    a, b = proofs = [load_json(p) for p in paths]

    def verified(p, r):
        return bool(r["command"][:3] == ["taskset", "--cpu-list", str(p["cpu"])]
                    and p["runner_sha256"] == r["runner_sha256"] and p["phase"] == "subscriptions_ready"
                    and p["masks"] and all(m["cpus"] == [p["cpu"]] and m["threads"] > 0 for m in p["masks"]))

    return dict(mapper_affinity=a["cpu"] == b["cpu"] and all(verified(p, r) for p, r in zip(proofs, launches)),
                mapper_libraries=bool(a["libraries"]) and a["libraries"] == b["libraries"])
