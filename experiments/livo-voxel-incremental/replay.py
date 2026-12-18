"""在相同资源上串行调度各体素试验臂，归档逐帧输出及构建依据。"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


ARMS = "ABCDEF"
SCENES = ("real", "hot", "sparse")
PATH = "experiments/livo-voxel-incremental"
NATIVE = "tests/native/voxel_incremental/benchmark.cpp"
CORE = "src/embodied_navigation/localization_mapping/_cpp"
ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_DYNAMIC": "FALSE", "OMP_PLACES": "threads",
       "OMP_PROC_BIND": "close", "OMP_WAIT_POLICY": "active", "OMP_NUM_THREADS": "4"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def execute(command, destination, work):
    with destination.open("x") as target:
        subprocess.run(command, check=True, env={**os.environ, **ENV, "TMPDIR": str(work)},
                       stdout=target, stderr=subprocess.STDOUT)


def snapshot(work):
    """冻结工作树改动，使用单独的 Git 暂存区。"""
    env = dict(os.environ, GIT_INDEX_FILE=str(work / "index"))
    subprocess.run(["git", "read-tree", "HEAD"], env=env, check=True)
    subprocess.run(["git", "add", "--", "README.md", "docs/plan/TASKS.md", PATH, NATIVE,
                    CORE + "/voxel_snapshot.hpp", "docs/design/livo-voxel-incremental"], env=env, check=True)
    patch = subprocess.check_output(["git", "diff", "--cached", "--binary", "HEAD"], env=env)
    (work / "worktree.patch").write_bytes(patch)
    subprocess.run(["git", "diff", "--cached", "--check"], env=env, check=True)


def score(work, scene):
    totals = {}
    for arm in ARMS:
        arrays = [np.genfromtxt(work / f"{scene}-{i}-{arm}.csv", delimiter=",", names=True)
                  for i in range(6)]
        if any(not np.array_equal(x["frame"], np.arange(160)) for x in arrays):
            raise ValueError("incomplete frame range")
        rows = np.stack(arrays)[:, 16:]
        raw = rows["total_us"]
        totals[arm] = dict(p50_us=np.median(raw), p95_us=np.percentile(raw, 95), max_us=raw.max(),
                           by_run_p50_us=np.median(raw, axis=1).tolist(),
                           by_run_p95_us=np.percentile(raw, 95, axis=1).tolist(),
                           rss_kib=int(rows["rss_kib"].max()),
                           stage_medians_us={k: np.median(rows[k]) for k in
                                             ("query_us", "stage_us", "write_us", "view_us")})
        if arm == "A":
            reference = rows
        for field in ("points", "hits", "distance_sum"):
            if not np.array_equal(reference[field], rows[field]):
                raise ValueError("output drift")
    return totals


def replay(run):
    work = run / "arms"
    work.mkdir()
    bench = work / "bench"
    compiler = ["g++", "-std=c++17", "-O3", "-fopenmp", "-pthread", "-I/usr/include/eigen3",
                "-I" + CORE, "-Wall", "-Wextra", NATIVE, "-o", str(bench)]
    manifest = dict(branch=subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    affinity=sorted(os.sched_getaffinity(0)), env=ENV, seed=None, repeats=6, warmup=16,
                    flags=compiler[:-1], compiler=subprocess.check_output(["g++", "--version"], text=True),
                    inputs="inputs.json", input_hash=digest(run / "inputs.json"), patch="arms/worktree.patch",
                    reproduce=PATH + "/REPORT.md", backup=None, status="running", checks={}, scores={})
    receipt = run / "manifest.json"

    def save():
        receipt.write_text(json.dumps(manifest, indent=2) + "\n")

    save()
    try:
        snapshot(work)
        execute(compiler, work / "compile.log", work)
        manifest.update(bench_hash=digest(bench), patch_hash=digest(work / "worktree.patch"))
        for scene in SCENES:
            source = "hot" if scene == "hot" else str(run / "clouds.bin")
            mode = "sparse" if scene == "sparse" else "normal"
            check = work / f"{scene}.check"
            execute([bench, source, "check", mode], check, work)
            manifest["checks"][scene] = check.read_text().strip()
            print(scene, manifest["checks"][scene], flush=True)
            save()
            for rep in range(6):
                for arm in ARMS[rep:] + ARMS[:rep]:
                    execute([bench, source, str(ARMS.index(arm)), mode],
                            work / f"{scene}-{rep}-{arm}.csv", work)
                print(scene, rep, flush=True)
            manifest["scores"][scene] = score(work, scene)
            save()
        manifest["outputs"] = {p.name: digest(p) for p in sorted(work.glob("*.csv"))}
        manifest["status"] = "complete"
    except Exception:
        manifest["status"] = "failed"
        raise
    finally:
        save()


if __name__ == "__main__":
    replay(Path(sys.argv[1]).resolve())
