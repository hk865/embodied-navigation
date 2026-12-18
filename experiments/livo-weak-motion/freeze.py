"""封存本次两路回放的实际输入、功能来源、差分和结果清单。"""
import argparse
import csv
import datetime as dt
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import numpy as np

from embodied_navigation.common.runtime_io import sha256_file


MODULE = Path("src/embodied_navigation/localization_mapping")
EXP = Path("experiments/livo-weak-motion")
DOC = Path("docs/design/livo-weak-motion")


def run(cwd, *args):
    return subprocess.check_output(args, cwd=cwd).decode().rstrip("\n")


def git_id(repo):
    return {key: run(repo, "git", *args) for key, args in (
        ("head", ("rev-parse", "HEAD")), ("branch", ("branch", "--show-current")),
        ("merge_base", ("merge-base", "main", "HEAD")))}


def collect(base, items, dest=None):
    """只包含明确指定的一组源文件。"""
    records = {}
    for item in sorted(set(items)):
        name = item.relative_to(base)
        records[name.as_posix()] = dict(bytes=item.stat().st_size, sha256=sha256_file(item))
        if dest:
            (dest/name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item, dest/name)
    return records


def dependencies(joint, ghost, archive):
    files = []
    for name in ("batch.sh", "launch.py", "variants.py", "inventory.py"):
        files.append(joint/"experiments/livo-joint-frontend"/name)
    # 只收评分启动前已冻结的联合模块，隔离其他并行工作树后来新增的分析入口。
    files += [joint/MODULE/"livo_research"/(name+".py") for name in (
        "__init__", "counterfactual", "effects", "map_query", "metrics", "receipts",
        "recovery", "rollup", "trajectory", "validation")]
    files += [joint/MODULE/"backend/trajectory_metrics.py"]
    j = dict(**git_id(joint), inputs=collect(joint, files, archive/"joint"))
    other = ghost/"experiments/livo-ghost-frontend"
    files = [other/a for a in ("temporal.yaml", "channels/full.yaml", "channels/watch.yaml")]
    files.append(ghost/MODULE/"ghost_research/records.py")
    g = dict(**git_id(ghost), inputs=collect(ghost, files, archive/"ghost"))
    return dict(joint=j, ghost=g)


def sources(root):
    runs = root.parents[1]
    pack = runs/"livo-replay-evidence/20261216-sensors"
    channel = runs/"livo-ghost-frontend/20261216-causal/channel"
    idx = channel/"frozen/channels/sources.sha256"
    run(channel/"sources", "sha256sum", "--quiet", "-c", str(idx))
    baseline = runs/"livo-joint-frontend/20261216-closed-loop"
    geometry = runs/"livo-temporal-ghost-geometry/20261216-corridor"
    corridor = pack/"M3DGR_Corridor02"
    dynamic = runs.parent/"cache/slam_baselines/M3DGR_Dynamic01"
    files = [idx, baseline/"render.so", dynamic/"gt.tum", dynamic/"dataset_audit.json"]
    files += [geometry/x for x in ("heldmotion.npz", "heldraw.npz", "input_image_ns.npy", "REPORT.md", "sources.json")]
    files += [corridor/x for x in ("channels.json", "endpoint.json")]
    for source, seq, key in ((corridor, "Corridor02", "d03"), (dynamic, "Dynamic01", "d01")):
        files.extend([pack/("M3DGR_"+seq)/"avia.npz", pack/("M3DGR_"+seq)/"avia.json",
                      baseline/"depth"/(seq+".npz")])
        template = runs/f"unified-map-live-frontend/m3dgr_{key}/baseline_fast_livo2_livo"
        files += [template/x for x in ("frontend.yaml", "camera.yaml", "transport.xml")]
        bag = source/"sensors_livo_10hz_mcap"
        files += [bag/"metadata.yaml", *bag.glob("*.mcap")]
    return collect(runs.parent, files)


def context(root):
    """仅复核已完成母臂的原激光谱，避免把原矩阵与局部几何条件混同。"""
    base = root.parents[1]/"livo-ghost-frontend/20261216-causal"
    rows = {}
    for cpu in ("P", "E"):
        for seq in ("Corridor02", "Dynamic01", "Dynamic03", "Hilti_Exp18"):
            path = base/f"dev2-temporal-{cpu}"/seq/"11W/laser.csv"
            data = np.genfromtxt(path, delimiter=",", names=True)
            valid = data["ev5"] > 0
            ratio = np.maximum(data["ev0"][valid], 0)/data["ev5"][valid]
            rows[str(path.relative_to(base))] = dict(
                sha256=sha256_file(path), total=len(data), valid=len(ratio), minimum=float(ratio.min()),
                below_or_equal_one_percent=int((ratio <= .01).sum()),
                below_or_equal_two_percent=int((ratio <= .02).sum()))
    return rows


def snapshot(repo, archive):
    changes = run(repo, "git", "diff", "HEAD", "--name-only", "-z")
    extra = run(repo, "git", "ls-files", "--others", "--exclude-standard", "-z")
    paths = [repo/p for p in (changes+extra).split("\0") if p]
    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=repo)
    (archive/"tracked.patch").write_bytes(patch)
    explicit = [repo/"README.md", repo/"docs/plan/TASKS.md", repo/MODULE/"livo_motion_metrics.py",
                repo/"tests/unit/test_livo_motion_metrics.py"]
    for folder in (EXP, DOC, MODULE/"_cpp/livo_weak_motion"):
        explicit.extend(f for f in (repo/folder).iterdir() if f.is_file())
    explicit.extend(repo/"third_party/fast_livo2/patches"/(p+".patch")
                    for p in ("weak-motion", "adjacent-step"))
    return dict(**git_id(repo), tracked_patch_sha256=sha256_file(archive/"tracked.patch"),
                changed=sorted(str(p.relative_to(repo)) for p in paths),
                files=collect(repo, paths+explicit, archive/"worktree"))


def results(root):
    with (root/"scores/inventory.csv").open() as stream:
        inventory = list(csv.DictReader(stream))
    checks = json.loads((root/"qa/all/equivalence.json").read_text())
    groups = {r["run"].split("/")[0] for r in inventory}
    if len(inventory) != 32 or groups != set(checks) or len(groups) != 32:
        raise ValueError("missing or unexpected run")
    files = []
    for row in inventory:
        if row["complete"] != "True" or row["partial"] != "False" or int(row["exit_code"]):
            raise ValueError(row["run"])
        folder = root/row["run"]
        files.extend(f for f in folder.iterdir() if f.suffix in (".csv", ".json", ".xml", ".yaml", ".tum"))
    # 树和插入流的散列已逐条写入 inventory 与 equivalence。保留评分缓存与全部量化表。
    for folder in ("qa/all", "cost", "scores", "figures", "protocol"):
        files.extend(f for f in (root/folder).rglob("*") if f.is_file())
    files += list((root/"qa").glob("*.log"))
    for bundle in ("bundle", "coupled"):
        items = root/bundle/"frozen/adjacent"
        run(root/bundle/"sources", "sha256sum", "--quiet", "-c", str(items/"sources.sha256"))
        files.extend(items.iterdir())
        files.append(root/bundle/"install/fast_livo2_ros/lib/fast_livo2_ros/fastlivo_mapping")
    return collect(root, files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "joint", "ghost"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    repo = Path(__file__).resolve().parents[2]
    root = a.root.resolve()
    archive = root/"archive"
    archive.mkdir(exist_ok=False)
    refs = dependencies(a.joint.resolve(), a.ghost.resolve(), archive)
    previous = root/"qa/scoring/sources.json"
    if previous.exists() and refs != json.loads(previous.read_text()):
        raise ValueError("scoring dependencies changed")
    volume = root.parents[3]
    bags = [volume/"SLAM/M3DGR/Corridor02.bag",
            volume/"embodied-navigation/cache/slam_baselines/M3DGR_Dynamic01/sensors.bag"]
    obj = dict(status="开发段回放及配对评分完成，未作发布验收",
               timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(), path=str(root),
               raw_bags_relative_to_volume=collect(volume, bags),
               source_inputs_relative_to_project_data=sources(root),
               functional_sources=refs, original_lidar_spectrum=context(root),
               git=snapshot(repo, archive), outputs=results(root),
               machine=dict(os=platform.platform(), python=sys.version, numpy=np.__version__,
                            compiler=run(repo, "g++", "--version").splitlines()[0],
                            opencv=run(repo, "pkg-config", "--modversion", "opencv4"),
                            eigen=run(repo, "pkg-config", "--modversion", "eigen3"),
                            ros="Jazzy", cores={"P": [4, 5, 6, 7], "E": [8, 13, 14, 15]},
                            domain={"P": 193, "E": 194}),
               clock="三通道 MCAP 顺序输入，传感器 UTC 秒，分段相对首次 VIO 的时刻",
               poses="camera_init 重力对齐世界系下 IMU 位姿，Corridor02 比较标板逆相机运动，Dynamic01 沿用原真值对齐",
               calibration="每组 camera.yaml 及 frontend.yaml 中的冻结内外参，动态外参未独立复核",
               evidence="scores/inventory.csv，qa/all/equivalence.json，qa/all/motion.csv，scores/pairs.csv",
               backup="只在同卷 archive 另存算法、脚本与实际差分，无独立备份，须保留输入、母臂与本次输出",
               report=str(EXP/"REPORT.md"), reproduce=str(EXP/"REPRODUCE.md"))
    with (root/"manifest.json").open("x") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(len(obj["outputs"]), "已核验的本次实验文件", sha256_file(root/"manifest.json"))


if __name__ == "__main__":
    main()
