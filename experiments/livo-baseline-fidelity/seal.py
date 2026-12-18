"""把当前源代码差分、输入特征、发布收据与评分结果冻结到当前实验目录。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def seal(root, data):
    def git(*args, env=None):
        return subprocess.check_output(["git", *args], env=env)

    with tempfile.TemporaryDirectory(dir=root) as temp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(temp) / "index"))
        git("read-tree", "HEAD", env=env)
        git("add", "-A", env=env)
        git("diff", "--cached", "--check", "HEAD", env=env)
        (root / "worktree.patch").write_bytes(git("diff", "--binary", "--cached", "HEAD", env=env))

    files = [root / "worktree.patch"]
    runs = {}
    for path in sorted(root.glob("*/receipt.json")):
        tag = path.parent.name
        receipt = json.loads(path.read_text())
        if not receipt["complete"] or receipt["exits"] != [0, 0]:
            raise ValueError(tag)
        library = root / receipt["arm"] / "libfast_livo2_core.so"
        if receipt["library_sha"] != sha(library):
            raise ValueError("library changed: " + tag)
        for key, n in receipt["outputs"].items():
            if len((path.parent / (key + ".tum")).read_text().splitlines()) != n:
                raise ValueError("count mismatch " + key)
        files.extend(f for f in path.parent.iterdir() if f.is_file())
        files.append(library)
        runs[tag] = receipt
    for key in ("variants", "geometry", "indoor"):
        path = root / (key + ".json")
        json.loads(path.read_text())
        files.append(path)
    files += list((root / "qa").glob("*.log")) + list(root.glob("depth*.npz"))
    files += list(root.glob("*.log"))
    files.append(root / "install/fast_livo2_ros/lib/fast_livo2_ros/fastlivo_mapping")
    sources = {}
    for k in ("01", "03"):
        name = "Dynamic" + k
        cache = data / "embodied-navigation/cache/slam_baselines" / ("M3DGR_" + name)
        raw = data / "SLAM/M3DGR" / (name + ".bag")
        sources[name] = dict(depth=str(raw.relative_to(data)), bytes=raw.stat().st_size,
                             gt=sha(cache / "gt.tum"), metadata=sha(cache / "sensors_livo_10hz_mcap/metadata.yaml"))
    manifest = dict(
        branch=git("branch", "--show-current").decode().strip(),
        commit=git("rev-parse", "HEAD").decode().strip(), worktree="worktree.patch",
        report="experiments/livo-baseline-fidelity/REPORT.md",
        reproduce="experiments/livo-baseline-fidelity/reproduce.sh",
        source=sources, runs=runs, status="completed",
        frame="T_WI, T_IL from extrinsic_R,T, T_CL from Rcl,Pcl, position reference at IMU origin assumed",
        time="MCAP record order, sensor header seconds for pose and depth, zero time offset assumed",
        backup="数据卷单份，工作树差分另存桌面，原始包未变",
        hash={str(f.relative_to(root)): sha(f) for f in set(files)})
    (root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("data", type=Path)
    args = cli.parse_args()
    seal(args.root.resolve(), args.data.resolve())
