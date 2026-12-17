"""调用移动段共同回放器，冻结每个修订事件与原输入哈希。不读取真值。"""
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]/"src"), str(HERE.parent/"livo-isaac-walk/motion")]
from replay import digest, git, inspect, run_arm, sha
from embodied_navigation.common.runtime_io import atomic_write_json, load_json

ARMS = ("ref", "world", "map", "sync")
CASES = ("corridor-walk", "lobby-walk", "room-walk", "stairs-walk")
OUTPUTS = ("matches.csv", "candidates.csv", "trace.csv", "world.csv", "planes.bin", "event.csv",
           "receipt.json", "image_updates.csv", "aft_mapped_to_init.tum", "post_vio_odometry.tum",
           "windows.csv", "frontend.yaml", "camera.yaml", "retirement.csv")


def budget(run):
    total = sum(p.stat().st_size for p in run.parent.rglob("*") if p.is_file())
    if total >= 640*2**20 or shutil.disk_usage(run).free < 100*2**30:
        raise RuntimeError("达到分支预算或剩余空间低于停止线")
    return total


def batch(run, base):
    inputs = run.parents[1]/"livo-isaac-walk/20261217-moving"
    md = dict(branch=git("branch", "--show-current"), commit=git("rev-parse", "HEAD"),
              status=git("status", "--porcelain"), diff=git("diff", "HEAD"),
              sources={p.name: sha(p) for p in HERE.iterdir() if p.is_file()},
              build={p.name: sha(p) for p in (run/"frontend").iterdir() if p.is_file()},
              source=str(inputs), library=str(base), cpu=sorted(os.sched_getaffinity(0)),
              method="experiments/livo-backend-map-feedback/REPORT.md",
              command=f"bash experiments/livo-backend-map-feedback/run.sh {run.name}",
              backup="直接复用旧输入与冻结库，无独立备份", runs={}, complete=False)
    try:
        for name in CASES:
            folder = inputs/"input"/name
            destination = run/name
            destination.mkdir()
            previous = load_json(inputs/"results"/name/"ref/receipt.json")
            counts, points, hashes = inspect(folder)
            signature = digest(hashes)
            atomic_write_json(destination/"inputs.json", hashes)
            md["runs"][name] = {}
            for arm in ARMS:
                budget(run)
                trial = destination/arm
                event = destination/(arm+".txt")
                event.write_text(f"{arm} 40 0.010 0.100\n")
                args = SimpleNamespace(install=run/"frontend", library=base/"frozen/maintenance",
                                       template=base.parent/"O/matrix/Dynamic01/B1", output=trial,
                                       bag=folder, arm="ref", seconds=-1.0, extra=None)
                report = run_arm(args, signature, counts, points)
                entry = {k: sha(trial/k) for k in OUTPUTS}
                entry["event_config"] = sha(event)
                md["runs"][name][arm] = entry
                for k in ("input_sha256", "library", "windows", "common_config_sha256", "calib", "cpu"):
                    if previous[k] != report[k]:
                        raise ValueError(f"原版条件不一致 {name} {arm} {k}")
                if arm in ("ref", "world"):
                    for stream in ("aft_mapped_to_init", "post_vio_odometry"):
                        if previous[stream] != report[stream]:
                            raise ValueError(f"原版轨迹不一致 {name} {arm} {stream}")
                atomic_write_json(run/"replay.json", md, indent=2, ensure_ascii=False)
        md["complete"] = True
    finally:
        md["branch_bytes"] = budget(run)
        atomic_write_json(run/"replay.json", md, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    batch(*map(Path, sys.argv[1:]))
