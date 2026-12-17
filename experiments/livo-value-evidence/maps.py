"""用留出测距检查实际地图。同一输入只解码一次，逐组保存独立评分。"""
import json
from pathlib import Path
import sys
import numpy as np
from embodied_navigation.localization_mapping.probability_map import map_query, trajectory_score
from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.localization_mapping.probability_map.map_query import Depth, Laser, renderer, predict, summarize


def score(data, out):
    render = renderer(out/"render.so")
    runs = data/"runs"
    pack = runs/"livo-replay-evidence/20261216-sensors"
    depth = runs/"livo-joint-frontend/20261216-closed-loop/depth"
    batch = "20261217-causal"
    rules = {Path(k).name:sha256_file(Path(k)) for k in
             (__file__, map_query.__file__, trajectory_score.__file__, out/"render.so")}
    cases = {
        "observe": ("livo-value-observe", "matrix", ["A", "B", "C", "D", "E"]),
        "commit": ("livo-map-commit-order", "matrix", ["early", "late", "preview"]),
        "lidar": ("livo-value-match-lidar", "matrix", ["full", "uniform", "information", "risk"]),
        "visual": ("livo-value-match-visual", "", ["sparse", "all", "uniform", "weak", "view"]),
    }
    for seq in ("Dynamic01", "Dynamic03", "Corridor02", "Hilti_Exp18"):
        inputs = {"heldout": pack/seq/"heldout.npz"} if seq == "Hilti_Exp18" else {
            "depth": depth/(seq+".npz"), "avia": pack/("M3DGR_"+seq)/"avia.npz"}
        for sensor, path in inputs.items():
            source = None
            checksum = sha256_file(path)
            for key, (branch, parent, arms) in cases.items():
                base = runs/branch/batch/parent/seq
                dst = out/"maps-final"/key/seq/sensor
                dst.mkdir(parents=True, exist_ok=True)
                if not all((base/a/"receipt.json").is_file() for a in arms):
                    print("等待", key, seq, flush=True)
                    continue
                paths, checks = {}, {}
                identity = None
                for arm in arms:
                    folder = base/arm
                    observed, meta = trajectory_score._verified(folder)
                    if identity is None:
                        identity = observed
                    if identity != observed:
                        raise ValueError(f"非同一输入或配置 {folder}")
                    if not meta["complete"] or meta["config"]["seconds"] != 45.:
                        raise ValueError(str(folder))
                    checks[arm] = [sha256_file(folder/file) for file in
                                   ("planes.bin", "post_vio_odometry.tum", "frontend.yaml", "camera.yaml", "receipt.json")]
                    paths[arm] = dst/(arm+".npz")
                manifest = {"rules":rules, "gap_s":1., "source": str(path), "sha256": checksum, "maps": checks}
                receipt = dst/"inputs.json"
                if receipt.exists() and json.loads(receipt.read_text()) == manifest and (dst/"scores.json").exists() and all(p.is_file() for p in paths.values()):
                    continue
                if source is None:
                    source = Depth(path) if sensor == "depth" else Laser(path)
                for arm, output in paths.items():
                    predict(base/arm, source, render, 1., output)
                result = summarize(paths)
                if result["views"] != 14:
                    raise ValueError(f"评分视角不全 {dst}")
                with np.load(paths[arms[0]]) as baseline:
                    base_err = baseline["truth"]-baseline["pred"]
                    short = base_err > .30
                    right = abs(base_err) <= .10
                for arm, output in paths.items():
                    with np.load(output) as frame:
                        err = frame["truth"]-frame["pred"]
                        result[arm]["recovered"] = int((short & (abs(err) <= .10)).sum())
                        result[arm]["short_count"] = int(short.sum())
                        result[arm]["lost"] = int((right & ~np.isfinite(err)).sum())
                        result[arm]["correct_count"] = int(right.sum())
                        result[arm]["short30"] = float((err > .30).mean())
                        result[arm]["long30"] = float(((err < -.30) & np.isfinite(err)).mean())
                (dst/"scores.json").write_text(json.dumps(result, indent=2, allow_nan=False))
                receipt.write_text(json.dumps(manifest, indent=2))
                print(key, seq, sensor, result["views"], result["rays"], flush=True)


if __name__ == "__main__":
    score(*map(Path, sys.argv[1:]))
