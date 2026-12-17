"""复用同一轨迹与双留出评分，检查基线和实际生效的干预。"""

import argparse
from pathlib import Path
from runpy import run_path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, atomic_write_text, sha256_file
from embodied_navigation.localization_mapping.probability_map import map_query, trajectory_score as ts


def score(data, out, group, seq, prefix, field, log):
    helper = Path(__file__).parents[1] / "livo-revisit-weight/evaluate.py"
    shared = run_path(str(helper))
    prior = data / "runs/livo-plane-joint/20261217-paired"
    old = prior / "matrix" / seq / ("ref" if group == "O" else "S2")
    base = out / group / "matrix" / seq
    target = out / group / "evaluation"
    target.mkdir(parents=True, exist_ok=True)
    folders = {a: base / a for a in ("ref", prefix+"1", prefix+"2")}
    checks = shared["verify"](base, {"A": old, **folders}, False)
    library = sha256_file(out / "base/frozen/maintenance/libfast_livo2_core.so")
    previous = ts._verified(old)[1]
    if group == "S":
        checks["labels"] = sha256_file(prior / "masks" / (seq+"-S.bin"))
    costs = {}
    for mode, (name, folder) in enumerate(folders.items()):
        receipt = ts._verified(folder)[1]
        cfg = {**previous["config"], field: mode}
        if log:
            cfg[log] = str(folder / "maintenance.csv")
        if cfg != receipt["config"] or receipt["library"] != library:
            raise ValueError(f"模式、输入控制或动态库不一致 {folder}")
        runs = np.genfromtxt(folder / "processing.csv", names=True, delimiter=",")
        costs[name] = dict(peak_child_kib=receipt["peak_child_kib"], elapsed_s=receipt["elapsed_s"])
        for stage in (1, 2):
            values = runs["cost_ms"][runs["stage"] == stage]
            costs[name][str(stage)] = dict(n=len(values), mean_ms=float(values.mean()),
                                            p95_ms=float(np.percentile(values, 95)))
        if group == "S":
            fields = ("frame", "raw", "labels", "discarded")
            def counts(path):
                return np.genfromtxt(path / "returns.csv", names=True, delimiter=",")[list(fields)]
            if not np.array_equal(counts(old), counts(folder)):
                raise ValueError(f"替换数量不一致 {folder}")
    pose = ts.score(seq, folders, data / "cache/slam_baselines" / ("M3DGR_"+seq))
    aliases = {"A" if a == "ref" else a: f for a, f in folders.items()}
    render = map_query.renderer(out / "render.so")
    keys = tuple(aliases)
    mapping = shared["maps"](data, aliases, target, seq, render, (keys,))[keys]
    for sensor in ("avia", "depth"):
        mapping[sensor]["ref"] = mapping[sensor].pop("A")
    rules = {p.name: sha256_file(p) for p in (helper, Path(__file__), Path(ts.__file__),
                                               Path(map_query.__file__), out / "render.so")}
    payload = dict(inputs=group, sequence=seq, checks=checks, rules=rules, pose=pose, costs=costs,
                   mapping=mapping, library=library)
    atomic_write_json(target/(seq+".json"), payload, indent=2, ensure_ascii=False, allow_nan=False)
    table = shared["table"](pose, {tuple(folders): mapping}, False)
    atomic_write_text(target/(seq+".csv"), table)
    print(seq, group, table, sep="\n", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "out"):
        parser.add_argument(key, type=Path)
    for key in ("group", "seq", "prefix", "field", "log"):
        parser.add_argument(key)
    score(**vars(parser.parse_args()))
