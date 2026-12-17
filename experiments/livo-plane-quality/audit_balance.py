"""交叉核验两轮的来源、模型、等价检查和求解精度守恒，归档总收据。"""

import argparse
from pathlib import Path
import subprocess

import numpy as np

from audit import FILES, TRAIN, check, load, load_json, sha256_file, atomic_write_json, trajectory_score
from fit_balance import MODES, regress, train_beta


def scales(folder, mode, frames):
    path = folder / "scales.csv"
    a = np.genfromtxt(path, delimiter=",", names=True)
    check(all(np.isfinite(a[k]).all() for k in a.dtype.names), path)
    check(np.array_equal(a["frame"], np.arange(1, frames+1)) and
          np.all(a["mode"] == 0) and np.all(a["balance"] == mode), path)
    check(a["changed"][0] == 0 and a["visits"][0] == 0 and np.all(a["variance_sum"] == 0), path)
    check(np.all(a["up"] + a["down"] == a["changed"]) and
          np.all(a["changed"] <= a["rows"]) and np.all(a["max_relative_error"] < 1e-10), path)
    check(np.allclose(a["rows"] + a["gain"] - a["loss"], a["weight_sum"], rtol=1e-12)
          and np.all(a["high"] <= 1.2) and np.all(a["low"] >= .8), path)
    summary = {k: int(a[k].sum()) for k in ("rows", "changed", "up", "down", "known", "frozen")}
    for count, diff in (("up", "gain"), ("down", "loss")):
        n = summary[count]
        check(bool(n) == bool(mode), path)
        summary[diff] = float(a[diff].sum()/n) if n else 0.
    return dict(**summary, worst=float(a["max_relative_error"].max()),
                high=float(a["high"].max()), low=float(a["low"].min()), sha256=sha256_file(path))


def audit(root, seq, manifest, fitted):
    src = root / "matrix" / seq
    models = root / "balance"
    path = models / "evaluation" / (seq + ".json")
    model = models / (seq + ".txt")
    score = load_json(path)
    target = fitted["results"][seq]
    check(target["train"] == TRAIN[seq] and target["model_sha256"] == sha256_file(model), model)
    training = root / "matrix" / TRAIN[seq] / "P0"
    for name, digest in fitted["source_sha256"][TRAIN[seq]].items():
        check(sha256_file(training/name) == digest, name)
    grouped, groups = load(training)
    expected = [[m, s, train_beta(s, regress(m, grouped[5], groups[6], s))]
                for m in MODES for s in range(7)]
    check(np.array_equal(expected, np.loadtxt(model)), model)
    check(score["rules"]["evaluate.py"] == sha256_file(Path(__file__).with_name("evaluate.py")), path)
    identity, original = trajectory_score._verified(src / "ref")
    records = {}
    for mode, arm in [(0, "Q0"), *MODES.items()]:
        folder = src / arm
        signature, meta = trajectory_score._verified(folder)
        config = dict(original["config"])
        if mode:
            config.update(balance_mode=mode, quality_model=str(model))
        check(identity == signature and meta["config"] == config and
              meta["binary"] == manifest["binary"] and meta["library"] == manifest["libraries"]["balance"],
              folder)
        hashes = {name: sha256_file(folder/name) for name in (*FILES, "receipt.json")}
        if not mode:
            for name in (*FILES, "quality.csv", "groups.csv", "matched_planes.csv"):
                check(sha256_file(src / "P0" / name) == sha256_file(folder/name), folder/name)
        else:
            check(hashes == score["checks"]["sha256"][arm], folder)
        record = scales(folder, mode, meta["aft_mapped_to_init"]["n"])
        record.update(lio_p95_ms=meta["timing_ms"]["2"][1], vio_p95_ms=meta["timing_ms"]["1"][1],
                      rss_kib=meta["peak_child_kib"], hashes=hashes)
        records[arm] = record
    return dict(arms=records, train=TRAIN[seq], model=sha256_file(model),
                score=sha256_file(path), csv_sha256=sha256_file(path.with_suffix(".csv")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dst", type=Path)
    root = parser.parse_args().dst.resolve()
    manifest = load_json(root/"p_manifest.json")
    fit = root/"balance/fit.json"
    fitted = load_json(fit)
    for name, digest in fitted["script_sha256"].items():
        check(sha256_file(Path(__file__).with_name(name)) == digest, name)
    manifest["libraries"]["balance"] = sha256_file(root/"base/frozen/balance/libfast_livo2_core.so")
    manifest["sources"] = {k: sha256_file(root/"base/frozen"/k/"sources.sha256")
                           for k in manifest["libraries"]}
    manifest["balance"] = dict(code=(root/"balance.sha").read_text().strip(),
                               matrix=(root/"qmatrix.sha").read_text().strip(), fit=sha256_file(fit),
                               entry="experiments/livo-plane-quality/balance.sh",
                               records={s: audit(root, s, manifest, fitted) for s in TRAIN})
    manifest["p_manifest"] = sha256_file(root/"p_manifest.json")
    manifest["verification"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    manifest["worktree"] = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    atomic_write_json(root/"manifest.json", manifest, indent=2, ensure_ascii=False, allow_nan=False)
    for seq, item in manifest["balance"]["records"].items():
        for arm, row in item["arms"].items():
            print(seq, arm, row["rows"], row["up"], row["down"], row["worst"])


if __name__ == "__main__":
    main()
