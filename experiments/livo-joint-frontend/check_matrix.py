"""独立于生成分数的索引，核验全程同核型主矩阵、对照与补跑。"""
import argparse
from collections import Counter
import json
from pathlib import Path

from embodied_navigation.localization_mapping.livo_research.receipts import (
    files, verified_run,
)
from embodied_navigation.localization_mapping.livo_research.rollup import (
    PRIMARY, digest, index, table,
)


def repeat_check(folder, first, cpu):
    a, b = (json.loads((x/"receipt.json").read_text()) for x in (folder, first))
    if (verified_run(folder, cpu, events=False) != verified_run(first, cpu, events=False)
            or any(a[k] != b[k] for k in ("arm", "binary", "library", "config"))):
        raise ValueError(f"different experiment {folder} {first}")
    if files(folder) != files(first):
        raise ValueError(f"repeat differs {folder} {first}")


def verify(root, target, cpus, seq):
    result = []
    for cpu in cpus:
        plan = root/"scores"/"delay-1"/cpu/seq/"pose.json"
        mapping = json.loads(plan.read_text())["groups"]
        arms = {key: root/path for key, path in mapping.items()}
        paths, repeated = index(root, seq, cpu)
        if arms != paths or not set(PRIMARY) <= arms.keys():
            raise ValueError(f"incomplete or inconsistent score group {plan}")
        baseline = verified_run(arms["00O"], cpu, events=False)
        for arm, path in arms.items():
            if verified_run(path, cpu, events=False) != baseline:
                raise ValueError(f"not the same input {path}")
            row = json.loads((path/"receipt.json").read_text())
            if arm in PRIMARY and row["library"] != target:
                raise ValueError(f"different main build {path}")
            result.append(dict(sequence=seq, cpu=cpu, arm=arm, run=str(path.relative_to(root)),
                               primary=arm in PRIMARY, binary=row["binary"], library=row["library"],
                               repeats=0))
        extra = {root/r["group"]/seq/r["arm"] for r in repeated}
        extra.update(p.parent for p in (root/("isolation-"+cpu)/seq).glob("*/receipt.json"))
        for folder in sorted(extra):
            repeat_check(folder, arms[folder.name], cpu)
            next(r for r in result if r["arm"] == folder.name and r["cpu"] == cpu)["repeats"] += 1
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sequences", nargs="+")
    parser.add_argument("--cores", nargs="+", choices=("P", "E"), default=["P", "E"])
    args = parser.parse_args()
    target = digest(args.root/"frozen"/"main"/"libfast_livo2_core.so")
    rows = [r for seq in args.sequences for r in verify(args.root, target, args.cores, seq)]
    binary = Counter(r["binary"] for r in rows if r["primary"])
    if len(binary) != 1:
        raise ValueError(f"inconsistent main executables {binary}")
    table(args.output, rows)
    print(len(rows), sum(binary.values()), sum(r["repeats"] for r in rows))


if __name__ == "__main__":
    main()
