"""检查选块记录是否改变前端，用空间留出对比相同候选下的选块策略。"""
import argparse
from pathlib import Path

from embodied_navigation.localization_mapping.livo_research.counterfactual import compare, summarize
from embodied_navigation.localization_mapping.livo_research.rollup import index, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("sequence", nargs="+")
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    checks, results = [], []
    for seq in args.sequence:
        for core in ("P", "E"):
            if seq == "Hilti_Exp18":
                baseline = args.root/("activation-conditional-"+core)/seq/"00W"
                folder = args.root/("paired-trigger-"+core)/seq/"00W"
            else:
                baseline = index(args.root, seq, core)[0]["00W"]
                folder = args.root/("paired-"+core)/seq/"00W"
            check, rows = compare(folder, baseline)
            checks.append(dict(sequence=seq, cpu=core, **check))
            table(args.directory/f"{seq}-{core}.csv", rows)
            for result in summarize(rows):
                print(seq, core, result["weak"], result["frames"],
                      *(round(result[k], 6) for k in ("G_ratio", "W_ratio", "O_ratio",
                                                       "G_variance", "W_variance")), flush=True)
                results.append(dict(sequence=seq, cpu=core, **result))
    table(args.directory/"integrity.csv", checks)
    table(args.directory/"summary.csv", results)


if __name__ == "__main__":
    main()
