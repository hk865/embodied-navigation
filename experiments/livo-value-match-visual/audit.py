"""核验控制等价、求解掩码与视觉生效，输出固定候选和真实选行摘要。"""

import argparse
from pathlib import Path

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.localization_mapping.probability_map.visual_audit import CASES, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    for case in CASES:
        folder = args.folder/case
        data = audit(folder)
        atomic_write_json(folder/"audit.json", data, indent=2, ensure_ascii=False, allow_nan=False)
        fixed = data["all"]["options"]
        print(case, "固定候选保留比例、弱向信息保留比例、平均相关、每留出图块预期残差减少")
        for name, row in fixed.items():
            print(name, "%.4f %.4f %.4f %.6f" % (row["selected"]/row["valid"],
                  row["trace"]/fixed["all"]["trace"], row["ncc"], row["per_test"]))


if __name__ == "__main__":
    main()
