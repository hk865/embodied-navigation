"""在同一批冻结后端结果上比较等容量关键帧保留策略。"""
import argparse
from pathlib import Path

from embodied_navigation.localization_mapping.backend.memory_benchmark import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "frozen", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reserve", type=int, choices=(0, 1, 2), default=0)
    run(**vars(parser.parse_args()))
