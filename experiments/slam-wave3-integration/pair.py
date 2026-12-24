"""仅按干预前原生位姿配对。保留所有尝试，不读取真值或终点评分。"""

import argparse
from pathlib import Path

from matrix import MAX_ATTEMPTS, filtered, git, load_json, prefix, reference_prefix, replay, save, sha256_file


def repeat(binary, first, case, target, aiding, dest, domain):
    """按历史冻结配置逐组复跑。新矩阵直接使用 matrix.py 的 --reference。"""
    initial = load_json(first / "manifest.json")
    source = Path(initial["source"])
    if initial["state"] != "complete" or initial["binary"] != sha256_file(binary):
        raise ValueError("首轮未完成或程序已变更")
    if initial["inputs"]["input_sha256"] != sha256_file(source / "input.bin"):
        raise ValueError("传感器流不一致")
    expected = reference_prefix(first/target, initial["inputs"], source.name)
    n = len(expected)
    if initial["library"] != sha256_file(binary.parents[1]/"install/ros/lib/libfast_livo2_core.so"):
        raise ValueError("前端库已变更")
    for name, digest in initial["aiding"].items():
        if sha256_file(aiding/name) != digest:
            raise ValueError("补救观测已变更")
    frozen = first / case / "config.yaml"
    original = load_json(first/case/"receipt.json")["config_sha256"]
    if sha256_file(frozen) != original:
        raise ValueError("首轮配置已变更")
    dest.mkdir(parents=True)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        out = dest / str(attempt)
        rc = replay(binary, source, out, case, aiding, domain,
                    prefix_filter=lambda *args: filtered(*args, expected), frozen_config=frozen)
        if load_json(out / "receipt.json")["config_sha256"] != original:
            raise ValueError("复跑配置不一致")
        if rc == 0 and prefix(out, n) == expected:
            save(dest / "matched.json", dict(attempt=attempt, original=str(first), target=target, case=case,
                                              prefix_length=n, commit=git("rev-parse", "HEAD")))
            return
    raise RuntimeError(f"{MAX_ATTEMPTS} 次复跑均无相同前缀")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "first", "case", "target", "aiding", "dest", "domain"):
        parser.add_argument(arg, type=str if arg in ("case", "target") else int if arg == "domain" else Path)
    repeat(**vars(parser.parse_args()))
