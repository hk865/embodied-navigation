"""仅按干预前原生位姿配对。保留所有尝试，不读取真值或终点评分。"""

import argparse
from pathlib import Path

from matrix import load_json, replay, save, sha256_file


def prefix(path, n=16):
    """逐值比较原生位置和四元数，同时锁定整数相机时钟。"""
    with (path / "online.txt").open() as stream:
        rows = [stream.readline().split() for _ in range(n)]
    if any(len(row) != 23 for row in rows):
        raise ValueError("原生前缀不完整")
    return [(row[0], *row[15:22]) for row in rows]


def repeat(binary, first, case, target, aiding, dest, domain):
    """两组预热期间均未筛掉动态点，首次前缀一致即停止复跑。"""
    initial = load_json(first / "manifest.json")
    source = Path(initial["source"])
    if initial["state"] != "complete" or initial["binary"] != sha256_file(binary):
        raise ValueError("首轮未完成或程序已变更")
    if initial["inputs"]["input_sha256"] != sha256_file(source / "input.bin"):
        raise ValueError("传感器流不一致")
    expected = prefix(first/target)
    original = load_json(first/case/"receipt.json")["config_sha256"]
    dest.mkdir(parents=True)
    for attempt in range(1, 7):
        out = dest / str(attempt)
        if replay(binary, source, out, case, aiding, domain):
            raise RuntimeError(f"复跑失败 {out}")
        if load_json(out / "receipt.json")["config_sha256"] != original:
            raise ValueError("复跑配置不一致")
        if prefix(out) == expected:
            save(dest / "matched.json", dict(attempt=attempt, original=str(first), target=target, case=case))
            return
    raise RuntimeError("六次复跑均无相同前缀")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "first", "case", "target", "aiding", "dest", "domain"):
        parser.add_argument(arg, type=str if arg in ("case", "target") else int if arg == "domain" else Path)
    repeat(**vars(parser.parse_args()))
