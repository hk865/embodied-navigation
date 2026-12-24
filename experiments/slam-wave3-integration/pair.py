"""仅按干预前原生位姿配对。保留所有尝试，不读取真值或终点评分。"""

import argparse
import shutil
import struct
import subprocess
import time
from pathlib import Path

from matrix import git, load_json, replay, save, sha256_file


def prefix(path, n):
    """逐值比较原生位置和四元数，同时锁定整数相机时钟。"""
    with (path / "online.txt").open() as stream:
        rows = [stream.readline().split() for _ in range(n)]
    if any(len(row) != 23 for row in rows):
        raise ValueError("原生前缀不完整")
    return [(row[0], *row[15:22]) for row in rows]


def filtered(command, out, options, expected):
    """按原顺序送入完整传感器记录，前缀不匹配即正常结束输入，保留短轨迹。"""
    path = Path(command[1])
    command[1] = "/dev/stdin"
    with path.open("rb") as source, subprocess.Popen(command, stdin=subprocess.PIPE, **options) as process:
        with process.stdin as pipe:
            # 两组实包的首 40 MiB 都能覆盖 16 个曝光时刻，按记录边界停送。
            while source.tell() < 40 * 1024**2:
                header = source.read(13)
                if not header:
                    break
                size, = struct.unpack_from("<I", header, 9)
                pipe.write(header)
                pipe.write(source.read(size))
            pipe.flush()
            file = out / "online.txt"
            for _ in range(1000):
                if file.exists() and file.read_bytes().count(b"\n") >= len(expected):
                    break
                if process.poll() is not None:
                    raise RuntimeError("前缀回放提前结束")
                time.sleep(.01)
            matched = prefix(out, len(expected)) == expected
            if matched:
                shutil.copyfileobj(source, pipe, length=1024**2)
    if process.returncode:
        raise RuntimeError(f"原生回放异常 {out}")
    return 0 if matched else 2


def repeat(binary, first, case, target, aiding, dest, domain):
    """两组预热期间均未筛掉动态点，首次前缀一致即停止复跑。"""
    initial = load_json(first / "manifest.json")
    source = Path(initial["source"])
    if initial["state"] != "complete" or initial["binary"] != sha256_file(binary):
        raise ValueError("首轮未完成或程序已变更")
    if initial["inputs"]["input_sha256"] != sha256_file(source / "input.bin"):
        raise ValueError("传感器流不一致")
    # Dynamic03 从索引 7 起已可能按动态掩码剔除匹配，后续估计不能用于配对。
    n = 7 if source.name == "Dynamic03" else 16
    expected = prefix(first/target, n)
    if initial["library"] != sha256_file(binary.parents[1]/"install/ros/lib/libfast_livo2_core.so"):
        raise ValueError("前端库已变更")
    for name, digest in initial["aiding"].items():
        if sha256_file(aiding/name) != digest:
            raise ValueError("补救观测已变更")
    original = load_json(first/case/"receipt.json")["config_sha256"]
    dest.mkdir(parents=True)
    for attempt in range(1, 7):
        out = dest / str(attempt)
        rc = replay(binary, source, out, case, aiding, domain,
                    prefix_filter=lambda *args: filtered(*args, expected))
        if load_json(out / "receipt.json")["config_sha256"] != original:
            raise ValueError("复跑配置不一致")
        if rc == 0 and prefix(out, n) == expected:
            save(dest / "matched.json", dict(attempt=attempt, original=str(first), target=target, case=case,
                                              prefix_length=n, commit=git("rev-parse", "HEAD")))
            return
    raise RuntimeError("六次复跑均无相同前缀")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "first", "case", "target", "aiding", "dest", "domain"):
        parser.add_argument(arg, type=str if arg in ("case", "target") else int if arg == "domain" else Path)
    repeat(**vars(parser.parse_args()))
