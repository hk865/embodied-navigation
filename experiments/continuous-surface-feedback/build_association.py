"""复用既有原生编译收据，仅在独立构建目录中叠加离线回放补丁和专用入口。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shlex
import subprocess

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file

HERE = Path(__file__).resolve().parent


def build(prefix, patch, guard, out, jobs):
    """在独立构建目录中叠加关联补丁，并记录所用原生前缀和约束选择器。"""
    base = prefix/"build"/"core"
    core = prefix/"source"/"third_party"/"fast_livo2"/"fast_livo2_core"
    flags = base/"CMakeFiles"/"fast_livo2_core.dir"/"flags.make"
    options = []
    for line in flags.read_text().splitlines():
        if line.startswith(("CXX_DEFINES =", "CXX_INCLUDES =", "CXX_FLAGS =")):
            options.extend(shlex.split(line.split("=", 1)[1]))
    host = flags.with_name("link.txt")
    link = shlex.split(host.read_text())
    out.mkdir(parents=True, exist_ok=False)
    guard_hash = sha256_file(guard)
    if guard_hash != "70d0658fa95c27b92d5faad6e79914afa88230e8c69a2c79f87bb14a482fed3c":
        raise ValueError("退化选择头与固定提交不同")
    subprocess.run(["patch", "--batch", "--fuzz=0", "-p7", "-i", str(guard.resolve())], cwd=out, check=True)
    source = out/"fast_livo2_core"/"src"
    source.mkdir(parents=True)
    replacement = ("voxel_map.cpp", "vio.cpp")
    for key in replacement:
        (source/key).write_bytes((core/"src"/key).read_bytes())
    subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", str(patch.resolve())], cwd=out, check=True)
    inputs = [*(source/n for n in replacement), HERE/"sensor_replay.cpp", HERE/"frozen_association.cpp"]
    extra = {}
    for line in flags.read_text().splitlines():
        if line.startswith("# Custom defines:"):
            entry, defs = line.split(" = ")
            extra[entry.split("/")[-1].split(".o_")[0]] = ["-D"+s for s in defs.split(";")]

    def compile_one(src):
        command = [link[0], *options, *extra.get(src.name, []), "-I"+str(HERE), "-I"+str(out), "-c", str(src),
                   "-o", str(out/(src.name+".o"))]
        subprocess.run(command, check=True, cwd=out)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(compile_one, inputs))
    # 同一套入口分别链接未动过的原生目标文件和仅加两个接点的目标文件，做零改动等价核验。
    objects = {p: sha256_file(base/p) for p in link if p.endswith(".o")}
    for name in ("original", "instrumented"):
        command = [link[0], str(out/"sensor_replay.cpp.o"), str(out/"frozen_association.cpp.o")]
        for p in link[1:]:
            if p in ("-shared", "-Wl,-soname,libfast_livo2_core.so"):
                continue
            if p == "libfast_livo2_core.so":
                p = str(out/name)
            elif p.endswith(".o"):
                candidate = out/Path(p).name
                p = str(candidate if name == "instrumented" and candidate.exists() else base/p)
            command.append(p)
        subprocess.run(command, cwd=out, check=True)
    atomic_write_json(out/"build.json", dict(patch=sha256_file(patch), guard=guard_hash,
                      flags=sha256_file(flags),
                      link=sha256_file(host), objects=objects, extra=extra,
                      sources={p.name: sha256_file(p) for p in [*inputs, HERE/"frozen_association.hpp"]},
                      binaries={k: sha256_file(out/k) for k in ("original", "instrumented")}), indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prefix", "patch", "guard", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    build(**vars(parser.parse_args()))
