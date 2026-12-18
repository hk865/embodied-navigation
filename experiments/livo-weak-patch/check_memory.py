"""在数据卷上单独替换视觉目标文件，比较内存修补前后的数值及泄漏。"""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess


def build(run, directory, source, asan):
    cmake = run / "build/fast_livo2_core"
    commands = json.loads((cmake / "compile_commands.json").read_text())
    vio = next(row for row in commands if row["file"].endswith("/src/vio.cpp"))
    flags = shlex.split(vio["command"])
    flags = flags[:flags.index("-o")]
    if asan:
        # 未插桩的其他编译单元仍使用系统分配器，保持 Eigen 的分配约定一致。
        flags.extend(["-g1", "-O1", "-fno-omit-frame-pointer", "-fsanitize=address",
                      "-DEIGEN_MALLOC_ALREADY_ALIGNED=1"])
    obj = directory / "vio.o"
    subprocess.run([*flags, "-c", source, "-o", obj], cwd=cmake, check=True)
    link = shlex.split((cmake / "CMakeFiles/fast_livo2_core.dir/link.txt").read_text())
    link[link.index("-o")+1] = str(directory / "libfast_livo2_core.so")
    link[link.index("CMakeFiles/fast_livo2_core.dir/src/vio.cpp.o")] = str(obj)
    if asan:
        link.append("-fsanitize=address")
    subprocess.run(link, cwd=cmake, check=True)
    return flags


def check(run, directory, flags, asan):
    test_source = Path(__file__).resolve().parents[2] / "tests/native/livo_weak_patch"
    test = shlex.split((run / "build/fast_livo2_ros/CMakeFiles/fastlivo_mapping.dir/link.txt").read_text())
    expected = str(directory / "libfast_livo2_core.so")
    libraries = [expected if lib.endswith("/libfast_livo2_core.so") else lib
                 for lib in test[test.index("-o")+2:]]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(directory) + ":" + env.get("LD_LIBRARY_PATH", "")
    result = {}
    for name in ["neutral", "mechanism", "stress"]:
        exe = run / "tests" / (name + ".out")
        if asan:
            exe = directory / name
            subprocess.run([*flags, test_source / (name + ".cpp"), "-o", exe, *libraries],
                           cwd=directory, check=True)
        loaded = subprocess.check_output(["ldd", exe], env=env, text=True)
        if expected not in loaded:
            raise RuntimeError("library path mismatch")
        log_path = directory / (name + ".log")
        with log_path.open("w") as log:
            result[name] = subprocess.run([exe], cwd=directory, env=env, stdout=log,
                                          stderr=subprocess.STDOUT).returncode
        if not asan:
            subprocess.run(["cmp", run / "tests" / (name + ".log"), log_path], check=True)
    print(json.dumps(result))
    return int(any(result.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--asan", action="store_true")
    args = parser.parse_args()
    args.directory.mkdir()
    opts = build(args.run.resolve(), args.directory.resolve(), args.source.resolve(), args.asan)
    raise SystemExit(check(args.run.resolve(), args.directory.resolve(), opts, args.asan))
