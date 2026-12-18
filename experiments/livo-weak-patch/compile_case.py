"""沿用 CMake 的真实编译和链接参数，在数据卷副本中执行视觉单测。"""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess


def compile_case(run, pkg, name, baseline, library_name=None):
    work = run / "tests"
    build = run / "build"
    source = Path(__file__).resolve().parents[2] / "tests/native/livo_weak_patch"
    commands = json.loads((build / "fast_livo2_core/compile_commands.json").read_text())
    ref = next(row for row in commands if row["file"].endswith("/src/vio.cpp"))
    compiler = shlex.split(ref["command"])
    flags = compiler[:compiler.index("-o")]
    if baseline:
        # 防止测试程序和动态库的 VIOManager 布局不一致。
        flags = [s.replace(str(run / "source" / pkg), str(Path.cwd() / pkg)) for s in flags]
    prefix = work / ("base" if baseline else (library_name + "-" if library_name else "") + name)
    obj = prefix.with_suffix(".o")
    executable = prefix.with_suffix(".out")
    subprocess.run([*flags, "-c", str(source / (name + ".cpp")), "-o", obj], check=True)
    link = shlex.split((build / "fast_livo2_ros/CMakeFiles/fastlivo_mapping.dir/link.txt").read_text())
    libraries = link[link.index("-o")+2:]
    library = run / ("original" if baseline else "install/fast_livo2_core/lib")
    if library_name:
        library = run / library_name
    libraries = [str(library / "libfast_livo2_core.so") if lib.endswith("/libfast_livo2_core.so")
                 else lib for lib in libraries]
    subprocess.run([link[0], "-pthread", "-fopenmp", obj, "-o", executable, *libraries], check=True)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(library) + ":" + env.get("LD_LIBRARY_PATH", "")
    loaded = subprocess.check_output(["ldd", executable], env=env, text=True)
    if str(library / "libfast_livo2_core.so") not in loaded:
        raise RuntimeError("library path mismatch")
    with prefix.with_suffix(".log").open("w") as log:
        subprocess.run([executable, *([library_name] if library_name else [])], env=env, stdout=log, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("mode", choices=["base", "neutral", "mechanism", "stress", "marginal", "bounds"])
    parser.add_argument("--library")
    args = parser.parse_args()
    (args.run / "tests").mkdir(exist_ok=True)
    mode = "neutral" if args.mode == "base" else args.mode
    compile_case(args.run, Path("third_party/fast_livo2"), mode, args.mode == "base", args.library)


if __name__ == "__main__":
    main()
