#!/usr/bin/env bash
# 参数为已完成构建的回放目录和新的测试输出目录，以及可选的对照源码。沿用同一 ROS 及依赖环境。
set -eo pipefail
build=$(realpath "$1/build/live_frontend_core")
source "$1/install/setup.bash"
source_dir=$(dirname "$(realpath "$0")")
source_file=${3:-"$source_dir/test_plane_retirement.cpp"}
mkdir "$2"
export TMPDIR=$(realpath "$2")
# 沿用已编译前端的依赖、对齐和宏定义，使测试操作真实八叉树结构。
python3 - "$build" "$source_file" "$TMPDIR/check_planes" <<'PY'
from pathlib import Path
import shlex
import subprocess
import sys

base = Path(sys.argv[1])
target = base / 'CMakeFiles/live_frontend_core.dir'
options = []
for line in (target / 'flags.make').read_text().splitlines():
    if line.startswith(('CXX_DEFINES =', 'CXX_INCLUDES =')):
        options.extend(shlex.split(line.split('=', 1)[1]))
links = shlex.split((target / 'link.txt').read_text())
last = max(i for i, x in enumerate(links) if x.endswith('.o'))
subprocess.run(['g++', '-std=c++17', '-O1', '-fopenmp', '-fPIC', *options, sys.argv[2],
                '-L' + str(base), '-llive_frontend_core', *links[last+1:], '-o', sys.argv[3]], check=True)
PY
"$TMPDIR/check_planes"
