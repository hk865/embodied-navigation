#!/usr/bin/env bash
# 使用公共构建的头路径与动态库，直接验证真实叶节点及原树再次拟合。
set -eo pipefail
source experiments/livo-value-evidence/env.sh
base=$(realpath "${1:?需要公共构建目录}")
[[ "$base" == "$data"/runs/* ]] || exit 1
testdir=$base/test-retirement
mkdir -p "$testdir"
make --no-print-directory -f - flags="$base/build/fast_livo2_core/CMakeFiles/fast_livo2_core.dir/flags.make" \
    lib="$base/frozen/maintenance" output="$testdir/test_retirement" <<'MAKE'
include $(flags)
all:
	$(CXX) $(CXX_INCLUDES) $(CXX_DEFINES) -std=gnu++17 -fPIC -fopenmp -O1 -UNDEBUG \
	    experiments/livo-surface-retirement/test_retirement.cpp -L$(lib) -lfast_livo2_core -o $(output)
MAKE
(cd "$testdir" && LD_LIBRARY_PATH="$base/frozen/maintenance:$LD_LIBRARY_PATH" ./test_retirement)
