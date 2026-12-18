#!/usr/bin/env bash
# 以不可变父快照为输入，在数据卷独立重建附加分析库。
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
base=$(realpath "${1:?需要三种干预的构建根}")
output=$(realpath -m "${2:?需要空白构建根}")
jobs=${3:-3}
pkg=third_party/fast_livo2
core=$pkg/fast_livo2_core
analysis=src/embodied_navigation/localization_mapping/_cpp/livo_ghost/analysis
src=$output/sources
frozen=$output/frozen/information
parent=$base/frozen/channels/sources.sha256
(cd "$base/sources" && sha256sum -c --quiet "$parent")
mkdir "$output"
mkdir -p "$frozen"
cp "$parent" "$output/parent.sha256"
cp -a "$base/sources" "$src"
cp "$analysis/information_trace.hpp" "$src/$core/include/fast_livo2_core/core/"
cp "$analysis/information_trace.cpp" "$src/$core/src/"
patch="$PWD/$pkg/patches/ghost-information.patch"
(cd "$src" && git apply "$patch" && sha256sum "$core"/src/*.cpp \
    "$core"/include/fast_livo2_core/core/*.{hpp,h} "$core/CMakeLists.txt") > "$frozen/sources.sha256"
export MAKEFLAGS="-j$jobs" CMAKE_BUILD_PARALLEL_LEVEL="$jobs"
colcon --log-base "$output/log" build --base-paths "$src/$core" "$src/$pkg/fast_livo2_ros" \
    --build-base "$output/build" --install-base "$output/install" --parallel-workers 2 \
    --cmake-args "-DPython3_EXECUTABLE=$(command -v python3)" -DBUILD_TESTING=OFF > "$output/build.log" 2>&1
cp "$output/build/fast_livo2_core/libfast_livo2_core.so" "$frozen/"
sha256sum "$frozen/libfast_livo2_core.so"
