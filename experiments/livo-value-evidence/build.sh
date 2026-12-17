#!/usr/bin/env bash
# 在数据卷内的空目录重建所有库。先加载 ROS、vikit 和 Livox 开发前缀。
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
root=$PWD
out=$(realpath -m "${1:?需要数据卷构建目录}")
test -n "${PROJECT_DATA_ROOT:-}" && [[ "$out" == "$PROJECT_DATA_ROOT"/embodied-navigation/runs/* ]] || exit 1
jobs=${2:-4}
pkg=third_party/fast_livo2
core=$pkg/fast_livo2_core
src=src/embodied_navigation/localization_mapping/_cpp/livo_experiment
stage=$out/sources
inc=$stage/$core/include/fast_livo2_core/core
build=$out/build/fast_livo2_core
lib=libfast_livo2_core.so
mkdir -p "$out"
# 避免复用上次的源代码、CMake 缓存和运行收据。
mkdir "$stage" "$out/frozen"
mkdir -p "$stage/third_party"
cp -a "$pkg" "$stage/third_party/"

function apply_overlay() {
    (cd "$stage" && git apply "$root/$pkg/patches/$1.patch")
}
function use_module() {
    cp "$src/$1.cpp" "$stage/$core/src/"
    cp "$src/$1.hpp" "$inc/"
}
function freeze_library() {
    local name=$1
    mkdir "$out/frozen/$name"
    cmake --build "$build" --target fast_livo2_core -j"$jobs" > "$out/frozen/$name/build.log" 2>&1
    cp "$build/$lib" "$out/frozen/$name/"
    (cd "$stage" && sha256sum "$core"/src/*.cpp "$core"/include/fast_livo2_core/core/*.{hpp,h} \
        "$core/CMakeLists.txt") > "$out/frozen/$name/sources.sha256"
    sha256sum "$out/frozen/$name/$lib"
}

apply_overlay serial-replay
apply_overlay rosbag-dependency
use_module joint_replay
apply_overlay visual-bounds
MAKEFLAGS="-j$jobs" CMAKE_BUILD_PARALLEL_LEVEL="$jobs" colcon --log-base "$out/log" build \
    --base-paths "$stage/$core" "$stage/$pkg/fast_livo2_ros" --build-base "$out/build" \
    --install-base "$out/install" --parallel-workers 2 \
    --cmake-args "-DPython3_EXECUTABLE=$(command -v python3)" -DBUILD_TESTING=OFF > "$out/build.log" 2>&1
freeze_library control
