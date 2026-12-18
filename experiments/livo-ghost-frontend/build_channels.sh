#!/usr/bin/env bash
# 在已验证的 views 快照上拆分三条干预路径，完全保留旧库。
set -eu
cd "$(git rev-parse --show-toplevel)"
base=$(realpath "${1:?需要 views 的构建目录}")
work=$(realpath -m "${2:?需要新的输出根}")
jobs=${3:-3}
pkg=third_party/fast_livo2
core=$pkg/fast_livo2_core
patch="$PWD/$pkg/patches/ghost-channels.patch"
stage=$work/sources
(cd "$base/sources" && sha256sum --quiet -c "$base/frozen/views/sources.sha256")
mkdir "$work"
mkdir -p "$work/frozen/channels"
cp -a "$base/sources" "$stage"
cp "$base/frozen/views/sources.sha256" "$work/parent.sha256"
(cd "$stage" && git apply "$patch" && sha256sum "$core"/src/*.cpp \
    "$core"/include/fast_livo2_core/core/*.{hpp,h} "$core/CMakeLists.txt") > "$work/frozen/channels/sources.sha256"
MAKEFLAGS="-j$jobs" CMAKE_BUILD_PARALLEL_LEVEL="$jobs" colcon --log-base "$work/log" build \
    --base-paths "$stage/$core" "$stage/$pkg/fast_livo2_ros" --build-base "$work/build" \
    --install-base "$work/install" --parallel-workers 2 \
    --cmake-args "-DPython3_EXECUTABLE=$(command -v python3)" -DBUILD_TESTING=OFF > "$work/build.log" 2>&1
cp "$work/build/fast_livo2_core/libfast_livo2_core.so" "$work/frozen/channels/"
sha256sum "$work/frozen/channels/libfast_livo2_core.so"
