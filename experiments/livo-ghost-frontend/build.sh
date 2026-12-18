#!/usr/bin/env bash
# 输入为联合实验按 reuse 阶段停止的构建目录。本脚本只在新运行目录内应用补丁。
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
root=$PWD
base=$(realpath "${1:?需要联合实验构建根}")
out=$(realpath -m "${2:?需要新的数据卷目录}")
jobs=${3:-3}
pkg=third_party/fast_livo2
core=$pkg/fast_livo2_core
src=src/embodied_navigation/localization_mapping/_cpp/livo_ghost
stage=$out/sources
inc=$stage/$core/include/fast_livo2_core/core
mkdir -p "$out"
(cd "$base/sources" && sha256sum --quiet -c "$base/frozen/reuse/sources.sha256")
cp "$base/frozen/reuse/sources.sha256" "$out/parent.sha256"
mkdir "$stage" "$out/frozen"
cp -a "$base/sources/third_party" "$stage/"
joint=$(realpath "${4:?需要联合实验工作树}")
for header in "$src"/ghost_*.hpp; do cp "$header" "$inc/"; done
cp "$src"/*.cpp "$stage/$core/src/"
# 只复用实图几何求交函数，程序没有离线评分输入。
cp "$joint/src/embodied_navigation/localization_mapping/_cpp/livo_experiment/render_leaves.cpp" "$stage/$core/src/background_queries.cpp"
(cd "$stage" && git apply "$root/$pkg/patches/ghost-history.patch")
variant=views
if [[ "${5:-}" == footprint || "${5:-}" == lineage ]]; then
    variant=footprint
    cp "$src/finite_surface.hpp" "$inc/"
    (cd "$stage" && git apply "$root/$pkg/patches/ghost-footprint.patch")
fi
if [[ "${5:-}" == lineage ]]; then
    variant=lineage
    cp "$src/surface_source.hpp" "$inc/"
    (cd "$stage" && git apply "$root/$pkg/patches/ghost-lineage.patch")
fi
MAKEFLAGS="-j$jobs" CMAKE_BUILD_PARALLEL_LEVEL="$jobs" colcon --log-base "$out/log" build \
    --base-paths "$stage/$core" "$stage/$pkg/fast_livo2_ros" --build-base "$out/build" \
    --install-base "$out/install" --parallel-workers 2 \
    --cmake-args "-DPython3_EXECUTABLE=$(command -v python3)" -DBUILD_TESTING=OFF > "$out/build.log" 2>&1
mkdir "$out/frozen/$variant"
cp "$out/build/fast_livo2_core/libfast_livo2_core.so" "$out/frozen/$variant/"
(cd "$stage" && sha256sum "$core"/src/*.cpp "$core"/include/fast_livo2_core/core/*.{hpp,h} "$core/CMakeLists.txt") > "$out/frozen/$variant/sources.sha256"
sha256sum "$out/frozen/$variant/libfast_livo2_core.so"
