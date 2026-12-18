#!/usr/bin/env bash
# 只允许向数据卷新建的目录复制并打补丁。父库只读。
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
base=$(realpath "${1:?需要 channel 父快照目录}")
bundle=$(realpath -m "${2:?需要新构建目录}")
jobs=${3:-4}
mode=${4:-velocity}
case "$mode" in velocity|coupled) ;; *) exit 2 ;; esac
pkg=third_party/fast_livo2
core=$pkg/fast_livo2_core
src=src/embodied_navigation/localization_mapping/_cpp/livo_weak_motion
patch="$PWD/$pkg/patches/weak-motion.patch"
stage="$bundle/sources"
frozen="$bundle/frozen/adjacent"
parent="$base/frozen/channels/sources.sha256"
(cd "$base/sources" && sha256sum --quiet -c "$parent")
mkdir "$bundle"
mkdir -p "$frozen" "$bundle/tmp"
export TMPDIR="$bundle/tmp"
cp -a "$base/sources" "$stage"
cp "$parent" "$bundle/parent.sha256"
cp "$src/bearing.hpp" "$stage/$core/include/fast_livo2_core/core/"
cp "$src"/*.cpp "$stage/$core/src/"
cp "$patch" "$frozen/"
(cd "$stage" && git apply "$patch")
if [[ "$mode" == coupled ]]; then
    second="$PWD/$pkg/patches/adjacent-step.patch"
    cp "$second" "$frozen/"
    (cd "$stage" && git apply "$second")
fi
(cd "$stage" && find "$pkg" -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) > "$frozen/sources.sha256"
MAKEFLAGS="-j$jobs" CMAKE_BUILD_PARALLEL_LEVEL="$jobs" colcon --log-base "$bundle/log" build \
    --base-paths "$stage/$core" "$stage/$pkg/fast_livo2_ros" --build-base "$bundle/build" \
    --install-base "$bundle/install" --parallel-workers 2 \
    --cmake-args "-DPython3_EXECUTABLE=$(command -v python3)" -DBUILD_TESTING=OFF > "$bundle/build.log" 2>&1
cp "$bundle/build/fast_livo2_core/libfast_livo2_core.so" "$frozen/"
sha256sum "$frozen/libfast_livo2_core.so"
