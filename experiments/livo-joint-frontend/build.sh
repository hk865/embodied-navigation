#!/usr/bin/env bash
# 在数据卷内的空目录重建所有库。先加载 ROS、vikit 和 Livox 开发前缀。
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
root=$PWD
out=$(realpath -m "${1:?需要数据卷构建目录}")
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
MAKEFLAGS="-j$jobs" CMAKE_BUILD_PARALLEL_LEVEL="$jobs" colcon --log-base "$out/log" build \
    --base-paths "$stage/$core" "$stage/$pkg/fast_livo2_ros" --build-base "$out/build" \
    --install-base "$out/install" --parallel-workers 2 \
    --cmake-args "-DPython3_EXECUTABLE=$(command -v python3)" -DBUILD_TESTING=OFF > "$out/build.log" 2>&1
freeze_library control
use_module revisit_gate
use_module joint_frontend
apply_overlay weak-patch
apply_overlay joint-frontend
freeze_library main
cp "$stage/$core/src/vio.cpp" "$out/frozen/main/vio.cpp"

for variant in raw bounds; do
    cp "$core/src/vio.cpp" "$stage/$core/src/"
    if [[ "$variant" == bounds ]]; then apply_overlay visual-bounds; fi
    # 与共享声明保持相同参数列表。原算法不读取附加的测量探测标记。
    sed -i 's/void VIOManager::updateState(cv::Mat img, int level) {/void VIOManager::updateState(cv::Mat img, int level, bool) {/' "$stage/$core/src/vio.cpp"
    freeze_library "$variant"
done
cp "$out/frozen/main/vio.cpp" "$stage/$core/src/vio.cpp"
use_module foreground_expansion
apply_overlay marginal-patch
apply_overlay expanded-gate
freeze_library extra
use_module retirement
apply_overlay retire-leaves
freeze_library sweep
apply_overlay replay-cache
freeze_library cache
apply_overlay reuse-associations
freeze_library reuse
if [[ "${3:-}" == reuse ]]; then exit 0; fi
g++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC "$src/render_leaves.cpp" -o "$out/render.so"
g++ -std=c++17 -O2 -Wall -Wextra $(pkg-config --cflags eigen3) \
    -I"$src" experiments/livo-joint-frontend/verify_retirement.cpp -o "$out/verify_retirement"
"$out/verify_retirement"
PYTHONPATH=src python3 -B experiments/livo-joint-frontend/verify_render.py "$out/render.so"
use_module information_bound
apply_overlay photometric-bound
freeze_library likelihood
apply_overlay positive-depth
freeze_library positive
g++ -std=c++17 -O2 -Wall -Wextra $(pkg-config --cflags eigen3) -I"$src" \
    "$src/information_bound.cpp" experiments/livo-joint-frontend/verify_bound.cpp -o "$out/verify_bound"
"$out/verify_bound"
apply_overlay observable-patches
freeze_library activation
apply_overlay consistent-image
freeze_library consistent
apply_overlay patch-trace
freeze_library paired
