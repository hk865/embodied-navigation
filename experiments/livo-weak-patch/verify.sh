#!/usr/bin/env bash
# 在新的数据卷目录重建原版、独立越界修正、冻结实验及两个后续候选。
set -eo pipefail
cd "$(git rev-parse --show-toplevel)"
root="$PWD"
source .env.local
data="$PROJECT_DATA_ROOT/embodied-navigation"
findmnt -T "$data"
df -hT "$data"
out="$data/runs/livo-weak-patch"
run="$(realpath -m "$out/${1:?需要新运行编号}")"
[[ "$run" == "$out/"* && ! -e "$run" ]]
[[ "$ROS_DISTRO" == jazzy ]] || { echo "请先加载 ROS Jazzy 环境"; exit 1; }
ex=experiments/livo-weak-patch
pkg=third_party/fast_livo2
pc="$pkg/fast_livo2_core/src/vio.cpp"
dep="${2:-$data/build_cache/native_validation_20261108T124116Z/project/install/ros}"
dyn="${3:-$data/build_cache/dynanav_complete_scan_20261110T231145Z/install/ros}"
export CMAKE_PREFIX_PATH="$dep:$dyn:$CMAKE_PREFIX_PATH"
export AMENT_PREFIX_PATH="$dep:$dyn:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="$dep/lib:$dyn/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="$dep/lib/python3.12/site-packages:$dyn/lib/python3.12/site-packages:$PYTHONPATH"
export TMPDIR="$run/tmp" ROS_HOME="$run/ros" ROS_LOG_DIR="$run/ros/log"
export ROS_DOMAIN_ID=141 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
mkdir -p "$run"/{source/third_party,original,bounds,tmp,asan}
cp -a "$pkg" "$run/source/third_party/"
git rev-parse HEAD > "$run/head.txt"
sha256sum "$pkg/patches"/{weak-patch,marginal-patch,visual-bounds,defer-visual-allocation}.patch > "$run/input.sha256"

build_vision() {
    env MAKEFLAGS=-j1 CMAKE_BUILD_PARALLEL_LEVEL=1 colcon --log-base "$run/log" build \
        --base-paths "$run/source/$pkg/fast_livo2_core" "$run/source/$pkg/fast_livo2_ros" \
        --build-base "$run/build" --install-base "$run/install" --parallel-workers 1 \
        --cmake-args -DCMAKE_EXPORT_COMPILE_COMMANDS=ON "-DPython3_EXECUTABLE=$(command -v python3)" \
        -DBUILD_TESTING=OFF > "$run/build-$1.log" 2>&1
    echo "完成编译 $1"
}
native_case() {
    python3 -B "$ex/compile_case.py" "$run" "$@"
}
isolated_patch() {
    mkdir -p "$run/$1/$(dirname "$pc")"
    cp "$run/source/$pc" "$run/$1/$pc"
    (cd "$run/$1" && git apply "$root/$pkg/patches/$2.patch")
}

build_vision orig
library="$run/install/fast_livo2_core/lib/libfast_livo2_core.so"
cp "$library" "$run/original/"
native_case base
(cd "$run/source" && git apply "$root/$pkg/patches/visual-bounds.patch")
build_vision bounds
cp "$library" "$run/bounds/"
native_case neutral --library bounds
native_case bounds --library bounds
cmp "$run/tests/base.log" "$run/tests/bounds-neutral.log"

(cd "$run/source" && git apply -R "$root/$pkg/patches/visual-bounds.patch" &&
    git apply "$root/$pkg/patches/weak-patch.patch")
build_vision weak
for name in neutral mechanism stress bounds; do native_case "$name"; done
cmp "$run/tests/base.log" "$run/tests/neutral.log"
cmp "$run/tests/bounds-bounds.log" "$run/tests/bounds.log"

# 独立验证可选 M，旧的三套数值测试输出需完全不变。
isolated_patch marginal marginal-patch
python3 -B "$ex/check_memory.py" "$run" "$run/marginal-lib" "$run/marginal/$pc"
native_case stress --library marginal-lib
native_case marginal --library marginal-lib
python3 -B "$ex/summarize.py" "$run/tests/marginal-lib-marginal.log" > "$run/summary.json"

# 父版和冻结版的同一段泄漏均须可复现，独立修补后再用插桩代码全量检查。
for m in base neutral; do
    lib="$run/original"
    if [[ "$m" == neutral ]]; then lib="$run/install/fast_livo2_core/lib"; fi
    result=0
    LD_LIBRARY_PATH="$lib:$LD_LIBRARY_PATH" LD_PRELOAD="$(g++ -print-file-name=libasan.so)" \
        "$run/tests/$m.out" > "$run/asan/$m-upstream.log" 2>&1 || result=$?
    [[ $result == 1 ]]
    grep -F 'VIOManager::updateVisualMapPoints' "$run/asan/$m-upstream.log"
    grep -F '20480 byte(s) leaked in 80 allocation(s)' "$run/asan/$m-upstream.log"
done
isolated_patch retention defer-visual-allocation
python3 -B "$ex/check_memory.py" "$run" "$run/memory-normal" "$run/retention/$pc"
python3 -B "$ex/check_memory.py" "$run" "$run/memory-asan" "$run/retention/$pc" --asan
sha256sum -c "$run/input.sha256"
echo PASS > "$run/status.txt"
