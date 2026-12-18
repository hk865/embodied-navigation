#!/usr/bin/env bash
# 在独立构建目录内复用共同目标文件，冻结各组实际加载的动态库。
set -e
run="$(realpath "$1")"
pkg=third_party/fast_livo2
v="$pkg/fast_livo2_core"
root="$(git rev-parse --show-toplevel)"
cd "$root"
export TMPDIR="$run/tmp"
mkdir -p "$TMPDIR" "$run/source/third_party"
if [[ ! -f "$run/install/fast_livo2_core/lib/libfast_livo2_core.so" ]]; then
    cp -a "$pkg" "$run/source/third_party"
    env MAKEFLAGS=-j4 CMAKE_BUILD_PARALLEL_LEVEL=4 colcon --log-base "$run/log" build --base-paths "$run/source/$v" "$run/source/$pkg/fast_livo2_ros" --build-base "$run/build" --install-base "$run/install" --parallel-workers 2 --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3 -DBUILD_TESTING=OFF >"$run/build.log" 2>&1 || { tail -35 "$run/build.log"; exit 1; }; tail -10 "$run/build.log"
fi
cmp "$v/src/vio.cpp" "$run/source/$v/src/vio.cpp"
mkdir "$run/A"
cp "$run/install/fast_livo2_core/lib/libfast_livo2_core.so" "$run/A/"
for arm in B N P; do
    mkdir "$run/$arm"
    cp "$v/src/vio.cpp" "$run/source/$v/src/"
    (
        cd "$run/source"
        git apply "$root/$pkg/patches/reference-refresh.patch"
        case "$arm" in
            N) git apply "$root/$pkg/patches/reference-normal-only.patch" ;;
            P) git apply "$root/$pkg/patches/reference-view-only.patch" ;;
        esac
    )
    cmake --build "$run/build/fast_livo2_core" --target fast_livo2_core -j2 > "$run/$arm/build.log" 2>&1
    cp "$run/build/fast_livo2_core/libfast_livo2_core.so" "$run/$arm/"
    cp "$run/source/$v/src/vio.cpp" "$run/$arm/"
done
sha256sum "$run"/*/libfast_livo2_core.so
