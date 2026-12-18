#!/usr/bin/env bash
# 在已构建的同一份仓外源代码上，仅改失配后的邻格查询。
set -e
run="$(realpath "$1")"
root="$(git rev-parse --show-toplevel)"
pkg=third_party/fast_livo2
v="$pkg/fast_livo2_core"
export TMPDIR="$run/tmp"
cmp "$v/src/voxel_map.cpp" "$run/source/$v/src/voxel_map.cpp"
(cd "$run/source" && git apply "$root/$pkg/patches/metric-neighbor.patch")
for arm in C BC; do
    mkdir "$run/$arm"
    from="$root/$v/src/vio.cpp"
    if [[ "$arm" == BC ]]; then from="$run/B/vio.cpp"; fi
    cp "$from" "$run/source/$v/src/vio.cpp"
    cmake --build "$run/build/fast_livo2_core" --target fast_livo2_core -j2 > "$run/$arm/build.log" 2>&1
    cp "$run/build/fast_livo2_core/libfast_livo2_core.so" "$run/$arm/"
done
sha256sum "$run"/{C,BC}/libfast_livo2_core.so
