#!/usr/bin/env bash
# 只给数据盘中的隔离构建副本应用补丁，基线库保留。
set -euo pipefail
out=$(realpath "${1:?控制构建目录}")
root=$(git rev-parse --show-toplevel)
cd "$root"
pkg=third_party/fast_livo2
f=$pkg/fast_livo2_core
src=src/embodied_navigation/localization_mapping/_cpp/livo_experiment
dst=$out/sources/$f/include/fast_livo2_core/core
test -f "$out/frozen/control/libfast_livo2_core.so"
[[ "$out" == "$PROJECT_DATA_ROOT"/embodied-navigation/runs/* ]] || exit 1
cp "$src"/{origin_trace,value_trace,visual_trace}.hpp "$dst/"
for patch in evidence visual-trace origin-trace; do
    (cd "$out/sources"; git apply "$root/$pkg/patches/$patch.patch")
done
cmake --build "$out/build/fast_livo2_core" --target fast_livo2_core -j"${2:-4}"
mkdir "$out/frozen/instrument"
cp "$out/build/fast_livo2_core/libfast_livo2_core.so" "$out/frozen/instrument/"
(cd "$out/sources"; sha256sum "$f"/src/*.cpp "$f"/include/fast_livo2_core/core/*.{hpp,h}) > "$out/frozen/instrument/sources.sha256"
