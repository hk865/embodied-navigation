#!/usr/bin/env bash
# 在独立控制源目录逐层应用平面质量和相关性补丁。
set -eo pipefail
source experiments/livo-value-evidence/env.sh
b=$(realpath "$1")
[[ "$b" == "$data"/runs/* ]] || exit 1
f=third_party/fast_livo2/fast_livo2_core
x=src/embodied_navigation/localization_mapping/_cpp/livo_experiment
test -f "$b/frozen/control/libfast_livo2_core.so"
(cd "$b/sources" && sha256sum --check --quiet "$b/frozen/control/sources.sha256")
cp "$x"/plane_{bins,balance,quality,correlation,correlation_log}.hpp "$b/sources/$f/include/fast_livo2_core/core/"
for name in plane-quality plane-correlation; do
    patch_file="$PWD/third_party/fast_livo2/patches/$name.patch"
    (cd "$b/sources" && git apply "$patch_file")
done
cmake --build "$b/build/fast_livo2_core" --target fast_livo2_core -j4
mkdir "$b/frozen/correlation"
cp "$b/build/fast_livo2_core/libfast_livo2_core.so" "$b/frozen/correlation/"
(cd "$b/sources" && sha256sum "$f"/src/*.cpp "$f"/include/fast_livo2_core/core/*.{hpp,h} "$f/CMakeLists.txt") > "$b/frozen/correlation/sources.sha256"
