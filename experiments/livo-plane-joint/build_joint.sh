#!/usr/bin/env bash
# 只摘取分支中通过核验的原子算子，在另一套控制构建上叠加。
set -eo pipefail
source experiments/livo-value-evidence/env.sh
b=$(realpath "$1")
[[ "$b" == "$data"/runs/* ]] || exit 1
f=third_party/fast_livo2/fast_livo2_core
x=src/embodied_navigation/localization_mapping/_cpp/livo_experiment
(cd "$b/sources" && sha256sum --check --quiet "$b/frozen/control/sources.sha256")
cp "$x"/plane_{quality,bins,balance,influence,correlation,correlation_log}.hpp "$b/sources/$f/include/fast_livo2_core/core/"
for patch in plane-quality plane-influence plane-joint; do
    file="$PWD/third_party/fast_livo2/patches/$patch.patch"
    (cd "$b/sources" && git apply "$file")
done
cmake --build "$b/build/fast_livo2_core" --target fast_livo2_core -j4
mkdir "$b/frozen/joint"
cp "$b/build/fast_livo2_core/libfast_livo2_core.so" "$b/frozen/joint/"
(cd "$b/sources" && sha256sum "$f"/src/*.cpp "$f"/include/fast_livo2_core/core/*.{hpp,h}) > "$b/frozen/joint/sources.sha256"
