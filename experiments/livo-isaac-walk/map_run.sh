#!/usr/bin/env bash
# 复用上一轮真实树和编译选项，逐扫适配器与小表只落在当前 run 的 map 目录。
set -eo pipefail
source experiments/livo-value-evidence/env.sh
run=$(realpath "${1:?指定本轮 run 目录}")
base=$(realpath "${2:?指定已冻结的清退构建目录}")
shift 2
[[ "$run" == "$data"/runs/* && "$base" == "$data"/runs/* ]] || exit 1
here=experiments/livo-isaac-walk
src=src/embodied_navigation/localization_mapping/_cpp/livo_experiment
out="$run/map"
lib="$base/frozen/maintenance"
core=third_party/fast_livo2/fast_livo2_core
if [[ -f "$out/manifest.json" ]]; then
    echo "已归档，请指定新的 run" >&2
    exit 1
fi
mkdir -p "$out"
(cd "$base/sources" && sha256sum --check --quiet "$lib/sources.sha256")
for h in surface_retirement.hpp revisit_votes.hpp; do
    cmp "$src/$h" "$base/sources/$core/include/fast_livo2_core/core/$h"
done
export LD_LIBRARY_PATH="$lib:$LD_LIBRARY_PATH"
# 原快照提取器在匿名空间，取同一份代码，避免写第二套叶面格式。
sed -n '/^using Plane = /,/^}/p' "$src/joint_replay.cpp" > "$out/map_collect.inc"
entry="$here/map_tree.cpp"
if [[ "${1:-}" == --build && -n "${2:-}" ]]; then entry="$2"; fi
make -s --no-print-directory -f - flags="$base/build/fast_livo2_core/CMakeFiles/fast_livo2_core.dir/flags.make" \
    lib="$lib" out="$out" src="$src" entry="$entry" <<'MAKE'
include $(flags)
all:
	$(CXX) $(CXX_INCLUDES) $(CXX_DEFINES) $(CXX_FLAGS) -I$(out) -I$(src) $(entry) \
	    $(src)/render_leaves.cpp -L$(lib) -lfast_livo2_core -o $(out)/map_tree
MAKE
if [[ "${1:-}" == --build ]]; then exit 0; fi
python3 -B "$here/map_test.py" "$out"
if [[ "${1:-}" == --test ]]; then exit 0; fi
python3 -B "$here/map_score.py" "$run" "$base" "$@"
