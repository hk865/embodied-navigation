#!/usr/bin/env bash
# 使用真实维护库和同批构建选项，生成串行回放器。输出限数据卷内的独立目录。
set -eo pipefail
source experiments/livo-value-evidence/env.sh
run=$(realpath "${1:?指定采集运行目录}")
base="$data/runs/livo-surface-retirement/20261217-history/base"
here=experiments/livo-isaac-walk/motion
core=src/embodied_navigation/localization_mapping/_cpp/livo_experiment
lib="$base/frozen/maintenance"
[[ "$run" == "$data"/runs/* ]] || exit 1
source "$base/install/local_setup.bash"
build="$run/frontend"
bin="$build/fast_livo2_ros/lib/fast_livo2_ros"
case "$2" in
--build)
    mkdir -p "$bin"
    (cd "$base/sources" && sha256sum --check --quiet "$lib/sources.sha256")
    cmp "$core/surface_retirement.hpp" "$base/sources/third_party/fast_livo2/fast_livo2_core/include/fast_livo2_core/core/surface_retirement.hpp"
    sed -n '/while (mapper.sync_packages/,/const double ms =/p; /times << int(mapper.LidarMeasures/,+1p' "$core/joint_replay.cpp" > "$build/replay_step.inc"
    echo '        }' >> "$build/replay_step.inc"
    sed -n '/^    mapper.stop_ingress/,/^}/ { /^}/!p; }' "$core/joint_replay.cpp" > "$build/replay_end.inc"
    flags="$base/build/fast_livo2_core/CMakeFiles/fast_livo2_core.dir/flags.make"
    links="$base/build/fast_livo2_ros/CMakeFiles/fastlivo_mapping.dir/link.txt"
    make --no-print-directory -f - flags="$flags" links="$links" build="$build" here="$here" bin="$bin" <<'MAKE' > "$build/compile.log" 2>&1
include $(flags)
all:
	$(CXX) $(CXX_INCLUDES) $(CXX_DEFINES) $(CXX_FLAGS) -I$(build) $(here)/replay.cpp -o $(bin)/fastlivo_mapping $$(sed 's/^.*-o fastlivo_mapping //' $(links))
MAKE
    ;;
*)
    export ROS_DOMAIN_ID=178
    shift
    taskset -c 3 /usr/bin/python3 -B "$here/replay.py" "$run" "$base" "$@"
    ;;
esac
