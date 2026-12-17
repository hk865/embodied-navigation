#!/usr/bin/env bash
# 复用冻结库、编译参数、串行三路回调和真实快照提取器。只在帧间增加实验调用。
set -eo pipefail
source experiments/livo-value-evidence/env.sh
run="$data/runs/livo-backend-map-feedback/${1:?指定独立运行编号}"
here=experiments/livo-backend-map-feedback
src=src/embodied_navigation/localization_mapping/_cpp/livo_experiment
motion=experiments/livo-isaac-walk/motion
base="$data/runs/livo-surface-retirement/20261217-history/base"
findmnt -T "$data"
df -h "$data"
test "$(df -B1 --output=avail "$data" | tail -1)" -ge 107374182400
[[ "$1" =~ ^[a-z0-9-]+$ ]] || exit 1
mkdir -p "$data/runs/livo-backend-map-feedback"
mkdir "$run"
build="$run/frontend"
mkdir "$build"
export TMPDIR="$build"
sed -n '/^using Vec = /,/^void save_map/{ /^void save_map/!p; }; /^void save_map/,/^}/p' "$src/joint_replay.cpp" > "$build/snapshot.inc"
# 复用上游脚本的编译环境、校验和回放时钟。在编译前插入独立调用。
{
    sed '/^    flags=/,$d' "$motion/replay.sh"
    cat <<'INSERT'
    sed -i -e '/mapper.stateEstimationAndMapping()/i\            const auto predicted = mapper._state;' \
           -e '/const double ms =/a\            session.after(mapper,predicted);' "$build/replay_step.inc"
    sed -e '1i\#include "feedback.hpp"' -e '/mapper.start_ingress()/i\    feedback::Session session;' \
        "$here/replay.cpp" > "$build/instrumented.cpp"
INSERT
    sed -n '/^    flags=/,$p' "$motion/replay.sh" | sed 's|$(here)/replay.cpp|-Iexperiments/livo-backend-map-feedback -Isrc/embodied_navigation/localization_mapping/_cpp/livo_experiment $(build)/instrumented.cpp|'
} > "$build/compile.sh"
taskset -c 3 bash "$build/compile.sh" "$run" --build
taskset -c 3 g++ -O3 -std=c++17 -fPIC -shared "$src/render_leaves.cpp" -o "$build/render.so"
if [[ "${2:-}" == --build ]]; then exit 0; fi
source "$base/install/local_setup.bash"
export ROS_DOMAIN_ID=178
taskset -c 3 /usr/bin/python3 -B "$here/run.py" "$run" "$base"
