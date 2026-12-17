#!/usr/bin/env bash
# 同一可执行程序、CPU 与相机参数，传入指定的动态链接库。
set -eo pipefail
base=experiments/livo-value-evidence
source "$base/env.sh"
build=$1
library=$2
out=$3
seq=$4
seconds=$5
domain=$6
cpus=$7
shift 7
[[ "$(realpath -m "$out")" == "$data"/runs/* ]] || exit 1
export ROS_DOMAIN_ID=$domain
source "$build/install/local_setup.bash"
template="$data/runs/livo-joint-frontend/20261216-closed-loop/matrix/$seq/00O"
bag="$data/cache/slam_baselines/M3DGR_${seq}/sensors_livo_10hz_mcap"
if [[ "$seq" == Corridor02 ]]; then
    bag="$data/runs/livo-replay-evidence/20261216-sensors/M3DGR_Corridor02/sensors_livo_10hz_mcap"
elif [[ "$seq" == Hilti_Exp18 ]]; then
    bag="$data/runs/livo-replay-evidence/20261216-sensors/Hilti_Exp18/sensors_livo_10hz_mcap"
fi
test -d "$bag"
taskset -c "$cpus" /usr/bin/python3 -B "$base/launch.py" --install "$build/install" --library "$library" \
    --bag "$bag" --template "$template" --output "$out" --arm ref --seconds "$seconds" "$@"
