#!/usr/bin/env bash
# 使用本地 ROS 及已安装的传感器消息。构建、回放和评分可分别运行。
set -e
cd "$(git rev-parse --show-toplevel)"
source .env.local
data="$PROJECT_DATA_ROOT/embodied-navigation"
run="$(realpath -m "$1")"
ex=experiments/livo-baseline-fidelity
dep="${3:-$data/build_cache/native_validation_20261108T124116Z/project/install/ros}"
dyn="${4:-$data/build_cache/dynanav_complete_scan_20261110T231145Z/install/ros}"
mkdir -p "$run"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 OMP_WAIT_POLICY=PASSIVE

if [[ $2 == depth ]]; then
    for k in 03 01; do
        python3 -B "$ex/depth.py" "$PROJECT_DATA_ROOT/SLAM/M3DGR/Dynamic$k.bag" "$run/depth$k.npz"
    done
    exit
fi
function evaluate_livo() {
    local k=$1 label=$2; shift 2
    taskset -c 1 env PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python3 -B "$ex/score.py" "$run" "$data/cache/slam_baselines/M3DGR_Dynamic$k/gt.tum" "$@" --depth "$run/depth$k.npz" > "$run/$label.json"
}
if [[ $2 == score ]]; then
    evaluate_livo 03 variants fullA fullN fullP fullB
    evaluate_livo 03 geometry fullA fullB fullC fullBC repeatA repeatB
    evaluate_livo 01 indoor indoorA indoorB
    exit
fi

export CMAKE_PREFIX_PATH="$dep:$dyn:$CMAKE_PREFIX_PATH"
export AMENT_PREFIX_PATH="$dep:$dyn:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="$dep/lib:$dyn/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="$dep/lib/python3.12/site-packages:$dyn/lib/python3.12/site-packages:$PYTHONPATH"
if [[ $2 == build ]]; then
    taskset -c 0-7 bash "$ex/build.sh" "$run"
    taskset -c 0,4 bash "$ex/geometry.sh" "$run"
    exit
fi
source "$run/install/local_setup.bash"
export FASTLIVO_REPLAY_RELIABLE=1 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST FASTLIVO_DISABLE_STATE_LOG=1
bag="$data/cache/slam_baselines/M3DGR_Dynamic03/sensors_livo_10hz_mcap"
template="$data/runs/unified-map-live-frontend/m3dgr_d03/baseline_fast_livo2_livo"
export FASTRTPS_DEFAULT_PROFILES_FILE="$template/transport.xml"
function play_reference() {
    local arm="$1" label="$2" cpu="$3" domain="$4" duration="$5" speed="$6"
    local env_dir="$run/env-$label"
    mkdir -p "$env_dir"
    taskset -c "$cpu" env ROS_DOMAIN_ID="$domain" TMPDIR="$env_dir" ROS_HOME="$env_dir" ROS_LOG_DIR="$env_dir/log" LD_LIBRARY_PATH="$run/$arm:$LD_LIBRARY_PATH" python3 -B "$ex/replay.py" --root "$run" --bag "$bag" --template "$template" --arm "$arm" --label "$label" --seconds "$duration" --rate "$speed" "${@:7}" > "$run/$label.log" 2>&1 || { tail -12 "$run/$label.log"; tail -7 "$run/$label/frontend.log"; return 1; }
    tail -c 580 "$run/$label.log"
}
case "$2" in
  pilot)
    play_reference A pilotA 0-3 121 12 0.8 & pilot_a=$!
    play_reference B pilotB 4-7 122 12 0.8 & pilot_b=$!
    wait "$pilot_a"
    wait "$pilot_b" ;;
  variants)
    play_reference A fullA 0-3 123 0 0.9 & pa=$!
    play_reference B fullB 4-7 124 0 0.9 & pb=$!
    wait "$pa"; wait "$pb"
    play_reference N fullN 0-3 125 0 0.9 & pn=$!
    play_reference P fullP 4-7 126 0 0.9 & pp=$!
    wait "$pn"; wait "$pp" ;;
  indoor)
    bag="$data/cache/slam_baselines/M3DGR_Dynamic01/sensors_livo_10hz_mcap"; template="$data/runs/unified-map-live-frontend/m3dgr_d01/baseline_fast_livo2_livo"; export FASTRTPS_DEFAULT_PROFILES_FILE="$template/transport.xml";
    play_reference A indoorA 12-15 127 0 0.9
    play_reference B indoorB 12-15 128 0 0.9 ;;
  geometry)
    play_reference C fullC 16-19 129 0 0.9 & c=$!
    play_reference BC fullBC 0-3 130 0 0.9 & bc=$!
    play_reference A repeatA 4-7 123 0 0.9 & repeat_a=$!
    play_reference B repeatB 12-15 124 0 0.9 & repeat_b=$!
    wait "$c"
    wait "$bc"
    wait "$repeat_a"
    wait "$repeat_b" ;;
  control)
    play_reference A controlA 16-19 121 60 0.9 --lio
    play_reference B controlB 16-19 122 60 0.9 --lio
    cmp "$run/controlA/aft_mapped_to_init.tum" "$run/controlB/aft_mapped_to_init.tum" ;;
  *) echo "build | depth | pilot | variants | indoor | geometry | control | score" >&2; exit 2 ;;
esac
