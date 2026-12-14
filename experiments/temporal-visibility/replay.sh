#!/usr/bin/env bash
# 只回放传感器和前端，不启动控制器、后端或其他回放。
set -eo pipefail
set -m
install=$(realpath "${1:?需要传入 colcon 安装目录}")
input=$(realpath "${2:?需要传入传感器包目录}")
output=$(realpath -m "${3:?需要传入新建的结果目录}")
export ROS_DOMAIN_ID="${4:?需要指定空闲 ROS 域}"
rate=${5:-0.8}
# 可选参数只给独立实验叠加 ROS 参数，并录下其输出话题。
overlay=()
topics=()
if [[ $# -ge 6 ]]; then
  overlay=(--params-file overlay.yaml)
  topics=("${@:7}")
fi
config=$(cd "$(dirname "$0")" && pwd)
mkdir "$output"
if [[ $# -ge 6 ]]; then cp "$6" "$output/overlay.yaml"; fi
cp "$config"/{frontend,camera}.yaml "$output"
cd "$output"
export ROS_LOG_DIR="$output/ros_logs" TMPDIR="$output" FASTLIVO_REPLAY_RELIABLE=1
source "$install/setup.bash"
node="$install/live_frontend_ros/lib/live_frontend_ros/live_frontend_mapping"
cleanup(){
  for pid in "${player:-}" "${frontend:-}" "${record:-}" "${blackboard:-}"; do
    if [[ -n "$pid" ]]; then
      kill -INT "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT
trap 'exit 130' INT TERM
"$(ros2 pkg prefix demo_nodes_cpp)/lib/demo_nodes_cpp/parameter_blackboard" --ros-args --params-file camera.yaml -r __node:=parameter_blackboard > blackboard.log 2>&1 &
blackboard=$!
ros2 bag record --disable-keyboard-controls -s mcap -o output --topics /cloud_registered_full /aft_mapped_to_init /post_vio_odometry /dynanav/slam/confirmed_cloud /dynanav/slam/window_dynamic /dynanav/slam/verified_surfaces "${topics[@]}" >record.log 2>&1 &
record=$!
sleep 2
"$node" --ros-args --params-file frontend.yaml "${overlay[@]}" > frontend.log 2>&1 &
frontend=$!
sleep 3
kill -0 "$frontend" "$record" "$blackboard"
ros2 bag play "$input" --delay 2 --rate "$rate" > play.log 2>&1 &
player=$!
wait "$player"
player=
sleep 3
kill -INT "$frontend"
wait "$frontend"
frontend=
kill -INT "$record"
wait "$record"
record=
test -s output/metadata.yaml
