#!/usr/bin/env bash
# 用原发布订阅路径验证同一个串行结果，不改那次冻结的参数。
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
bundle=$(realpath "${1:?需要含 install 和 frozen 的构建目录}")
library=${2:?需要已构建库的名称}
sensors=$(realpath "${3:?需要 MCAP 目录}")
input=$(realpath "${4:?需要成功的串行结果目录}")
cpus=${5:?需要同核 CPU 列表}
domain=${6:?需要独占的 ROS 域}
rate=${7:?需要发布倍率}
label=${8:?需要构建目录内新组名、序列、算法相对路径}
work="$bundle/env-$label"
mkdir -p "$work"
set +u
source "$bundle/install/local_setup.bash"
set -u
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID="$domain"
export FASTLIVO_DISABLE_STATE_LOG=1 FASTLIVO_REPLAY_RELIABLE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
export TMPDIR="$work" ROS_HOME="$work" ROS_LOG_DIR="$work/log"
export LD_LIBRARY_PATH="$bundle/frozen/$library:${LD_LIBRARY_PATH:-}"
export FASTRTPS_DEFAULT_PROFILES_FILE="$input/transport.xml"
taskset -c "$cpus" python3 -B experiments/livo-joint-frontend/ros_replay.py \
    --root "$bundle" --library "$library" --bag "$sensors" --template "$input" \
    --rate "$rate" --label "$label" --seconds "${9:-0}"
