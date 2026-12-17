#!/usr/bin/env bash
# 读取本检出数据根，隔离回放节点，不允许数据写回系统盘。
source .env.local
export PROJECT_DATA_ROOT
data="$PROJECT_DATA_ROOT/embodied-navigation"
test -d "$data/runs" && test "$(findmnt -n -o TARGET -T "$data")" != / && test "$(findmnt -n -o TARGET -T "$data")" != /home || return 1
test "$(df -B1 --output=avail "$data" | tail -1)" -ge 85899345920 || return 1
source /opt/ros/jazzy/setup.bash
dep="$data/build_cache/native_validation_20261108T124116Z/project/install/ros"
dyn="$data/build_cache/dynanav_complete_scan_20261110T231145Z/install/ros"
export CMAKE_PREFIX_PATH="$dep:$dyn:$CMAKE_PREFIX_PATH" AMENT_PREFIX_PATH="$dep:$dyn:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="$dep/lib:$dyn/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="$dep/lib/python3.12/site-packages:$dyn/lib/python3.12/site-packages:$PYTHONPATH"
export FASTLIVO_DISABLE_STATE_LOG=1 FASTLIVO_REPLAY_RELIABLE=1 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
