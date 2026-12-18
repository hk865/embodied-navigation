# 从本树读取数据挂载和 ROS 依赖。在新终端中加载，随后再启用严格模式。
source /opt/ros/jazzy/setup.bash
source .env.local
data="$PROJECT_DATA_ROOT/embodied-navigation"
dep="$data/build_cache/native_validation_20261108T124116Z/project/install/ros"
dyn="$data/build_cache/dynanav_complete_scan_20261110T231145Z/install/ros"
export CMAKE_PREFIX_PATH="$dep:$dyn:$CMAKE_PREFIX_PATH"
export AMENT_PREFIX_PATH="$dep:$dyn:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="$dep/lib:$dyn/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="$dep/lib/python3.12/site-packages:$dyn/lib/python3.12/site-packages:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
