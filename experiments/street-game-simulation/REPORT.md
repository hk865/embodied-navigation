# 街道样板复现与验收

2026-12-27 · `exp/street-game-simulation` · [选型、许可和接口](ARCHITECTURE.md) · [剧本契约](../../configs/simulation/street/README.md)

## 在本机复跑

从本实验工作树根目录执行。本机已备好发行包与客户端。使用系统 Python 3.12，预先安装 ROS 2 Jazzy、`rosbag2_storage_mcap`、`rosbag2_py`、`sensor_msgs`、`rosgraph_msgs`、NumPy、OpenCV、Pillow、Noto CJK 和 `jsonschema`。把 `ROS_SETUP` 设为本机 Jazzy 的 `setup.bash` 文件。若终端已加载 Jazzy，略过对应行。

```bash
source .env.local
export PROJECT_DATA_ROOT
source "$ROS_SETUP"
D="$PROJECT_DATA_ROOT/embodied-navigation"
A="$D/runtime_assets/street"
R="$D/runs/street-game-simulation"
findmnt -T "$D" && df -h "$D"
PYTHONPATH="src:$PYTHONPATH" python3 -B scripts/run_street_sample.py
```

- 可选 `--preview` 显示人类调试窗口。按 `q` 或终端 `Ctrl+C` 中止，正常结束自动关闭专用服务器。默认占用 24680–24682，冲突时改 `--port`。保持本地隔离，禁止向决策端开放仿真控制端口。
- `--episodes 2` 在同一引擎内新开两集，每集重新复制配置和载入世界。改动 `corner.json` 的起步时刻或速度在下一集生效。执行器拒绝规划版剧本。未实现任意运行中热替换地图。
- 每集在 `$R/<UTC时间>/` 冻结配置、工作树状态与实际蓝图。看 `manifest.json` 的状态、首末时戳、消息数和哈希。第一集的 `server.log` 记录进程，UE 自身日志见发行包 `CarlaUE4/Saved/Logs`。若出现黑屏、空云、跨帧、未交会、未移车或录包失败，先查日志、可用显存、出生点与 `private/actors.jsonl`，不得以进程启动代替验收。
- `private/monitor.mp4` 为同步彩色、俯视轨迹、深度和激光雷达面板，`private/rgb-*.png` 为未叠加的原生前视图。仅将 `bag/` 挂载给传感器回放。用 `ros2 bag info "$R/<运行编号>/bag"` 核对，必要时在隔离域执行 `ros2 bag play "$R/<运行编号>/bag"`。包内已有 `/clock`，不要另发时钟。

## 在新数据卷准备发行包

[CARLA 官方发行页](https://github.com/carla-simulator/carla/releases/tag/0.9.16) 的 Ubuntu 主包 8,346,095,504 字节，约 7.77 GiB，本机解压约 18.9 GiB。建议新装至少留出 32 GiB。Python 客户端取 [PyPI 0.9.16](https://pypi.org/project/carla/0.9.16/)，约 33 MiB。无需附加地图。以下仅在核对数据卷且目标目录为空的新部署执行，保留已有安装。

```bash
set -e
mkdir -p "$A"
cd "$A"
curl -fL --retry 4 -C - -o CARLA_0.9.16.tar.gz https://downloads.carlasim.com/Linux/CARLA_0.9.16.tar.gz
echo '09e3ebb28df17962f0c997e66f4b914ad5ea6f1d6a6dbbf13c9f87eb38346d57  CARLA_0.9.16.tar.gz' | sha256sum -c -
mkdir carla
tar --no-same-owner -xzf CARLA_0.9.16.tar.gz -C carla
wheel=carla-0.9.16-cp312-cp312-manylinux_2_31_x86_64.whl
curl -fL --retry 4 -o "$wheel" "https://files.pythonhosted.org/packages/a4/37/c43a7c9d0dc8bd8d0791116998a49c178ab4906a0430150b21372306e520/$wheel"
echo "c323a7b1f8ad3ac81cfac79f5d96c9cac8afa6d0a768fa2fffa46bb336945c4f  $wheel" | sha256sum -c -
python3 -m zipfile -e "$wheel" client
cd -
```

发行包哈希是本机首次完整下载的复现指纹，客户端哈希来自 PyPI。控制台和进程日志保留在卷内。CARLA 团队提供街区、车辆与人物，具体许可见架构文档。

## 传感器回放边界

| 话题 | ROS 2 类型和实际约定 |
| --- | --- |
| `/clock` | `rosgraph_msgs/Clock`，场景仿真秒转整数纳秒，同帧写入时间与消息采样时间相同 |
| `/street/rgb`、`/street/depth` | `sensor_msgs/Image`，BGRA 转 rgb8，原始深度按 24 位编码解码为米制 32FC1。保留 0 和 1000 米端点，深度中位数排除端点 |
| `/street/camera_info` | `sensor_msgs/CameraInfo`，两相机共心同轴、共分辨率，水平视场计算焦距，光学系 `street_camera_optical` 右下前 |
| `/street/lidar` | `sensor_msgs/PointCloud2`，32 线射线雷达，局部 `street_rig` 前左上，仅 `x,y,z,intensity` 四列 |
| `/street/imu` | `sensor_msgs/Imu`，与雷达共心，加速度 `(x,-y,z)`、角速度 `(-x,y,-z)`，姿态未知，禁用绝对航向 |

[官方传感器定义](https://carla.readthedocs.io/en/latest/ref_sensors/) · [ROS 桥惯导转换](https://github.com/carla-simulator/ros-bridge/blob/master/carla_ros_bridge/src/carla_ros_bridge/imu.py)。传感器架沿步道运动，不具备腿部振动、足端碰撞或关节状态。相机光轴与架前向相同，架系到光学系为 `(x,y,z) → (-y,-z,x)`，零平移。单步云不含原生束时，不能直接冒充 DynaNav 的认证扫描。
