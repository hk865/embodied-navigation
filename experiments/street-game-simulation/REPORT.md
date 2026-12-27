# 街道样板复现与验收

2026-12-27 · `exp/street-game-simulation` · [选型、许可和接口](ARCHITECTURE.md) · [剧本契约](../../configs/simulation/street/README.md)

## 街角实测

代码 `7dc136e`，工作树干净。本机实启 CARLA 0.9.16，使用发行包原生 `Town10HD_Opt`，未加载额外地图。数据目录均相对 `R=$PROJECT_DATA_ROOT/embodied-navigation/runs/street-game-simulation`。两集均由下文入口加 `--episodes 2` 产生，固定种子 42，每集重载世界，预热 60 帧。专用引擎在录完后已退出。

| 用途 | 运行目录 | 核验入口 |
| --- | --- | --- |
| 选景 | `carla-scout-20261227T064620Z` | 从路网筛出 21 段，实拍其中 20 个视角，选 `road-19-5.png` 对应的步道与路口，保留路牌和橱窗。未评分 OCR |
| 推荐回放 | `20261227T065522.813325Z` | `manifest.json`、`bindings.json`、`config/`、`bag/bag_0.mcap`、`private/actors.jsonl` |
| 同种子复跑 | `20261227T065547.671142Z` | 同上，服务器日志共用首集的 `server.log` |
| 逐帧对照 | `repeat-7dc136e-20261227T065612Z` | `values.json`、`depth.json`、`steps.json` 及同名脚本。轨迹、脚骨与加速度峰值见 `manifest.json` |
| ROS 2 播放 | `ros-replay-7dc136e-20261227T065802Z` | `subscriber.py`、`play.log`、`manifest.json`。本机独立域 186，实际播放首集，六路订阅各收 120 条，所有时间戳序列相同 |

首集 `private/monitor-080.png` 为 4.00 秒的四画面，`private/rgb-080.png` 为原始前视。`private/corner.mp4` 是从 `monitor.mp4` 转出的 H.264 观看副本，1920×1080、120 帧、6 秒。人类可见的俯视图与轨迹只留在私有目录。以下为首集观测。

- **人物**。原生骨架 `walker.pedestrian.0002` 与 `0001` 相向行走，各自向右让，迎面者减速。两人首末水平位移 7.206 和 6.524 米，最近中心距 1.038 米，交会时横向间隔 1.037 米。两人各自双脚相对角色首帧的最大位移取较小值，分别为 0.393 和 0.245 米。
- **步态**。对左右脚骨局部高度分别用 `find_peaks(prominence=0.04, distance=7)` 取峰，单位为米和帧。两人各有 11 次交替抬脚峰，相邻异侧峰平均间隔 0.490 和 0.495 秒。仍须另测支撑相滑移和实际触地力。
- **临停车切出**。发令前水平位移为 0。第 2.00 秒发令，第 3.20 秒位移首次达到 0.25 米。全段水平位移 11.523 米，向车道内横移 1.202 米。1.20 秒是从发令到位移阈值的时间，感知检出时延尚未测量。
- **传感器**。沿步道以固定朝向运动，架高相对道路锚点 0.65 米，首末水平位移 2.453 米。20 Hz，960×540，水平视场 88°，32 线、80 米射线雷达每帧 16,957–17,457 点，共 2,064,564 点。深度帧中位数 5.428–6.113 米。水平加速度峰值 0.455 m/s²，竖直分量 9.81 m/s²。本段未激励旋转。
- **回放**。MCAP 为 468,726,851 字节，六路共 720 条。仿真时戳从 3,150,000,047 到 9,100,000,136 纳秒。首末跨度 119 个间隔，录像含 120 帧。已核对话题类型、头时戳、严格递增性和完整覆盖。首集 SHA-256 为 `a7eb1ff56529d02de7b08ea591ab529c1e0ba44c6f583de620a3a130571df5b5`。

### 可复现范围与排除项

两集的实体位置与脚骨采样逐帧相等。反序列化后，时钟、内参、深度、点云和 IMU 均有 120/120 帧完全相同。深度共 62,208,000 像素，差异为 0。彩色图 0/120 帧完全相同，8 位通道平均绝对差 0.064，最大差 82。仅两集、同机、同一引擎进程，不能推断跨硬件、冷启动或 RGB 位级确定性。原始 CDR 字节比较另存，语义一致性以反序列化字段为准。

1. 排除早期诊断集 `20261227T065215.640024Z`。旧检查曾通过，但异步控制跨帧使水平加速度峰值达 18.003 m/s²。已补 `EXCLUDED.md`，保留原始收据。改成先同步提交整批控制，等待确认后再推进时钟，新增逐帧位置检查。正式集最大水平位置误差 0.0076 毫米以内，巡航段加速度峰值 0.00751 m/s² 以内。
2. 中间两集 `20261227T065330.632600Z`、`20261227T065352.893729Z` 预热 30 帧，深度完全相同的只有 111 帧，313 个像素相差超过 1 米，详见 `compare-20261227T065433Z/depth.json`。预热加到 60 帧后的结果见上。不得用最终两集覆盖早期记录。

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

## 工程验收

对本地父提交 `20019d7` 和样板代码 `7dc136e` 分别用 LF 检出独立克隆，系统 Python 3.12.3。日志、逐条错误与跳过名单见 `$R/test-20019d7-20261227T063551Z/` 和 `$R/test-7dc136e-20261227T065523Z/` 的 `manifest.json`、`unit.log`、`regression.log`。后者另存 `proprio.log`。工作树均干净。

```bash
PYTHONPATH=src python3 -B -m compileall -q src scripts tests
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -v
PYTHONPATH=src python3 -B -m unittest discover -s tests/regression -v
PYTHONPATH=src "$D/envs/vision-tools/bin/python" -B -m unittest discover -s tests/unit -p 'test_proprio_*.py' -v
```

| 检查 | 父提交 | 样板代码 |
| --- | --- | --- |
| 编译 | 退出 0 | 退出 0 |
| 全量单测 | 1,437 通过、7 跳过、3 错误 | 1,451 通过、7 跳过、3 错误。街道 14/14、架构守护 5/5 |
| 全量回归 | 57 通过、3 跳过 | 57 通过、3 跳过 |
| 本体套件，Python 3.11.17、PyTorch 2.8.0+cu128 | 本次未跑 | 28 通过、1 跳过 |

两边的错误与跳过名称逐项比较相同。系统环境 `test_proprio_joint_ekf.py` 有 3 条缺 `torch` 的导入错误，另外 6 条因缺张量库跳过。冻结策略数值对照 `test_frozen_policy_parity` 在两个解释器均因缺冻结权重跳过。回归跳过均属 `FloorSessionRepair` 缺 CPU USD 绑定。两份剧本通过 Draft 2020-12 校验。

## 实验决策

保留实验分支供复核。建议将已实跑的采集、时间同步、回放和观测隔离单独转入后续功能开发。优先在 Isaac 场景副本中排除重叠地面，实测 Go2 接触与 OS1 原生束时，再做同路线静态、行人、车辆三组对照。当前不将街道包计入 FAST-LIVO2、2A–2D、S0–S3、碰撞率、TTC、OCR 或 3DGS 的成绩。
