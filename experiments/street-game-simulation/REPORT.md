# 街道样板复现与验收

2026-12-28 续篇见[原生在线人群、私有评分和巡查](LIVING.md)。以下分场基线保留当时的采集条件和结论。

2026-12-27 · `exp/street-game-simulation` · [选型、许可和接口](ARCHITECTURE.md) · [剧本契约](../../configs/simulation/street/README.md)

## 本阶段结论

先看 [逐帧复查](#逐帧复查) 与 [离线轨迹精度](#离线轨迹精度)。运行前请读 [异常与数据边界](#异常与数据边界)，包括首次 Kit 预检的崩溃转储上传记录。

选择 Isaac Sim 承担 Go2 物理和 FAST-LIVO2，CARLA 承担四公顷机位采集与人流对照，HM3D 补室内实扫。以下为同一实验分支上的分场结果。**没有让一只机器狗从社区连续走进药房再完成签收。** 表中数据目录均相对 `R=$PROJECT_DATA_ROOT/embodied-navigation/runs/street-game-simulation`。每个运行目录以自己的 `manifest.json` 为准。

| 复核目的 | 已运行 | 观看或复查入口 |
| --- | --- | --- |
| [四公顷](COMMUNITY.md) | 200 × 200 米，独立三集，每集路线 979.884 米。办公档 164 人及留包对照、纽约晚档 146 人。两地采用不同统计口径，未达到城市等效标定 | `showcase-20261227T091732Z/patrol.mp4`，另有全圈 MCAP、轨迹、TTC 和视野外移除对照 |
| [门店骨骼人物](PEOPLE.md) | 原生驻足，跌倒、起身、提包、转身离开和原位保留。分场固定机位 30 Hz，另有同机位原生七路 10 Hz 彩深、OS1 和 200 Hz IMU | `physical-20261227T094903Z/native.mp4` 为原生同帧彩深，`showcase-20261227T091732Z/people.mp4` 为跨机位比较 |
| [移动与委托](DELIVERY.md) | 原生 Go2 街道 5/5、医院 4/4 航点，另有一次医院转向超时。室内实扫场景回放及医院渲染。21 个外卖与药房委托完成状态机自验，未签收实物 | `showcase-20261227T091732Z/indoor.mp4`，含住宅、办公、复式、候梯、医院。通路中断有独立负例 |
| [原生录包独立回放](#原生录包独立回放) | 3 组驻足与 2 组移动从原始传感器包重跑 FAST-LIVO2。共 4,681 组同戳观测，4,668 次视觉更新 | `replay-review-20261227T102038Z/sensors.mp4`，39 秒。移动视图 `bev-20261227T085618.561235Z/go2-view.mp4` |

以上影像是人审副本。不得把面板、角色、路线、评分表或父目录递给 Agent。在线使用[端口](../../src/embodied_navigation/agent/adapters/street.py)，离线只供给相应传感器或估计观测。全部采集、回放和预览保留在数据卷，未建立额外备份。四公顷整集需要约 36.1 GiB 可用空间，余约 12 GiB，须先扩容或按项目数据保留规则另行核准清理。

`package-check-20261227T104941Z/manifest.json` 独立复算 11 份正式原始 MCAP 的 SHA-256，合计 63,590,139,933 字节，均与采集收据一致。包括街角 2 份、整圈 3 份、原生驻足 4 份和原生移动 2 份。另核对 7 份事件表、7 组评分共 77 个结果文件与对应复播收据，记录 6 个视频哈希。六段视频均通过 FFmpeg 全帧解码。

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

## 原生录包独立回放

只需原始采集目录与配套二进制，不启动 Kit，不创建控制器。沿用 [DynaNav 前端](../../scripts/run_dynanav_lio.sh)。由 [回放入口](../../scripts/replay_street_livo.py) 核源包内容与在线标定，冻结五项安装参数。播放原始 MCAP 的 `/clock`、`/dynanav/imu`、`/dynanav/camera` 和 `/dynanav/lidar_rtx/complete_scan`，不带原始副云、合成时钟或真值去畸变。记录 LIO 注册云与位姿、后视觉位姿和逐图状态。

```bash
source .env.local
export PROJECT_DATA_ROOT
source "$ROS_SETUP"
D="$PROJECT_DATA_ROOT/embodied-navigation"
R="$D/runs/street-game-simulation"
LIO_PREFIX="$D/build_cache/dynanav_complete_scan_20261110T231145Z"
export PYTHONPATH="src:$PYTHONPATH"
python3 -B scripts/replay_street_livo.py "$R/go2-urbanverse-20261227T100438Z" \
  --lio-prefix "$LIO_PREFIX" --domain 93
```

本机示例域须空闲。新运行请使用上一步打印的目录。检查 `status=replayed`，`same_runtime` 列出前端库、程序、主参数、相机配置哈希的逐项一致性。只把 `view-input/` 作为 S1 观测源。下方是留存跌倒样本的相机和冻结惯导安装偏移，换机须从相应 `config/camera.json` 读取。

```bash
PLAY="$R/replay-20261227T102024.942604Z"
python3 -B scripts/render_street_views.py "$PLAY/view-input" \
  --imu-mount 0.020153064280748367 0 -0.005108955316245556 --indices $(seq 0 241)
```

| 条件，代码 `8ea1822` | 复播目录 | 视图和切片 | 单帧地面 / 障碍最少格数 |
| --- | --- | --- | --- |
| 跌倒 | `replay-20261227T102024.942604Z` | `bev-20261227T102120.643544Z` | 2,410 / 494 |
| 取包 | `replay-20261227T101845.041060Z` | `bev-20261227T101955.437466Z` | 2,426 / 783 |
| 留包 | `replay-20261227T101935.770948Z` | `bev-20261227T102038.114665Z` | 2,424 / 779 |

- [逐帧核验](../../src/embodied_navigation/simulation/street/livo_review.py) 将原生 `DEMO_SYNC` 的相机时刻、IMU 消费条数及认证标志与在线对照。三集均逐项一致。各 281 次从 0.2 到 28.2 秒，`imu_count` 累计 5,576。源 IMU 总数为 5,640，启动与末端队列分开看。在线和复播的 `imu.txt` 哈希相同，管线排空。程序和主配置四项哈希均相同。未声明估计值逐位可复现，`mat_out.txt` 有限精度输出逐列最大绝对差见收据，不能当作 ATE。
- 每集最初 40 张图无完整估计，含初始化与首帧截取。后续 242 组从 4,099,999,999 至 28,200,000,000 纳秒，`visual_update_applied` 真 241、假 1。后视觉状态与原图同戳验证后单独留存。三路观测包仅原图、LIO 全分辨率注册云及 `aft_mapped_to_init`，严格同纳秒，无补帧。三场共 723 次保留的视觉更新。全段 726 组观测。视频只截取每集 8 至 20.9 秒，共 390 帧。
- `replay-review-20261227T102038Z/manifest.json` 逐帧核查三路包、192² 切片与 768 × 384 图像，含 3 个早期失败样本和 2 个过渡版记录。早期 `bb31c0e` 虽产出有效比较，继承了错误的 `fast_livo_complete_scan=false` 缺省值，已修复并独立复跑。三组验收均用新收据。
- `replay-20261227T101144.785845Z` 子进程丢失自定义消息前缀，播放器跳过扫描、图片缓存达 32 后前端中止。随后 `101211.957587Z` 和调整过播放索引的 `101316.416678Z` 仍因扫描不连续终止。保留全部负例。[Jazzy 中间件](https://raw.githubusercontent.com/ros2/rmw_fastrtps/jazzy/rmw_fastrtps_shared_cpp/src/participant.cpp) 本机发现策略会加入共享内存和 UDP，[Fast DDS 2.14](https://fast-dds.docs.eprosima.com/en/2.14.x/fastdds/transport/shared_memory/shared_memory.html) 提示小共享段有丢包风险。未单独定位到底层丢包原因。以上三组短包使用回环 UDP 与原始接收时间顺序。


### 移动长包

- 首次街道长包 `replay-20261227T102635.456808Z` 在 `106.4` 秒遇到完整扫描不连续，最后同步在 106.1 秒，前端按原规则中止。保留失败，不计入全程统计。
- 调整 [本机传输](../../configs/simulation/street/replay_local.xml)。限定 127.0.0.1 发现，新增 32 MiB 同机共享段，关闭默认传输。参照 [Fast DDS 同机选择](https://fast-dds.docs.eprosima.com/en/2.14.x/fastdds/transport/shared_memory/shared_memory.html) 和 [传输配置字段](https://fast-dds.docs.eprosima.com/en/2.14.x/fastdds/xml_configuration/transports.html)。只作用于回放子进程。不改原始消息、播放速度、时序、系统网络参数、应用队列或前端断流门。以下为该配置的两次实测，未证明故障根因或长期无丢包。
- 回放入口同上，源目录换成 [移动实录](DELIVERY.md#原生四足定位运动接口) 中的相应场次。下表为 `81aad79`，收据索引 `transport-81aad79-20261227T102959Z/manifest.json`。两场与在线的四项二进制及配置哈希、逐帧同步和 `imu.txt` 一致。五次复播均在录制与播放正常退出后通知观察器结束，观察器退出 143 并报告 `state=stopped`。

| 原采集 | 复播目录 | 同步次数 / 使用惯导条数 | 初始化后配对秒区间与数量 | 有 / 无视觉更新 |
| --- | --- | --- | --- | --- |
| 街道 | `replay-20261227T103005.823883Z` | 1,863 / 37,237 | 4.1–186.4，1,824 | 1,815 / 9 |
| 医院 | `replay-20261227T103431.622266Z` | 2,170 / 43,356 | 4.1–217.1，2,131 | 2,130 / 1 |

`motion-match-20261227T103931Z` 的 `compare.py` 在 96.7–168.2 秒逐帧匹配街道在线独立录制与复播。716 组 RGB 字节相同。未重对齐的 LIO 位置差均方根 4.51 毫米、最大 38.42 毫米，姿态差最大 0.0524°。192² 切片逐格完全相同的有 11/716 帧。对两侧任一已观测的 2,613,133 格次，有 27,459 次变值，593 次为地面与障碍互换。跨帧合计的障碍交并比为 0.99008。同步可复现不代表估计或栅格逐位复现，该比较也不能作为占据准确率。

### 同包再播与重新采集

`042bf4a` 用同机共享段复播跌倒包，`replay-20261227T104211.755184Z` 与 `score-20261227T104406.085372Z` 对应同一原始采集 `100438Z`。242 帧的整数时戳、原始后视觉惯导位姿矩阵与首次复播全部相同，三维位置均方根误差 1.856 毫米。将原始采集更换为独立重录 `100821Z`，`replay-20261227T104303.528804Z` 与 `score-20261227T104406.847811Z` 同样有 242 帧、241 次视觉更新，时戳相同，原始估计位置最大相差 3.729 毫米，均方根误差 2.167 毫米。这两次补测单列，不累加到五场统计。

## 离线轨迹精度

在代码 `821f67e` 从已封存的回放运行 [独立评分](../../scripts/score_street_replay.py)。不启动仿真、ROS 发布者或控制器。读取复播 `estimates/`，核对哈希、来源、时戳、关键帧覆盖与 200 Hz 基座真值。复用 [仓库轨迹评测器](../../src/embodied_navigation/localization_mapping/backend/evaluation.py) 的插值、惯导到基座偏移、初段刚体对齐和相对误差计算。

```bash
python3 -B scripts/score_street_replay.py "$PLAY"
```

- 在 `private/scores.json` 查统计。`private/{replay,recording}/` 保存 TUM 和逐帧 NPZ。TUM 为场地系基座轨迹，NPZ 另保留原始估计惯导位姿、整数纳秒和逐帧误差。用原生仿真时间插值，禁用接收墙钟、尺度拟合、全程再对齐或时延搜索。
- 复播组对齐基准为最初五秒 LIO，后视觉用相同变换。原采集组取对应 `MapStore` 关键帧，以 `T_odom_body` 同期前五秒求变换，终图 `T_world_body` 共用。两组采样率、优化阶段和总样本不同，横向只比较同组两列。输入关键帧不等于在线后端轨迹，终图不回灌。
- 下表给出三维位置误差均方根，单位为毫米。每个评分号前加 `score-20261227T`。驻足期间仍有本体摆动，不能外推为大范围移动精度。

| 场次 | 复播帧 / 原采集关键帧 | LIO / 后视觉 | 关键帧输入 / 终图 | 评分号 |
| --- | --- | --- | --- | --- |
| 跌倒 | 242 / 13 | 1.76 / 1.86 | 2.21 / 4.21 | `103126.070023Z` |
| 取包 | 242 / 13 | 1.81 / 2.06 | 1.46 / 3.91 | `103126.791968Z` |
| 留包 | 242 / 13 | 2.17 / 2.52 | 2.44 / 3.58 | `103127.513421Z` |
| 街道 | 1,824 / 102 | 8.12 / 8.50 | 8.05 / 17.52 | `103508.098055Z` |
| 医院 | 2,131 / 119 | 6.06 / 6.40 | 6.25 / 5.41 | `103954.994078Z` |

街道终图全程误差升高，终点误差却从 8.74 降到 5.16 毫米，不能靠末点判断整段改善。医院终点从 5.24 降到 1.40 毫米。两次移动复播的后视觉 1 秒相对平移均方根分别为 6.98、6.95 毫米，使用仓库默认 `[1,1.25]` 秒配对，1,814、2,121 对。复播时间点的真值三维轨迹长 25.264、22.737 米。与 [控制采样的水平距离](DELIVERY.md#原生四足定位运动接口) 维度、范围和取样频率不同。

三组驻足的终图误差均高于关键帧输入。每集仅 13 个关键帧，初段用到 3 个，1 秒相对误差无合格关键帧对，按缺测处理。未单独分离动态人、物、惯导噪声或后端约束的影响。

## 逐帧复查

人审入口 `review-20261227T104501.665344Z/private/index.html`。整目录保留，浏览器本地打开，页面无需联网或服务进程。左侧前视为原始视野等比缩放，右侧默认显示同刻去畸变点云的全周占据，门店可切换轴向深度。俯视图叠加基座、估计和可用的刚体位置。误差曲线、仿真纳秒与帧图同步。事件按钮定位首个深度证据，另标物理生效时间。可跳到后视觉误差峰值，也可逐段定位未应用视觉更新的首帧。

五场各在初始化后首帧保留位姿但未应用视觉更新。街道在 174.9–175.6 秒还连续 8 帧未更新。街道峰值 167.7 秒的后视觉误差 48.19 毫米，同帧 LIO 为 21.41 毫米。医院峰值 155.3 秒分别为 28.61 与 43.95 毫米。两处峰值均有视觉更新，不能由时间邻近推断误差原因。

页面代码 `d9e4c2d`。`final-check-20261227T104816Z` 核对 4,681 张双联图和 726 张深度图，逐张哈希与前版一致，另核验各场视觉更新及补测矩阵。`review-check-20261227T104809Z` 在 320、736、1,040 和 1,190 像素视宽下实测，覆盖浅色和深色。浏览器离线检查 46 个场次与帧状态，包含播放、逐帧、深度切换、跳转和首尾。未记录非本地页面请求或页面脚本异常。

在导入 Jazzy 和项目数据根后执行下列命令。示例按现有评分与事件编号生成新副本。门店事件按源包核验，不依赖参数顺序。自采用户用新评分目录替代，未做四维导出时可去掉 `--events`。实际 [页面生成器](../../scripts/build_street_review.py) 依赖 OpenCV，按每同步帧 2 MiB 加 64 MiB 预检可用量。页面含真值，严禁给 Agent 使用。

```bash
python3 -B scripts/build_street_review.py \
  "$R"/score-20261227T{103126.070023,103126.791968,103127.513421,103508.098055,103954.994078}Z \
  --events "$R/curation-20261227T100605.730277Z" \
  --events "$R/curation-20261227T100716.309242Z" \
  --events "$R/curation-20261227T100824.259256Z"
```

## 异常与数据边界

- **一次转储外发风险**。2026-12-27 08:35:11 UTC，`afcdbc3` 的 UrbanVerse 启动预检在启动机器人前崩溃。该入口当时沿用 Kit 默认崩溃报告器。`isaac-survey-20261227T083137Z/prepare-083501.log` 第 3514、3529、3534 行记录 `uploaded minidump`、HTTP 200、`LastUploadStatus=200`，同时 `UploadSuccessful=0`。按已发送一份处理。可能含本机路径或部分进程内存，无法核实接收方实际保留内容、期限或删除状态。已向用户报告。没有推送 Git。
- 修正 `58f25ad` 在 Kit 初始化之后再加载 USD 绑定。`78ef711` 在本分支的 [Isaac 入口](../../src/embodied_navigation/simulation/dynanav/capture/scene.py) 关闭报告器、启动时上传及旧转储补传，见 [Carbonite 说明](https://docs.omniverse.nvidia.com/kit/docs/carbonite/latest/docs/CrashReporter.html)。`prepare-083653.log` 实际打印 `No crash reporter present, dumps uploading isn't available`。该设置只覆盖本入口，不改变全机配置或已经发生的外发。
- `go2-urbanverse-20261227T083759Z`，`8824115`。6.515 秒后停车，原生退出 7，65 帧全黑、64 帧空云且 64 帧完整扫描为空。旧收据的源与包一致不代表有效载荷。`30089b9` 新增实质检查，`strict-review.json` 拒收。派生层 `8220d0f` 在 Fabric 附着前将世界根固定为 Xform。
- `go2-urbanverse-20261227T083943Z`，`30089b9`。5/5 航点到达，但 225.015 秒预算用尽，未确认停车，随后出现 `Out of resource descriptors!`。只在核实本轮进程身份后清理残留，原生壳和采集退出 143、137。见 `recovery.json` 和 `private/reaudit.json`。录包另核 45,000 条 IMU，不能计入成功运行。
- `abdffca` 在派生层停用三个无绑定且依赖缺失的材质模板，复核子文件身份，随后独立跑通街道移动与停车。未单独证明模板引发描述符耗尽。另见 [医院失败样本](DELIVERY.md#医院失败样本)、[骨骼渲染与物理相位](PEOPLE.md#骨骼渲染与物理相位)、[动作失败样本](PEOPLE.md#关键失效样本)。这些运行均原样保留。
- 诊断面板、真值、由真值对齐的轨迹、场次名及事件表一律只进私有评测。白名单是接口约束，本实验未验证跨用户操作系统级隔离。实际部署用不同账户和目录权限，仅给决策容器只读挂载观测数据并隔离 DDS 域。录包中的人物与门店均属仿真。缺失或接触不能单独证明犯罪，事件回溯只报告时间、观察、证据与不确定性。

## 工程验收

在数据卷只克隆本实验分支，以 `core.autocrlf=false` 检出。自有文本核对 LF，保留第三方的原换行。基线及差异逐条保存在各测试目录的 `manifest.json`、`unit.log` 和 `regression.log`。另存原生契约、架构守护、世界端口、本体和街道专项。未增加跳过项或调整原超时。

```bash
PYTHONPATH=src python3 -B -m compileall -q src scripts tests
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -v
PYTHONPATH=src python3 -B -m unittest discover -s tests/regression -v
PYTHONPATH=src python3 -B -m unittest discover -s tests/native -p 'test_street*.py' -v
```

| 系统 Python 3.12.3 | 单测 | 回归 | 目录 |
| --- | --- | --- | --- |
| 父提交 `20019d7` | 1,437 通过、7 跳过、3 错误 | 57 通过、3 跳过 | `test-20019d7-20261227T063551Z` |
| 旧版 `8ea1822` | 1,509 通过、1 失败、7 跳过、3 错误 | 同上 | `test-8ea1822-20261227T101910Z` |
| 修复 `e146321` | 1,510 通过、7 跳过、3 错误 | 同上 | `test-e146321-20261227T102416Z` |
| 人审 `d9e4c2d` | 1,518 通过、7 跳过、3 错误 | 同上 | `test-d9e4c2d-20261227T104456Z` |

- 旧版 `8ea1822` 新增失败是 `test_agent_layer_unidirectional_dependency_guard` 发现可视化反向导入 Agent。将观测解码与栅格生成移入感知层，两个消费入口共用渲染函数。没有放宽依赖测试。`view-check-20261227T102221Z/manifest.json` 对两个入口复核 1,442 组原始前视、双联图和栅格，与封存结果逐帧相同。
- 系统解释器缺张量库，`test_proprio_joint_ekf.py` 三条报错，另六条跳过。未导出数据根的系统套件另跳过冻结权重。三条 `FloorSessionRepair` 回归缺 CPU USD 绑定。同名问题逐一比对父提交。
- 视觉环境 Python 3.11.17、PyTorch 2.8.0+cu128 指定数据根后本体 29/29。额外全量试跑在 OpenCV 5.1.0 缺 `AKAZE_create`、`BRISK_create`，导致同一测试两个子项报错。为此在 `validation-wheels-20261227T102651Z/site` 独立安装 OpenCV 4.13.0.92 与 CPU USD 25.11，哈希与准备命令见该目录上层清单。未修改现有解释器或全局安装。
- `d9e4c2d` 单独运行原生契约 6/6、架构守护 5/5、本体 29/29。系统 Python 与 Habitat Python 3.9.19 分别通过街道单测 80/80 和世界传输一致性 4/4。
- 补齐依赖后，评分器 `821f67e` 独立克隆 `test-821f67e-20261227T103119Z` 通过 1,524/1,524 单测与 60/60 回归。`d9e4c2d` 通过 **1,528/1,528 单测与 60/60 回归**，均无跳过。以下命令使用前文的 `R` 与 `D`。

```bash
for suite in unit regression; do
  PYTHONPATH="src:$R/validation-wheels-20261227T102651Z/site" \
    PROJECT_DATA_ROOT="$PROJECT_DATA_ROOT" "$D/envs/vision-tools/bin/python" -B -m unittest discover -s "tests/$suite" -v
done
```

## 实验决策

保留实验分支，建议将已验证的原生采集、输入审计、复播、受限端口与独立评分提交后续功能分支评审。优先测一名行人横穿时的传感器闭环让行、抢占与停车，再扩大地图和人群。四公顷标定机位、原生移动、原生人物驻足和委托交接分开验收。尚无四公顷 Go2 自动巡逻、导游带队、真实接单、跨门跨层连续配送、2A–2D 与 S0–S3 联调或 3DGS 重建分数。
