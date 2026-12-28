# 原生 Go2 与在线街区居民

2026-12-28 · `exp/street-game-simulation` · 起点 `6a9c2ad` · [街道总表](REPORT.md) · [离线人物基线](PEOPLE.md) · [剧本](../../configs/simulation/street/README.md)

## 复现与权限

使用本分支的安装与构建前缀，见[原生启动准备](DELIVERY.md)。`K` 为 Isaac 安装目录，`SC` 为 SCAN 安装目录，`LIO` 为含完整扫描消息和前端的构建前缀。
`U` 是通过支撑检查的 UrbanVerse 派生目录，`BK` 是动作库构建命令输出的目录。每次录制都创建新场次，不能拿原先的 `district.usda` 重启。

```bash
source .env.local
export PROJECT_DATA_ROOT
D="$PROJECT_DATA_ROOT/embodied-navigation"
R="$D/runs/street-game-simulation"
findmnt -T "$D"
df -h "$D"
source /opt/ros/jazzy/setup.bash
export PYTHONPATH="src:$PYTHONPATH"
for kind in people hospital urbanverse furniture
do
    python3 -B scripts/prepare_street_assets.py "$kind" || exit 1
done
python3 -B scripts/prepare_living_crowd.py --isaac-root "$K"
```

资产按哈希复核，已有完整副本会复用。本机可取 `U="$R/urbanverse-ready-20261227T092734.427898Z"` 和 `BK="$R/living-bank-20261228T060518.145765Z"`。动作库按 `living_motion.json` 指纹约束，跨角色模型或动作修订须重建。许可范围沿用[人物资产核查](PEOPLE.md#资产与动作机制)与[官方条款](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/common/licenses-isaac-sim.html)。Rivermark 街具取自 Isaac 6.0 的 Outdoor 环境，保存依赖清单和散列，收据 `assets-20261228T033713.281858Z`。自拟招牌、编号、配色和编排用于研究，未打包分发源角色、游戏地图或动作文件。

```bash
python3 -B scripts/run_street_go2.py --domain "$DOMAIN" --isaac-root "$K" \
  --scan-prefix "$SC" --lio-prefix "$LIO" --urbanverse "$U" --bank "$BK" \
  --living calm_bustling_negative_control --population 24 --speed 1 \
  --operator-resolution-m 0.12 --lio-threads 1 --imu-profile configs/simulation/street/estimate_bias.json \
  --seconds 50 --observe-until 32
```

- 选择未占用的 ROS 域，保留启动器的独占检查。去掉 `--urbanverse "$U"` 进入室内。驻足只检验交互、采集、停车与负对照。未发出运动指令时不会从钟表时间生成巡逻进度。
- 移动时去掉 `--observe-until`，修改 `--living`，取关卡默认时长或显式传 `--seconds 240 --patrol-until 232`。在巡查模式下，启动器按本轮新鲜估计的源时戳申请终止。操作者可以提前结束，主动终止、按时申请和超时分开核验。对 `T` 即启动器打印的目录，使用[当前代观测和航点接口](../../.agents/skills/dynanav-explore/references/native-interface.md)，请求路径为 `$T/native/capture`。必须收到同序号回执。终止须另核停车和进程清理。默认 PCT 与 SCAN，既有 `NAVIGATION_BACKEND=native_route` 指定原生路线跟随，后者需要独立观察与抢占。速度参数为命令上限。
- 决策只能读本轮传感器、实测估计与受限回执。默认 `livo_post_vio`，可显式选 `--backend-pose`。点云仅用同源同戳 LIO 位姿。禁止把估计来源混用或把后端校正误当作点云自动回写。运动开始前的地图、布景坐标、私人录像与地图真值均不得参与选点。
- 为 Agent 单独挂载白名单输入。模型人格、出生位置、锚点、事件、接触、全身姿态与评分都在仿真进程或私卷。主机同一用户可读的整个运行目录不构成权限沙箱。不得把配置、日志、私卷、原生命令行、仿真位姿和人审结果挂入决策容器。

### 在线观测

在启动器打印 `T` 后另开同域测量端。以下平移仅适用于本次核过的 Go2 安装。停止该进程用 `SIGINT`，按原生流程另行请求 Go2 停车。

```bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp FASTDDS_BUILTIN_TRANSPORTS=UDPv4
python3 -B scripts/observe_street_sensors.py --output "$T/measured/egoview" \
  --domain "$DOMAIN" --imu-mount 0.020153064280748367 0 -0.005108955316245556 \
  --max-hz 6 --stale-s 2 --archive-count 168 --archive-every-s 1.75
```

- [只读端](../../src/embodied_navigation/perception/street_observer.py) 的输入为 `/dynanav/camera`、`/dynanav/rtx_livo/cloud_registered_full` 和 `/dynanav/rtx_livo/aft_mapped_to_init`。要求实测消息头纳秒相等。没有深度补洞，没有标签和任何上帝视角。缺帧时丢弃不可能配齐的组，积压时只渲染最新组合。
- 上述传输组合且未预设其他 DDS 配置时，只读进程自动沿用[既有选择器](../../scripts/dynanav_observer_transport.py)请求 4 MiB 接收缓冲。控制器、录包进程和系统网络设置不受影响。已预设的 XML 优先级更高。实际送达率仍须读 `summary.json`，不能用成功加载配置代替测量。
- 调用 `read_latest`，固定启动时 `summary.json` 的 `started_monotonic_ns`。过期、停机和正在原子替换时不提供旧观测。左为前向 RGB、右为自车朝上的 360° 栅格，三态为未知、地面回波和障碍回波。未知区域不能当作可通行空间。该图不替代膨胀扫掠证明。
- 这里提供受限运动、抢占和感知契约。S0 动作集、S1 的信号与异步推理、S2 的报告和 S3 的跨任务决策由调用方实现。本分支没有复制另一工作树的大脑。人审与传感器引导航点验证不计为端到端自主任务成绩。

- 可由操作者调用 `visualization.street_bev.near_field_view` 将同一张原始切片的中心 6.4 米正方形放大三倍。箭头和米圈只画在未知格上。这个人审视图不改变双联图或原格。
- 接受单个独占航点后执行 `python3 -B scripts/watch_street_leg.py "$T" --seq "$SEQ" --wall-s 260`。按当前速度请求外推 1.4 秒机身扫掠，另以连续三帧互为近邻的回波簇估计横穿。在同场同代且没有后续请求时可申请定向撤销。短暂停顿不复用旧速度。连续丢观测两墙钟秒也申请撤销。保持人员值守，核实旧航点关闭与撤销双回执。它不授予通行许可，也不在冲突后重发。
- 监听端在 `interactive/observation.json` 首次出现后启动。停机前需给终止请求留余量。用 `--patrol-until` 时仍应核查 `patrol_stop_confirmed`、原生退出码和清理。七路齐全可以与巡查失败同时发生。

### 封包后独立执行

```bash
export PYTHONPATH="$LIO/install/ros/lib/python3.12/site-packages:$PYTHONPATH"
export AMENT_PREFIX_PATH="$LIO/install/ros:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="$LIO/install/ros/lib:${LD_LIBRARY_PATH:-}"
python3 -B scripts/score_living_crowd.py "$T"
python3 -B scripts/audit_living_boundary.py "$T" --lio-prefix "$LIO"
python3 -B scripts/render_living_video.py "$T" --isaac-root "$K"
python3 -B scripts/audit_living_signs.py "$T" --all
python3 -B scripts/replay_street_livo.py "$T" --lio-prefix "$LIO" --domain "$REPLAY_DOMAIN"
python3 -B scripts/score_street_replay.py "$REPLAY"
```

最后两行另选空闲域，`REPLAY` 为复播输出目录。完整性看 `audit.json` 七项时戳逐项一致，复播看同源同步计数及共同关键帧的估计差。两者不能替代接触、任务、观测证据或轨迹精度验收。文字复核另需 RapidOCR 和本地模型。重复评分写新目录，人审命令用 `--score` 指向相应目录。

原生采集使用与脚本同一提交时，另开不带 ROS 路径的新终端重算居民。历史场次显式加 `--source-commit` 及采集提交。固定同一运行环境，使用完整封存基座输入，按首次不一致的时间、角色、通道定位。独立重算使用离线真值，不运行 Go2、相机或物理求解器。

```bash
source .env.local
export PROJECT_DATA_ROOT PYTHONPATH=src
source "$K/setup_python_env.sh"
"$K/kit/python/bin/python3" -B scripts/audit_living_determinism.py "$T"
```

### 判分口径

- 运动回执逐序号列出已接收、到达、取消、失败和待定。停车取消也不计到达。基准折线按不超过 0.25 米分格，统计 1.25 米内实际扫过的相邻格。离出生点超出 8 米后再次进入 1.25 米半径才记首返。首返、逐点经过与最终距起点分别列出。
- `execution.operator_charts` 只采用同阶段同纳秒人审图的正式计数。相同坐标系和分辨率时，取末次最大单层格数减首次各层格数之和，负值截为零，再乘格面积，得到新增投影观测下界。它包括障碍物。不同楼层可能重复投影，位姿漂移也会影响统计。没有两批有效记录时保留空值。
- `qa_signs.json` 区分穿过店招正面宽度、同曝光足够深度支持、整帧读对。严格读对要求两个独立框在同一帧逐字匹配名称和编号。合框、单边命中、无文字和未抽中各留证据。识字过程先看原图，再离线按牌面投影归属，禁止将候选文字和位置用于识别。
- `safety_gate_passed` 要求接触账一致、非地面碰撞为零、惊扰为零。行人主动接近静止机器人也计入，责任方向另列，不能凭归责豁免。姿态与碰撞体使用同一骨架。发生副作用时同时核验障碍物和周围人的间距，静态外包盒相交本身不能证明三角表面穿透。

## 同一物理世界的七个环节

源码集中在 [living](../../src/embodied_navigation/simulation/street/living/)。居民与 Go2 同一舞台、同一物理步。关卡使用独立计时与种子，参考开放世界的场景点和事件传播机制。

1. `citizens.py` 从 [living.json](../../configs/simulation/street/living.json) 的九种角色分布取步速、注意延迟及六项性格。行程消耗体力，休息恢复。保留关键任务，其他人按种子选目的地，服装与人格分开。
2. `perception.py` 以当前头骨前向做三维双锥，中央 ±35°、15 米，周边 ±85°、6 米，读屏缩为四成。静态几何与随动身体分段包围盒裁剪视线。12 米内撞击声先传方向，急近脚步阈值 2.2 米，墙后不能直接得到机器狗位置。1.25 米内无遮挡的落脚障碍不携带身份与速度。人群聚拢产生二次视觉刺激。
3. `schedule.py` 和 `activities.py` 处理交互点容量、队伍会合、排队、同行、候灯、商店、长椅与道具所有权。系带、拾回水瓶、打招呼、读屏、坐休放包与本人取回是正常动作。陌生人只有看见包、看过物主及其离开，又复查现场后才可能取走。
4. `world.py` 优先本能避险，再响应事故和机器狗，局部运动融合让路意愿、同行约束、社会力与[互惠避碰的速度半平面](https://gamma.cs.unc.edu/ORCA/publications/ORCA.pdf)，空闲时循步道图安排日程。可让路、抢行、盲区横穿、近前察看、招手。避碰只用局部可见量，有限加速度与视野下不保证无碰撞。失衡前检查落区，未获协助时等待 12–25 秒再起身，获助可提前恢复。
5. `bank.py` 缓存 10 款真人比例角色 × 26 段重定向动作，各 101 关节。`motion.py` 用支撑足配准步相，随位移调整频率，切换混合 0.22 秒，叠加颈、头、手、足和握持约束。服装替色与姿态独立。人、手持物和被放下的物件用运动学刚体，16 段凸包跟随骨骼。水瓶解析落体和掉箱的物理路径分开检验。未模拟人体肌肉、手指接触力或伤病。
6. 室外与医院共享三套关卡和决策器。导演对实际行进和地点双重锁存，摔倒另需落区畅通。事故命令、物理生效、首次无遮挡、报警与结局分别存证。缺少到访不会补播尚未发生的事件。重访需在近处看见原物、远离、取走后返回并看清原位，缺帧或遮挡视为证据不足。
7. `scorecard.py` 仅在录制后读取实际接触和深度。有效观测要求同一曝光至少 25 个不同像素通过深度比对。碰撞按非地面接触计，惊扰同时记录静止反事实 TTC。评分目录含 `scorecard.json`、`events.jsonl`、固定中性问卷 `questions.json` 和私有答案 `qa.json`。提交用 `--reports` 和 `--answers`。现场见过人物、看见物体移动、知道物主或意图是不同层次的证据。

### 动作、物理和曝光的相位

- [UsdSkel](https://openusd.org/25.11/api/_usd_skel__schemas.html) 写入与出生层相同的匿名会话层，每秒 200 时间码。头部驱动感知，10 Hz 决策只使用已经完成的物理步。每轮求解 5 组姿态，刚体位置和四元数插值到 200 Hz，用 [PhysX 张量](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.0/extensions/runtime/source/omni.physics.tensors/docs/api/python.html) 同步目标并逐步读回。
- 父变换与蒙皮在当前渲染器上生效不同步。每轮第 19 步基于当前状态确定下 100 毫秒的动作，父平移取下一曝光，变形取该轮末姿态。原始时戳、IMU、RGB-D 和逐束回波保持原值。更换 Kit、渲染时钟或模型后须重新做实际表面相位扫描。
- `private/motion_samples.npz` 为 5 毫秒实测刚体与机器人姿态，`private/frames.npz` 为逐曝光骨架和动作。人审第三视角从封存姿态重建，与原始第一视角按曝光戳对齐，无第二次控制或重演决定。显存按整卡采样，实速按仿真秒与墙钟秒比值报告。

## 原生实测

下表为 RTX 5070 Ti 的独立同条件驻足对照。均使用 `f4cfce3`、同一室外场地、种子 41027、前端一线程、观察至第 23 估计秒。启动器继续采集至停车。下文室外短号均指 `$R/go2-urbanverse-20261228T<短号>Z`，时间为仿真秒。显存是约一秒采样的峰值，进程与整卡分别列出，无法排除采样间瞬态。

| 短号 | 同台人数 | 物理秒 / 墙钟秒 | 仿真倍率 | 彩色帧每墙钟秒 | 渲染进程 / 整卡 MiB | IMU / 彩深对 / 整圈 |
|---|---:|---:|---:|---:|---:|---:|
| 061243 | 12 | 28.1 / 58.153 | 0.4832 | 4.832 | 3593 / 5725 | 5620 / 281 / 280 |
| 061428 | 24 | 28.2 / 73.550 | 0.3834 | 3.834 | 3788 / 5931 | 5640 / 282 / 281 |
| 061615 | 100 | 28.2 / 137.241 | 0.2055 | 2.055 | 4291 / 6425 | 5640 / 282 / 281 |

三场 `audit.json` 均七路完整、逐项精确，启动首帧尚无上一整圈。各场 `private/performance-20261228T061907.926144Z/REPORT.md` 按整个采集循环统计。仿真内 200 Hz 物理、10 Hz 彩深与骨架，墙钟达不到实时。三场均零非地面接触、零惊扰、零应急事件。用实际基座逐步复算时，Kit Python 下分别有 9、23、83 条导演记录，逐帧姿态、角色与事件全等。只证明固定输入下的复算。

### 复核方法与时间基准

- 同条件驻足对照的专用复核命令为 `python3 -B scripts/audit_living_performance.py "$T12" "$T24" "$T100"`。每场写入新的 `private/performance-*/`，核对无丢步、原生图像事件绑定、整圈认证、显存、性能与同戳安装位姿。不同人数不是同一场内的动态裁减。
- `--lio-threads 1 --lio-cpu 2` 为本机复测设置。其他主机先用 `taskset --cpu-list --pid "$$"` 选择本进程可用的逻辑核。前者限制前端并行库，后者只绑定定位进程。回放保留前端参数、二进制和实际库的摘要，在线、回放两端分别记录线程亲和性。不改变控制器、机身速度与 SLAM 核心。
- 采集退出时事件表和接触表记录原行数与摘要，主清单再绑定 17 份输入。封包后评分复核每个物理步的时间、基座和四元数。封存用于识别丢失、截断、错场和意外改写，不能防止同一账号同时改写清单和原件。旧场标明 `capture_sealed=false`，可补独立物理读回核对，不能追认为录制端已封存。
- 机身测量、曝光事件、渲染回调与扫描坐标帧有各自的时刻。对照原生[多频渲染说明](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/sensors/isaacsim_sensors_multitick_rendering.html)，本机测得安装阶段已有 3 个物理步。沿用扫描起点 S，首坐标系在 S+15 毫秒，末帧在 S+100 毫秒，逐束相对时间不动。相机在曝光整拍锁存物理安装基座，固定局部外参，延迟绘制。校验取原始渲染视图矩阵，绝不用回调时刻的基座替换。
- 验证例 `072734` 的 282 个相机视图相对曝光整拍有 0.9690 mm 平移均方根差，平移对上的是晚 15 毫秒的时刻。提前全场绘制破坏了完整扫描认证，分开切换产品也没有成功。只锁存 USD 关节父层的 `073454` 误差达 43.397 mm，七路仍齐全。改用当拍物理读回后，`073739` 的位置与转角误差均小于 0.000001 mm 和 0.000001°，5,640 条 IMU 和对照逐值相同。只证明相机元数据随动，逐像素与逐束相位仍需表面实测。

### 物理读回、吞吐和步态调整

同样驻足并启用上述两个前端选项。此表是各次开发中的实录，代码版本不同。每场 28.2 物理秒，5,640 条 IMU、282 对彩深、281 个完整扫描，七路精确。彩色吞吐用采集环路墙钟计算，短号均用 UTC。

| 短号 | 提交 | 人数 | 墙钟秒 | 仿真倍率 | 彩色帧每墙钟秒 | 进程 / 整卡 MiB | 深度 / 激光相位峰值偏移 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| 073739 | `224d338` | 12 | 50.144 | 0.5624 | 5.624 | 3593 / 5326 | −5 / 0 |
| 074531 | `41f690f` | 24 | 60.544 | 0.4658 | 4.658 | 3781 / 5519 | 0 / −5 |
| 074904 | `3d1890b` | 100 | 108.902 | 0.2589 | 2.589 | 4291 / 6023 | 0 / −5 |

- 三场相机视图矩阵与曝光整拍一致，扫描末端的平移均方根差约 0.56 mm。最近距离面与点云相位峰值是采样统计，不是额外时钟校正。百人场根节点累计移动 1,285.35 米，93 人距首位置至少一米，20 人曾直接看到机器狗。此项按 `private/performance-20261228T080249.960739Z` 复核，机器狗当时驻足。
- 同百人场渲染对照见 `$R/living-sync-20261228T072226.225712Z`。关闭全部 USD 回写会改变启动段 17 条加速度，未采用。启动和渲染步保留回写，消除中间冗余同步。对照 071010 / 071931 的 5,640 条 IMU、关节、相机矩阵及 282 张深度逐值相同，墙钟 133.38 → 117.04 秒。独立 GPU 原生场的 RGB 和点云不保证逐字节一致。
- `6c152d2` 将援助后的时间压缩限制在剩余倒地段。重算 062045 同一输入，117.395 → 117.400 秒右前臂跨步位移 131.1 → 1.74 mm。见 `$R/living-aid-20261228T075137.805320174Z`。跌倒甩脚仍有 10.40 m/s 的瞬态，不能把动捕当生物力学验证。
- `279aea4` 的会合只记本人近 4.5 秒可感知同伴，主动停看不累计死锁。`6ad97c2` 在收步与屈肘时批量求解两段定长骨骼，按鞋底顶点高度限制改变量，握持和急救姿态排除专用肢段。
- 对 065119、062045 的固定基座轨迹做四臂复算，见 `$R/living-reunion-cross-20261228T081103Z` 与 `$R/living-proximity-20261228T073159.993618118Z`。两场最大人际凸包重叠 123.26 → 26.31、150.10 → 30.82 mm，相交步 853 → 106、1884 → 38。不能宣称消除所有相交。
- 第一场同时行走且组员间距超过 3 米的占比 24.32% → 11.63%，全员挤停 6.7 → 7.9 人秒。第二场分离比例 7.57% → 7.59%。单独收步使两场匀速支撑段鞋底速度第 95 百分位分别增加 0.029 和 0.042 m/s。实测对照只支持上述输入，不能替代下一次原生闭环。

### 复核留存与否定样本

- `$R/contract-review-20261228T074105Z/gid` 在隔离域复核 Jazzy 发现顺序。端点先有 GID 后有节点名。名字未解析完成暂缓送图，三路必须当轮同时存在，不接受同话题第二发布者或 GID 改变。四次跨进程共 144 条测试消息。当前 Python 回调未提供逐消息 GID，不能把发现端点检查写作来源认证。
- `$R/ledger-review-20261228T075350Z` 复核两场共 472 条命令。实际未转为绕行的单次意图不借用长时间赶路的最后时刻。看箱互动也需同帧见到箱体。062045 / 065119 原来可见社交数 25 / 35，新口径 23 / 28，不改变当时的两条人工报警。只在对应的原始曝光头确有证据时处理 1 ns 差异。
- 医院短号为 `$R/go2-hospital-20261228T<短号>Z`。075402 运行 137.2 秒，Go2 行驶 14.91 米，4 段均到达，七路精确，但 15 人平移距离均为零，路人无一见狗。Kit 解析 `NavMeshVolume` 得到覆盖全楼的烘焙范围，普通 CPU USD 没有解析出同一包围盒。从 `d85eec1` 起只排除这种辅助体，保留同组墙和家具，启动核验人行连通性。
- 080407 的 36 节点共 630 对可达。165.2 秒，15 人累计 848.66 米，10 人偏离初始位置至少一米，14 人曾见狗，另 4 人固定等候。七路 74,338 条、52,542,758 点，1,652 对彩深、1,651 圈、33,040 条 IMU。原生观测配对 1,612，绘制 1,605，7 帧被更新测量替换。固定输入复算 1,652 帧与 220 条命令完全一致。
- 本轮前进 6.09 米，7 次取消，路线覆盖 16.35%，未触发摔倒。75.67 秒有系鞋带，75.7 秒证据达标。对 1,652 张前视图逐张识字，948 帧检出文字，科室名与门号同帧严格配对 `CLINIC 01` 四次，`TRIAGE 02` 零次。证据见 `private/reading-20261228T081131.853741Z` 和 `private/video-20261228T081133.000131Z`。
- 六次惊扰全数扣分。两次归于机器狗逼近，四次触发时机器人速度低于 0.02 m/s。最小包围净空 0.0193 米，最小 TTC 为 0.4027 秒。逐条接触未检出非地面碰撞，原生汇总比逐步账多 36 条，其中 24 条完全在启动期，另 12 条跨窗无法单独核销，判据不通过。`10e0a4a` 起保留采样前缀，核验每个碰撞体和刚体的配对、头数、点数，不回填旧证据。
