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

资产按哈希复核，已有完整副本会复用。本机可取 `U="$R/urbanverse-ready-20261227T092734.427898Z"` 和 `BK="$R/living-bank-20261228T044646.363404Z"`。动作库按 `living_motion.json` 指纹约束，跨角色模型或动作修订须重建。许可范围沿用[人物资产核查](PEOPLE.md#资产与动作机制)与[官方条款](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/common/licenses-isaac-sim.html)。Rivermark 街具取自 Isaac 6.0 的 Outdoor 环境，保存依赖清单和散列，收据 `assets-20261228T033713.281858Z`。自拟招牌、编号、配色和编排用于研究，未打包分发源角色、游戏地图或动作文件。

```bash
python3 -B scripts/run_street_go2.py --domain "$DOMAIN" --isaac-root "$K" \
  --scan-prefix "$SC" --lio-prefix "$LIO" --urbanverse "$U" --bank "$BK" \
  --living calm_bustling_negative_control --population 24 --speed 1 \
  --seconds 50 --observe-until 32
```

- 选择未占用的 ROS 域，保留启动器的独占检查。去掉 `--urbanverse "$U"` 进入室内。驻足只检验交互、采集、停车与负对照。未发出运动指令时不会从钟表时间生成巡逻进度。
- 移动时去掉 `--observe-until`，修改 `--living`，取关卡默认时长或显式传 `--seconds 240`。对 `T` 即启动器打印的目录，使用[当前代观测和航点接口](../../.agents/skills/dynanav-explore/references/native-interface.md)，请求路径为 `$T/native/capture`。必须收到同序号回执。终止须另核停车和进程清理。默认 PCT 与 SCAN，既有 `NAVIGATION_BACKEND=native_route` 指定原生路线跟随，后者需要独立观察与抢占。速度参数为命令上限。
- 决策只能读本轮传感器、实测估计与受限回执。默认 `livo_post_vio`，可显式选 `--backend-pose`。点云仅用同源同戳 LIO 位姿。禁止把估计来源混用或把后端校正误当作点云自动回写。运动开始前的地图、布景坐标、私人录像与地图真值均不得参与选点。
- 为 Agent 单独挂载白名单输入。模型人格、出生位置、锚点、事件、接触、全身姿态与评分都在仿真进程或私卷。主机同一用户可读的整个运行目录不构成权限沙箱。不得把配置、日志、私卷、原生命令行、仿真位姿和人审结果挂入决策容器。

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
