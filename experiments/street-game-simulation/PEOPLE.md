# 原生街角人物、物品与 Go2 同场观测

2026-12-27 · [架构](ARCHITECTURE.md) · [四公顷巡逻](COMMUNITY.md) · [移动闭环与配送](DELIVERY.md)

本页记录预排动作的分场基线。在线应激、同场物理步、摔倒施救和移动重访见[活体巡查](LIVING.md)。

优先看[原生七路与四维事件](#原生七路与四维事件)的同机位彩深、雷达与 IMU。复现见[从资产到原生录包](#从资产到原生录包)。

## 三类实测分开看

同一份 UrbanVerse 派生街景和同一份动作层有三条证据链。① 固定相机按每秒 30 帧保存 RGB 与轴向深度。② 重开场景，以每步 5 毫秒在 PhysX 检查随动碰撞。③ 独立启动原生 Go2、MoE-CTS、RTX OS1、IMU、RGB、FAST-LIVO2 和建图后端，人物与实测机器人传感器同场运行。第三条只驻足观察，**未发前进命令，不代表已经验证闭环避人**。原生移动另有 5 个到达航点的独立街区实测。

数据相对 `R=$PROJECT_DATA_ROOT/embodied-navigation/runs/street-game-simulation`。人审视频 `showcase-20261227T091732Z/people.mp4` 左右机位按同一动作的片段时间并排，分别 30、10 Hz。展示源自实采，两个机位分次运行，未在原生录包内合成深度。最后一段是取包与保留两组原生相机及私有回波对照。

| 片段 | 固定机位目录，含物理复播 | 早期六路目录，含 `sensors/` 和 `audit.json` |
| --- | --- | --- |
| 模拟药房门前跌倒、起身 | `people-fall-20261227T092753.554224Z` | `go2-urbanverse-20261227T092844Z`，均为 `e45906e` |
| 长椅取包并转身携走 | `people-parcel-20261227T092303.829239Z` | `go2-urbanverse-20261227T092351Z`，均为 `00c591c` |
| 原位留包，角色空手站立 | `people-keep-20261227T092457.082089Z` | `go2-urbanverse-20261227T092619Z`，均为 `00c591c` |
| 一键复跑跌倒 | 复用上方跌倒动作层 | `go2-urbanverse-20261227T093443Z`，`7679e43` |

## 资产与动作机制

- [安装器](../../scripts/prepare_street_assets.py) 固定 UrbanVerse 训练集修订和 SHA-256。Isaac 6.0 官方 S3 先验清单 SHA-256，后核长度及单件或分片 ETag。取 [角色、骨架和动作](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/People/MotionLibrary/HumanMotionLibrary.usd) 304 文件、1,195,403,497 字节，医院连 HDR 624 文件、1,090,627,278 字节，训练街区归档 563,456,000 字节。核验目录依次为 `assets-20261227T083326.494668Z`、`assets-20261227T083332.623625Z`、`assets-20261227T083339.790349Z`。
- UrbanVerse 出处与改动见 [架构](ARCHITECTURE.md#isaac-原生街景实测)。医院根目录附 CC BY 4.0，使用 NVIDIA Hospital 与 `SM_MedicalBag_01a` 作为缩放道具。本机 `PACKAGE-LICENSES/isaac-sim-assets-LICENSE.txt` 指向 NVIDIA 条款。人物资产按 [Isaac 许可](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/common/licenses-isaac-sim.html) 和 [附加材料](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/common/license-isaac-sim-additional.html) 限于本地研究，未取得角色、动作单独再分发授权。不将匿名可读理解为允许转售或公开打包。原版和烘焙人物均不进 Git。
- [重定向](../../src/embodied_navigation/simulation/street/rigging.py) 用 [Omniverse 动画重定向](https://docs.omniverse.nvidia.com/extensions/animation-retargeting.html) 和本机 `isaacsim.replicator.agent.core` 自带米制参考骨架。区分以米、厘米存储的两套动作库。把 81 关节片段真实烘焙至每人 101 关节，保留根位移，要求动画关节顺序与骨架一致。四个成人模型名、片段来源和哈希保存在 `private/summary.json`。
- [跌倒场景](../../src/embodied_navigation/simulation/street/storefront_cast.py) 使用商务人物原始步幅、工作人员招手后转为警觉、访客 `FallForward` 失衡与起身。步行者 284 帧髋部净移约 9.39 米。按变形网格最低点修正地面穿透，跌倒允许腾空。此为动画驱动的运动学碰撞，未建自由摔倒、受伤模型或人际施力仿真。
- [取包场景](../../configs/simulation/street/storefront.json) 采用双手膝高取物与携带转身两段动作，以右脚为交接锚点，15 帧关节四元数插值。包体约 27.2 × 18.4 × 14.0 厘米，初始中心高 0.769 米，放在原长椅上。第 81 帧双手中点与道具中心差 1.48 毫米，随后按手位移与掌间朝向携带。未验证抓握力、摩擦或开袋取物。保留组相同长椅、机位和物品，人物改为空手驻足。
- [分段凸包](../../src/embodied_navigation/simulation/street/body_collision.py) 按变形权重归入躯干、手足等 16 段。凸体每段最多 32 支撑点、60 三角面。运动学刚体设在父 Xform，仅隐藏子碰撞网格。抽样各段网格顶点到凸包外侧平面的 P95，最差段约 3.88 厘米，不能推断所有部位完全贴合。
- PhysX 复播每 0.1 秒从上方分别向当时头部和起点投射垂线。跌倒组 3 人各 95/95 命中本人分段，取包人和对照均为 81/81。取走道具直接命中 74/81，其余 7 次先打到俯身人的头部，末次原位已空。留包组 81/81 且原位始终命中。只证明被抽查部位随动，接触是否合理还需独立测力。

## 四维与感知证据

记录 `private/{tracks.npz,events.jsonl,physx.json,depth_matches.json}`。前两组固定相机各 284、244 帧，保留对照 244 帧，原生 1280 × 720。抽查图见跌倒 `rgb/00099.png`、取包 `rgb/00120.png`。首个已观察的状态转换作为生效时间。将变形表面投到真实深度图，去重后至少 25 个像素在 2 厘米内支持该表面才记首次可见，截断在下一状态之前。表面可见不保证人能正确分类。

| 事件与阈值 | 生效 / 首次可见，动作秒 | 同帧支持像素 |
| --- | --- | --- |
| 头部离地小于 0.65 米且髋低于 0.45 米 | 2.933 / 2.933 | 552 |
| 恢复至头部高于 1.35 米且髋高于 0.78 米 | 7.067 / 7.067 | 661 |
| 包裹中心上升至少 0.08 米 | 3.033 / 3.033 | 175 |
| 包裹水平移动至少 0.80 米 | 4.667 / 4.667 | 311 |
| 保留对照 | 无事件 | 无 |

固定视角按 [四维事件契约](../../configs/simulation/street/curation.schema.json) 导出，`first_reported_s` 均空。原生场景将动作层平移 10 秒，供估计器初始化。不得直接沿用固定机位的首次可见秒数或将重定向的指令时刻当作 Go2 检出时刻。

### 原生七路与四维事件

当前入口在门店模式额外记录 `/dynanav/depth`，沿用原始 RGB 的相机、内参和采样时刻。光学深度为 512²、32FC1 米制轴向距离。核对两次渲染绑定、同一渲染事件、源帧和袋内彩深内容指纹。标定、原生束时、时钟和完整扫描认证照旧，**深度不回投为雷达输入**。此前六路录包仍可单独回放，缺同机位光学深度，不能填入这张表。

原生采集与离线导出均为 `3d5c020`。下表列 UTC 时间后缀，目录在 `$R/go2-urbanverse-20261227T<采集>` 与 `$R/curation-20261227T<评分>`。四集各 5,640 条 IMU 与 5,640 条时钟，282 组彩深和内参，281 对原始点云与完整扫描。四集均通过源包对账、驻足结束和停车检查。

| 条件 | 采集 / 评分 | MCAP 字节 | 物理生效 → 首次有表面支持，原生仿真秒（支持像素数） |
| --- | --- | --- | --- |
| 跌倒、起身 | `100438Z` / `100605.730277Z` | 719,622,276 | 12.940 → 13.000（119），17.055 → 17.100（150） |
| 提包、离开 | `100603Z` / `100716.309242Z` | 590,808,826 | 13.030 → 13.100（57），14.650 → 14.700（61） |
| 人在原处，包留椅上 | `100713Z` / `100824.259256Z` | 592,359,958 | 无转换，包水平和竖直最大位移均为 0 |
| 跌倒复跑 | `100821Z` / `100934.182953Z` | 719,530,975 | 物理、可见时间和对应像素数均复现 |

- [独立核验器](../../src/embodied_navigation/simulation/street/native_curation.py) 复查七路收据和 SHA-256。从 `native/capture/scene_bodies.jsonl` 取 PhysX 已完成的物理步，要求 200 Hz 连续、逐步对齐本体离线评分流。阈值同上。取 1,298 个头部主权重顶点或 5,269 个包体局部顶点，用**实测刚体位姿**投到同戳相机。限浮点转换误差 1 纳秒，不向相邻帧借点。头部用蒙皮局部近似，手部或背景也可能在误差带内。初始物理行在 0.020 秒，时间原点为原生仿真零点。
- 留包组仅 4/282 帧达到 25 像素门槛。取走组 25/282 帧达到门槛，水平最大移距 4.883 米，最高抬起 0.666 米。18–21 秒两组均无足量包体深度支持。**不可见不能证明已取走**。表中时间差是可观测性结果，`first_reported_s` 均为空。取件和持有不证明所有权或犯罪。
- 限离线人审的 `physical-20261227T094903Z/native.mp4` 直接配对三集内的原始彩深消息，8.0–20.9 秒各 130 帧，完整解码 390 帧。原图 `fall-rgb-135.png` 和面板 `fall-135.png` 取自同一条 13.5 秒消息。场地仍有过曝、静态白色立牌和远处低细节几何。另见 [FAST-LIVO2 独立复播](REPORT.md#原生录包独立回放)。

### 骨骼渲染与物理相位

批次 `physical-20261227T094903Z/manifest.json` 绑定各组源、脚本和输出。相同店前视角取 [10.2,19.4) 秒，92 帧，离线按 5 毫秒步长改变**比较对象**的物理姿态取样时刻。深度以去重支持像素逐帧取平均。雷达按各束原始开火时刻和最近的 5 毫秒本体真值将点转到世界系，统计距头部参考顶点 2 厘米内的回波总数。负偏移表示匹配较早的物理姿态。局部慢动作段可有平坦或多峰，不能从数值反推绝对同步误差上界。

| 对照 | 原时戳深度支持 / 平均值最高处偏移 | 原时戳雷达支持 / 总数最高处偏移 |
| --- | --- | --- |
| `38026cd`，物理逐步采样，Kit 预更新 | 67.8 / −75 毫秒 | 910 / −65 毫秒 |
| `f81a1a1`，仅骨骼渲染队列预排 100 毫秒 | 127.1 / +5 毫秒 | 1,394 / +15 毫秒 |
| `3d5c020`，预排 90 毫秒 | 127.4 / −5 毫秒 | 1,479 / +5 毫秒 |
| 同配置复跑 | 127.4 / −5 毫秒 | 1,484 / +10 毫秒 |

[动作分层](../../src/embodied_navigation/simulation/street/native_skin.py) 仅复制预制的 `/Motions`，在 200 Hz 父层偏移 1,982 个时间码。原始动作层的物理、包体和场景仍偏移 2,000 个时间码。前 5,500 步髋、头刚体记录四组逐字节相同。原生 IMU、束时、位姿和相机头时戳不改。该补偿来自本机固定编排、10 Hz 渲染与 5 毫秒物理步的对照。适配动态响应式角色或更改硬件时须重新标定，禁止用未来决策或后续真值预演实时反应。

另测 [OpenUSD 蒙皮烘焙](https://openusd.org/release/api/_usd_skel__a_p_i__intro.html)。`3b8b4bf` 继承绑定导致人物二次形变，`e7468ce` 解除后仍为 −75 毫秒。额外渲染一次的 `0d5195e` 在 0.295 秒触发完整扫描身份或时序检查，中止并保留失败。`6956c06` 只提前提交舞台时刻仍为 −95 毫秒。均未降低雷达准入条件或用于最终事件成绩。

### 早期六路与复现范围

| 原生片段 | 仿真秒 | IMU / RGB / 完整扫描 | MCAP 字节 | 估计净移，米 |
| --- | --- | --- | --- | --- |
| 跌倒 | 28.215 | 5,640 / 282 / 281 | 511,440,130 | 0.0242 |
| 取包 | 28.315 | 5,660 / 283 / 282 | 447,796,496 | 0.0212 |
| 留包 | 28.115 | 5,620 / 281 / 280 | 444,897,343 | 0.0227 |
| 跌倒复跑 | 28.215 | 5,640 / 282 / 281 | 511,445,836 | 0.0235 |

- 四次均为 200 Hz 惯导、10 Hz 相机、10 Hz 原生 32 线扫描。另三路为对应时钟、内参与原始雷达。各路同源逐帧对账成功。0.50 米/秒为请求上限，前进指令峰值为零，落地及驻足时实际水平峰值 0.126–0.133 米/秒，基座累计约 0.079 米，最大倾角 7.15° 以内。各次后端采纳 13 关键帧、零回环，未观测到非地面接触，保持原生“仅报告”规则。序号 1 停机，终止停车、采集退出和进程清理均核对。驻足未计算探索覆盖。
- 录后证据位于 `showcase-20261227T091732Z/`。在 `returns.py` 保留每束 `t` 和 `ring`，用最近的 5 毫秒物理位姿把观测投到场地，仅供评分。`surface.py`、`posture.py` 在最近的 30 Hz 动作帧测回波与人物蒙皮顶点的距离。阈值 5 厘米。这是已知几何的支持数，不能报告为行人检测准确率。
- 以人行道高度为零，跌倒前 7–10 秒、低位 13.2–14.3 秒、恢复后 18–21 秒，人体附近回波的高度 P95 为 1.526、0.301、1.516 米，对应 3,040、2,371、8,068 点。另存 `go2-urbanverse-20261227T092844Z/matches.json`。
- 两组均用取包动作的人体表面作核对，排除距包裹 0.08 米以内、世界高度低于 0.96 米的点。18.1–21 秒离场后，取包组 29 次扫描共 1,109 点，留包组相同位置为 0。侧后方包体受遮，两个窗口都没有明确的包裹独立回波，不能据此判定物品归属。
- [实体雨篷](../../src/embodied_navigation/simulation/street/storefront_sign.py) 用 DejaVu Sans Bold 排印虚构 `TIDELINE PHARMACY` 和 `27`，经过实际透视与遮挡。RapidOCR 1.4.4 逐帧看原始 RGB。固定机位同配置复演 `people-fall-20261227T092533.493011Z` 两项严格同帧 284/284。**首轮有效 Go2 机位** 282 帧，分别严格匹配 46、200，同帧 31。只忽略空白及大小写且要求独立文本框时分别 243、200，同帧 200。其余含竖线误识、两框合并。保留原始 `ocr.json`，无人工修字。该例未测其他字号或夜间招牌。
- 复跑逐组比较 `native-pair.json`、`variability.json`。1,410 组 `native_state64`、IMU 记录、扫描头时刻完全相同。281 次扫描原始点云指纹无一相同。以相同扫描头、线号与束时匹配 6,191,486 对，输入各 6,238,776 / 6,238,862 点。点位差中位数 1.53 毫米、P95 为 11.64 毫米、P99 为 34.53 毫米、最大 15.78 米，0.217% 超过 10 厘米。RGB 完全相同 0/282，8 位通道平均绝对差 0.721。分开报告可复现的物理状态与有差异的观测，不能假定同种子像素完全一致。

### 关键失效样本

`go2-urbanverse-20261227T091852Z` 六路完整、已停车，动作未随物理时间正确推进，排除出动态验收。独立探针 `time-old-092141` 复现物理 20.02 秒时渲染时间仅为 2.01 秒。只修正时间后 `time-pre-092116` 的头部射线仅 131/200 命中，末次起点仍有碰撞。拆分隐藏网格和父刚体后 `time-parts-092201` 为 200/200，末次起点命中路面。

[原生舞台入口](../../src/embodied_navigation/simulation/dynanav/capture/scene.py) 仅在舞台声明 `animationClock=physics` 时，于每个原生 10 Hz 传感器周期前一物理步执行 [Timeline](https://docs.omniverse.nvidia.com/kit/docs/omni.timeline/latest/omni.timeline/omni.timeline.Timeline.html) 时间对齐，不增物理步。动画子层 30 Hz，父层按每秒 200 个时间码定义，偏移 2,000 个父层时间码。原生 `scene_animation` 实录提交时钟与读回值的最大偏差为 0。传感器重采样、曝光相位、渲染延迟和首次可见仍须单独判断，不能用时间对齐替代。原生控制器与 FAST-LIVO2 内核无改动。

## 从资产到原生录包

按下面顺序在仓库根执行。需本机同系 Isaac 及内置重定向扩展、Python 3.12、NumPy、SciPy、Pillow、DejaVu、jsonschema、FFmpeg。先指定 `ISAAC_SIM_ROOT` 和 `ROS_SETUP`。只在同一套 Isaac 版本和已核对的资产清单上验过。冷装资产及三集建议至少留 13 GiB，另备 Isaac 安装和构建缓存。下载器检查已有文件并跳过相符内容。每次运行都新建结果目录。

```bash
source .env.local
export PROJECT_DATA_ROOT ISAAC_SIM_ROOT
D="$PROJECT_DATA_ROOT/embodied-navigation"
R="$D/runs/street-game-simulation"
findmnt -T "$D" && df -h "$D"
for kind in urbanverse people hospital
do
  PYTHONPATH=src python3 -B scripts/prepare_street_assets.py "$kind" || break
done
PYTHONPATH=src "$ISAAC_SIM_ROOT/python.sh" -B scripts/prepare_street_urbanverse.py
```

查看打印出的 `urbanverse-ready-*` 目录，确认 `verified`、38 条射线与 4 个落球通过。下方变量给本机留存样本。新装时替换为上一步打印的目录，`TAKE` 也须与同一街景配对。独立彩深脚本每集约占 1.2–1.5 GiB，正常约 35–45 秒。

```bash
READY="$R/urbanverse-ready-20261227T092734.427898Z"
for action in fall parcel keep
do
  PYTHONPATH=src python3 -B scripts/run_street_people.py "$action" --urbanverse "$READY" --isaac-root "$ISAAC_SIM_ROOT" || break
done
```

原生同场驻足一条命令即可。下面先初始化 Jazzy 和本机既有的两个构建前缀。留存取包、保留样本使用的街区是 `urbanverse-ready-20261227T084914.329894Z`。该早期街区仅核准了车道出生位。新生成的双工位街区可直接运行三集。

```bash
source "$ROS_SETUP"
export PYTHONPATH="src:$PYTHONPATH"
TAKE="$R/people-fall-20261227T092753.554224Z"
python3 -B scripts/run_street_go2.py --urbanverse "$READY" --storefront "$TAKE" --isaac-root "$ISAAC_SIM_ROOT" \
  --domain 87 --seconds 45 --observe-until 23 --speed 0.50 \
  --scan-prefix "$D/build_cache/dynanav_scan_ca754ab_20261120T163007Z/install" \
  --lio-prefix "$D/build_cache/dynanav_complete_scan_20261110T231145Z"
```

`--observe-until` 只按新鲜 `livo_post_vio` 的估计时刻提交一次停机。未取得估计不得改读真值，保留原生预算上限。结束后检查 `bag_complete`、`observation_confirmed`、`parking_confirmed` 及 `native/lifecycle.log`。示例复跑在 23.1 秒发出，接收序号 1、动作代次 1。若有意改为交互实验，去掉驻足参数，按 [原生运动接口](DELIVERY.md#原生复跑) 处理。手动中止只操作当前前台任务，不按进程名批量终止。数据不能直接传给 Agent，只读挂载传感器目录或调用观测端口。

### 封存后只读导出

先按上文设置变量、载入 Jazzy。留存示例与自行复跑的目录不可混用。离线读取已实测的原生消息，另启独立 OpenUSD 解释器取局部表面，不启动机器人。先检查 `audit.json` 和 `native/lifecycle.log`。不向导航进程挂载 `private/`、`native/capture/` 或整个审查目录。

```bash
LIO_PREFIX="$D/build_cache/dynanav_complete_scan_20261110T231145Z"
EPISODE="$R/go2-urbanverse-20261227T100438Z"
export AMENT_PREFIX_PATH="$LIO_PREFIX/install/ros:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="$LIO_PREFIX/install/ros/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="src:$LIO_PREFIX/install/ros/lib/python3.12/site-packages:$PYTHONPATH"
python3 -B scripts/audit_street_native_bag.py "$EPISODE" --motion
python3 -B scripts/export_street_events.py "$EPISODE" --isaac-root "$ISAAC_SIM_ROOT"
```
