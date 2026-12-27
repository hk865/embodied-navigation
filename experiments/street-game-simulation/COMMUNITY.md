# 四公顷社区巡逻、导览与事件复查

2026-12-27 · [技术选型](ARCHITECTURE.md) · [入口与初始街角](REPORT.md) · [街角人物](PEOPLE.md) · [配送与室内](DELIVERY.md)

## 可以考什么

以 CARLA 0.9.16 自带的 `Town10HD_Opt` 为原型。原创任务借鉴开放世界中的交通、日程、视野外变化与跨圈记忆。地图、角色均取自有出处的仿真资产。**这里的 4 公顷是 200 × 200 米的包围区**，含建筑和车道，未声称有 4 公顷可通行人行道。纽约和新加坡是人流条件，底图不代表两地实景。

- 低机位 0.65 米，目标巡航速度 1.25 米/秒。13 个站点、14 次定向观察，含美术馆、橱窗、门牌、酒店、取餐点和复查。每集一圈，979.884 米，878.800 仿真秒，首尾水平间距 0。路线由 [步道折线](../../configs/simulation/street/sidewalk.json) 编译，不能用作 Agent 导航图。
- [社区剧本](../../configs/simulation/street/community.json) 用同一个 [Draft 2020-12 契约](../../configs/simulation/street/scenario.schema.json)。`stage=community` 区分于街角与目标剧本。严格约束停靠表、人数档、取样走廊、步道和数组事件，外部折线及跨表关系由 [编译器](../../src/embodied_navigation/simulation/street/patrol.py) 复核。
- 机位用 `ApplyTransform` 沿标定路径移动。能验证传感器取样、动态遮挡、记忆复查及检测链，不能由机位的穿行推断 Go2 通过率、交互因果或避碰能力。相同种子下采集对照，不改导航策略。
- 导游基准给“带我看美术馆并指认入口，再找 707 号门牌”等自然语言目标。以看见、读对、门店绑定、实际到达、同伴跟随和等待分别打分。禁止输入图层名、路线、标牌答案和对象位姿。
- 事件记录只描述时空证据与不确定性，如“上圈有行李，本圈原位空，离开过程不可见”。分授权领取、移位、视野外缺失、临时遮挡和疑似异常。不能仅由物品消失或人员经过认定犯罪。身份、意图、违法性均不由仿真标签下结论。仅使用虚拟人物，留存事件窗、时间戳和证据摘要，人工复核后再作处置。

## 人口和人流的区别

4 公顷 = 0.04 km²。用城市平均人口密度乘 0.04，可作居住量级参照。[美国人口普查局人口钟](https://www.census.gov/popclock/) 的 2025 城市表，洛杉矶 8,223.0、纽约 28,569.4 人/平方英里，分别折合约 127、441 人。[新加坡统计局](https://www.singstat.gov.sg/find-data/explore-data-themes/population/population-and-population-structure) 2026 年全岛 8,332 人/km²，折合约 333 人。楼层、就业、旅游和时段改变实际户外占比，不能把上述人口数直接全放上人行道。

| 标定 | 资料、单位与口径 | 当前表现 |
| --- | --- | --- |
| 纽约 | [NYC DOT 双年行人计数](https://data.cityofnewyork.us/Transportation/Bi-Annual-Pedestrian-Counts/cqsj-cfgu) 和 [说明](https://www.nyc.gov/html/dot/downloads/pdf/bi-annual-ped-count-readme.pdf)。保留 2026 年 9 月前 100 个编号点的正有效样本各 99 项，含 70 号绿道，未纳入单列桥梁。对两个时间窗分别取中位数。早 1,037 / 2 = 518.5、晚 3,673 / 3 = 1,224.33 人次/小时。只代表样点与时段 | 晚档 146 人，北、南窗各预置 14 人。横断线双向 135 + 125 次，折 1,065.09 人次/小时，低 13.0%。早档为待测配置 |
| 新加坡 | [Yuen 与 Chor，1998，表 1](https://www.scribd.com/document/478734578/singapore-pedestrians)，[文献索引](https://trid.trb.org/View/539994)。Raffles Place 约 3,000 m²，历史高峰与晚间参照 0.052、0.016 人/m²。并非当年普查或全岛实时街流 | 办公档 164 人，北、南窗各预置 31、24 人。均值分别 0.0402、0.0392 人/m²，单窗峰值 0.0500。区域尺度和统计时间不同。晚档待测 |

标定窗是两条 100 × 6 米的名义人行带，分别位于 UE 世界 y ∈ [2,8)、[33,39)，x ∈ [−20,80)。断面计数用 x=30，跨线后 y 落入该窗就计一次，两侧求和除以时长。面密度分母含设施占地。均值、峰值、断面流量、唯一人数分列。下轮应按现场人行带净面积、路口信号周期和驻留时长标定，至少多随机种子给区间。保留当前负偏差，避免用同集事后调参再报验收。

## 实采对照

每个目录均在 `$R` 下。各集 `bag/` 为六路 ROS 2 MCAP，10 Hz，每路 8,789 条，含 960 × 540 RGB、米制深度、相机内参、32 线 XYZI、IMU 与时钟。全部按采集源审计。CARLA 行人走导航网，含街段停留、再出发与一般路人，8 辆交通管理器车辆另加 1 辆事件车。未验证逐人遵守红灯、手工编组或 ORCA 避碰。

| 条件 | 采集目录及代码 | 私有事件导出 | MCAP 字节 / 激光点 |
| --- | --- | --- | --- |
| 办公档、视野外移除 | `patrol-20261227T073338.003129Z` · `006d6c4` | `curation-20261227T081200.264435Z`，7 条 | 17,526,963,412 / 149,764,953 |
| 同种子、保留物品 | `patrol-20261227T080832.442072Z` · `fe76509` | `curation-20261227T081643.068176Z`，6 条 | 17,546,429,681 / 149,767,050 |
| 纽约晚档、保留物品 | `patrol-20261227T080056.166630Z` · `e884ab4` | `curation-20261227T081256.749625Z`，8 条 | 17,474,829,938 / 149,758,919 |

| 指标 | 办公两集 | 纽约晚档 |
| --- | --- | --- |
| 移动超过 2 米 / 结束活跃 / 区域内平均 | 164 / 156 / 155.59 | 146 / 136 / 136.26 |
| 人车接触回调归并后的片段 | 3 | 5 |
| 行人对机位最近中心距离 / 进入 0.6 米次数 | 0.0717 米 / 22 | 0.0443 米 / 16 |
| 每帧最近行人 TTC 有限值 P05 / 小于 1 秒比例 | 0.652 秒 / 4.04% | 0.971 秒 / 2.66% |
| 有限 TTC 频数，分界 0、1、2、5、10 秒及以上 | 355、343、846、956、2,803 | 234、225、596、660、2,834 |
| 无穷 TTC 占比 / 处于近距的总时长 | 39.66% / 11.4 秒 | 48.24% / 6.4 秒 |

- 根据 [统计实现](../../src/embodied_navigation/simulation/street/patrol_metrics.py) 用相邻两帧相对速度和当前距离解首次接触。首帧无速度。人车接触按实体对及一秒间隔合并，零冲量也保留为回调证据。控制器退出、后续实体消失与接触单列，禁止据此推断受伤或将其余退出强归因于碰撞。
- `patrol-survey-20261227T070803Z` 保存地图、16 处横道资料、支撑采样、`footing.py` 和 `path_test.py`。0.25 米格距，沿轨迹距非候选栅格中心最近 0.707 米。该栅格据地图类型粗分，不能证明足端支撑或机身扫掠安全。
- `showcase-20261227T091732Z/paired.json` 逐元素比较办公档两集。机位、行人二维位置、车辆、锥桶、时间戳、帧号和雨量完全一致，含缺失位置掩码。行李自索引 800 起不同，逐帧雷达点数最多相差 100。最早一集没有行人高度列，未对其宣称三维相同。相同随机种子不承诺 GPU 图像逐字节一致。

## 事件物理时刻与首次可见

- 车在 2.0 秒发令，3.1 秒平移达到 0.25 米。对比基准深度，车体区域内至少 32 个采样点变化超过 0.10 米，首个证据亦为 3.1 秒。4.3 秒接触锥桶，共 5 条回调归为一段，锥桶平移 3.012 米。阵雨 245 秒调度、246 秒首次非零，峰值 65。不能把接触回调或降雨系数当作相机可见证明。
- 办公档 80.0 秒视野外移除行李。旧位置 15 米内投影 9 × 9 个采样点，去重后用实际深度和仓库自由射线审计。首个原位空证据在 863.9 秒，42 条穿透旧位置、39 条被遮、0 条命中。864.0 秒又被遮，864.1 秒恢复。相隔 783.9 秒是**观察空档**，不可算作模型检出时延。完整拿取动作另见 [Isaac 分场实测](PEOPLE.md)。
- 私有 [可见性核算](../../src/embodied_navigation/simulation/street/visibility.py) 用旧物体锚点和机位真值判定可评窗口。在 314 个候选观测中，办公移除组为在场 159、原位空 141、不可见 14。同种子留存组为 300、0、14，纽约留存组为 313、0、1。它们是评分参考。
- 另走纯传感器链，`sensor-evidence-20261227T074030Z/{sg,control,ny}/` 保留 `front.mp4`、抽帧、`detections.json` 和 `ray-review.json`。每集开始 10 秒全帧，此后 1 Hz，共 969 张。首尾各取 6 个整秒帧，Grounding DINO Tiny 找黄色行李，使用首帧目标核心区、ORB 与雷达配准及原始深度复核。移除组起点 81 条命中，873–878 秒 6 帧均为 0 命中、63–65 条穿透。两个留存组首尾都是 81 条命中。远处小框误检不足以证明原位仍有行李。
- 办公与纽约各取 879 个整秒 RGB 做 CPU RapidOCR，`read.json` 可复核 404、707、MUSEUM、JEWELERS、Hotel、SALE 等读数。未做跨街区识别率与带客任务验收。相机输入不提供文本清单。

### 对接四维台账

[导出器](../../src/embodied_navigation/simulation/street/curation.py) 按 [事件契约](../../configs/simulation/street/curation.schema.json) 写私有 `events.jsonl`。严格三维 `xyz_m`，CARLA 按 [x,−y,z] 转右手米制，Isaac 保持原系。保留 `anchor` 说明它是物体原点、最后位置、人体髋关节还是观测站。两座场景原点不同，不能把数值相近的坐标关联为同一个对象。

| 字段 | 约束 |
| --- | --- |
| `movability` | `static_structure / movable_furniture / articulated_part / dynamic_agent / unknown`。可手提小包没有家具类别，保留未知 |
| `optical_trust` | `solid / transmissive_glass / specular_mirror / unknown`，普通物体按标注类别计，非回波材料认证 |
| `ghost_kind` | `sky_nan / disputed / dynamic_residue / mirror_virtual / other`。无鬼影标注为 `null`，不能把事件自动标成鬼影 |
| `floor_id,room_id` | 地面室外用整数 0 和 `outdoor`。独立室内场次按各自楼层与服务区编号 |
| `sim_time_s,physical_effect_s,source_stamp_ns,frame_index` | 前两者均是实际状态转换秒。社区及单机位动作相对首帧计时，原生 Go2 相对仿真零点计时。另存原始纳秒与零起帧号，原生为物理步索引 |
| `first_visible_s,visible_evidence_ref` | 首次深度证据。无证据时两者均空，保留 `visibility` 原因 |
| `first_reported_s,evidence_ref,severity` | 检测报告缺席留空，原始证据可定位到帧。`info / warning / critical` 是本地约定 |

社区导出在 `3d5c020` 重读首个办公档包，`curation-20261227T100547.769019Z/private/events.jsonl` 与上表首行 7 条逐字节一致。原生 [七路审查](PEOPLE.md#原生七路与四维事件) 的 `private/tracks.npz` 位于对应评分目录，`sensors#` 引用对应采集目录里的原始话题与头时戳。两类目录不能向运行期工具提供评分信息。

独立核验 `contract-check-20261227T104239Z` 覆盖三个社区包与四个原生门店包，27 条事件通过模式、三维坐标、时刻、编号与文件哈希检查。10 条有首见证据，全部未接收 Agent 报告，检出时延缺测。四种人流配置各编译为 8,789 帧，路线累计 979.891 米。实际三集采样点间折线各 979.884 米，转角插值造成微小差异。

本分支 `git grep -n FourDCurationLedger -- src tests` 无实现。按主控提供的字段预留离线对应关系，未跨分支执行。运行时 `label_4d_entity`、`flag_map_ghost`、`log_4d_event` 和 `query_4d_events` 只能使用观测与估计地图。**严禁将本表灌入上述工具**。评分端待 Agent 轨迹封存后再按时间、估计坐标对齐和证据匹配，分别统计提前报告、漏报、错误归因与首次可见后时延。

## 复跑

按 [安装说明](REPORT.md) 准备发行包、对应 Python 客户端及 Jazzy。在仓库根执行，`ROS_SETUP` 指向 Jazzy 的 `setup.bash`。每次保留独立四端口和数据目录。完整单圈预检按未压缩上限约 36.1 GiB 留空间，三组请逐集检查，不能在卷满时换盘写入。先用短录制检查连接。

```bash
source .env.local
export PROJECT_DATA_ROOT
source "$ROS_SETUP"
export PYTHONPATH="src:$PYTHONPATH"
R="$PROJECT_DATA_ROOT/embodied-navigation/runs/street-game-simulation"
findmnt -T "$R"
df -h "$R"
python3 -B scripts/run_street_patrol.py --profile sg_office --seconds 12
python3 -B scripts/run_street_patrol.py --profile sg_office
python3 -B scripts/run_street_patrol.py --profile sg_office --keep-case
python3 -B scripts/run_street_patrol.py --profile ny_evening --keep-case
SG="$R/patrol-20261227T073338.003129Z"
python3 -B scripts/export_street_events.py "$SG"
python3 -B scripts/render_street_views.py "$SG/bag" --indices 0 43 2437 4410 8730
```

`SG` 示例指向保留的整圈样本。新机器取刚才打印的整圈目录。处理 `SIGINT` 或 `SIGTERM` 后检查 `manifest.json` 与 `server.log`，中断记录不得补算完整一圈。双联图原样本在 `bev-20261227T080558.067741Z`。占据层与闭环动作边界见 [接口表](ARCHITECTURE.md#接口与真值隔离)。
