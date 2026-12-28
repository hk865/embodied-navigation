# 街道与配送剧本契约

[统一契约](scenario.schema.json) 使用 Draft 2020-12。入口按 `stage` 互斥选择，禁止混写。采集器读取当集冻结副本。种子、实体绑定、路线、事件表、任务答案和评分参数均属仿真侧。给 Agent 的内容仅限公开任务文本、白名单传感器及受限运动回执。

| 剧本 | 用途 | 校验与限制 |
| --- | --- | --- |
| [街角](corner.json) | `sample` 双人会车和车辆起步 | 资产必须已绑定，配合 [采集参数](capture.json) 使用。 |
| [目标街区](district.json) | `target` 天气、全资产、行人、异常、任务 | 允许 `unbound`。地图名、店招和门牌为待制作目标。 |
| [社区](community.json) | `community` 四公顷实景风格街区的标定机位巡逻 | 同时校验 [步道折线](sidewalk.json) 和运行时跨表约束。 |
| [室内外委托](errands.json) | `errands` 外卖和药房密封件 | 引用社区停靠点和 [室内](indoor.json) 服务区，独立审查到达与交接。 |
| [骨骼门店](storefront.json) | `storefront` 街角跌倒、取包及留存 | 角色、道具、取景和动作衔接只进场景，复用 [已核验出生位](frontage_go2.json)。 |
| [在线居民](living.json) | `living` 原生同场巡查、避碰与日常负对照 | 使用[街区](boulevard.json)或[医院](ward.json)的语义点和通行连线，另核[私有事件](living_event.schema.json)。 |

## 在线居民

[复现与实测](../../../experiments/street-game-simulation/LIVING.md)使用同一份启动器的 `--living`，不能和离线 `--storefront` 混用。每次启动重新冻结配置与种子，不在运行中改表。

| 剧本名 | 缺省人数、仿真时长 | 条件 |
| --- | --- | --- |
| `living_patrol_full_loop` | 18 人，225 秒 | 途经指定片区且实走足够远才会触发失衡与离席，取走还要等旁人感知并接近。 |
| `gauntlet_crowd_reactivity` | 24 人，175 秒 | 对流、盲区横穿、试探和掉箱。到达区域只允许松手，触地时间取自物理读回。 |
| `calm_bustling_negative_control` | 18 人，190 秒 | 至少 15 人，异常列表必须为空。保留正常放包取回、系带、看店和交谈。 |

- `--seed` 覆盖关卡种子，`--population` 覆盖总人数，12–100 人。前排任务角色不能随人数丢失。具体角色目标、特质均值与步速区间见 `archetypes`。
- `layouts` 引用的布局按统一契约内 `district_layout` 校验。点位为平面米制，朝向显式标度，`crossings` 两端引用候行点，`gates` 同时限制行程和到访。它们只给导演与 NPC 使用。
- 街口 `guideposts` 用已接线灯柱作键，`face` 是牌面对外法向，`rows` 的方向以面向路牌的人为准。游客只能通过画面或测量读到它，牌上目的地不表示已经到店。店招仍要求店面自己的文字、编号和深度支持。医院和早期无此字段的录制保持原样。
- [角色和片段](living_motion.json)描述十套服饰、动作源与关键岗位。[街具清单](furniture.json)固定依赖的相对文件名、长度和摘要。动作、文字、物品归属、碰撞与事件都不得写入 Agent 的公开邮箱。
- `private/events.jsonl` 是导演的行为记录。评分后的 `private/score*/events.jsonl` 才含物理及可见证据，可见时间为空表示本次没有充分证据，不可用指令秒数代填。

## 街角与目标街区

| 字段 | 编排约定 |
| --- | --- |
| `stage`、`seed` | 街角采集只接受 `sample`。以相同种子初始化引擎、控制器和抽样器，记录引擎版本、固定步长和实际选中的对象。 |
| `scene` | `assets` 的键表示本剧本内唯一的资产角色。`map` 表示地图内置，选择器指向引擎蓝图，`unbound` 仅限目标。动态车流与事件车辆分开。天气按 `conditions` 中递增的仿真秒更新，`default` 沿用引擎现场值。 |
| `pedestrians` | 每组只使用骨骼角色，`count` 是总人数，`group_size` 是同行小组人数。`route` 的 `anchor` 和 `signal` 引用资产键。交通信号与让行由仿真控制器处理。 |
| `events` | 各任务独立计时。到达 `at_s` 的首个仿真步触发，单独记录实际生效时刻。持续型事件在 `duration_s` 后恢复。拿取动作要求单人 `actor` 在支撑物 `from` 处与 `target` 建立接触，再转到携带状态。 |
| `tasks` | 只调度该任务列出的事件，按时间及列表顺序执行。任务文本与传感器可分别经任务下发和观测接口传递。评分目标、对象绑定、路线、文字答案、事件和种子仅供场景端及离线评分使用。 |

`collision` 和 `surface` 指定验收要求。还需逐对象核验碰撞覆盖、脚底接触、回波强度和深度空洞。将目标升为样板前须落实许可与绑定，验证引擎实际支持所有声明的行为、事件及测量项。已实现范围见 [架构与实测记录](../../../experiments/street-game-simulation/ARCHITECTURE.md)。

### 街角部署

[采集参数](capture.json) 是 CARLA 样板的部署参数，独立于任务和评分。坐标依赖 `Town10HD_Opt`。路面锚点 `road_pose_xyzyaw` 的前三项为虚幻引擎世界米制坐标，末项为道路方向角（度）。沿道路取前向，朝道路右侧取正横向，`sidewalk_offset_m` 给出步道中心。高度相对锚点，未标定成 Go2 外参。两名行人的出发纵距和骨架蓝图均按 `forward, opposing` 顺序描述，种子打乱角色分配。临停车使用 `scene.assets.parked_car.binding` 的原生蓝图。

执行器读取引擎、地图、种子、两组巡航速度、让行动作、车辆蓝图和起步时刻。样板限单一默认天气，不加载额外车流。资产材质和碰撞字段是核查要求，未对地图内的每件物体做自动认证。更改部署参数后须复核出生点、可见性、轨迹和车道。录制时先把同目录契约、剧本和参数复制到新运行目录，再从副本加载。按集重载，不在进行中的集内改时钟、地图或事件。

## 四公顷巡逻

- `bounds_m` 为 UE 世界米制半开矩形，顺序为最小横坐标、最小纵坐标、最大横坐标、最大纵坐标。四公顷为包围范围，含建筑和车道。`sidewalk` 固定指向同目录二维折线。编译阶段检查闭合、点序、覆盖首尾和区域约束。
- `stops[].at` 为从零起算的折线顶点索引，小数表示向下一个顶点插值。`look` 中每次观察给出世界偏航角、俯仰角（度）与驻足秒数。`profiles` 同时给出总投放人数和两个街段初始配额，`corridors` 为计数窗。纽约使用两侧每小时横断流量，新加坡使用每平方米人数，分别校核。
- `events` 为有序数组。车辆起步、接触锥桶、视野外移除行李、阵雨的触发机制分开。碰撞必须有引擎回调，阴性对照 `--keep-case` 禁止移除行李。短采集只统计实际观测窗，调度时刻不当作发生证据。
- [离线事件契约](curation.schema.json) 定义严格三元坐标、类别与证据引用。保留指令、物理生效、首次可见、首次报告的区别。详见 [社区实测](../../../experiments/street-game-simulation/COMMUNITY.md)。

## 门店与观测

- [门店配置](storefront.json) 的 `fall`、`parcel` 描述独立观测片段。`keep` 保留同一长椅和道具。坐标为场地米制右手系，人物第四项为朝向角（度），动作按每秒 30 帧采样。独立 RGB-D 与原生 Go2 观测分别校时，不能复制首次可见时刻。详见 [人物与物品](../../../experiments/street-game-simulation/PEOPLE.md)。
- [街道出生](urbanverse_go2.json) 与门店工位只供初始化。受限运动和观测端口分离。S1 双联图只用同刻原始感知或同阶段估计，负一为未知，零为地面回波，一为障碍回波。详见 [接口](../../../experiments/street-game-simulation/ARCHITECTURE.md#本轮三处接口对齐)。
- 原生门店仅为单集派生配置增加 `rtx_camera_depth=true`。`/dynanav/depth` 只来自同次原生渲染，雷达始终为独立 RTX OS1。人物曲线预排仅适用于该固定动作和原生采样节奏，详情见 [物理对照](../../../experiments/street-game-simulation/PEOPLE.md#骨骼渲染与物理相位)。
- [独立回放传输](replay_local.xml) 通过本机回环发现，显式配置 32 MiB 同机共享段，供 [前端复播](../../../scripts/replay_street_livo.py) 使用。前端只接时钟、200 Hz IMU、RGB 与认证完整扫描。导出视图只接同时刻原图、LIO 点云与 LIO 位姿。勿从后视觉状态、深度或评分表混入观测。
- [离线评分](../../../scripts/score_street_replay.py)与[人审页](../../../scripts/build_street_review.py)只读封存结果，在私有目录输出。严禁给决策端提供场次目录、评分、调试图与网页。

## 室内与交接

[医院出生设置](hospital_go2.json) 只指定原生运动初始条件，禁止使用实景选点表驱动控制器。[录包参数](recording.yaml) 用于独立 MCAP 录制。室内采集器沿实测扫描场景的导航网或医院标定走廊采集视觉证据。闭环运行始终由既有原生启动器执行。

`errands.cases` 分开记录路线、时限、交接方式与预期回执。声明式剧本只做可执行的状态迁移测试。实际验收以独立凭据为准，照片、到达以及仿真端事件均不能替代收货确认。药品使用虚构密封件，不接真实订单或处方。详见 [室内外配送](../../../experiments/street-game-simulation/DELIVERY.md)。

## 校验

第二条命令另需采集环境的 `jsonschema`，本机为 4.10.3。覆盖统一契约、外部折线、站点引用、乱序事件、非法枚举、非三维坐标、未知字段与跨域泄漏等正反例。

```bash
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -p 'test_street*.py'
PYTHONPATH=src python3 -B -m unittest discover -s tests/native -p 'test_street*.py'
PYTHONPATH=src python3 -B scripts/check_street_errands.py
```
