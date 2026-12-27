# 外卖、代购与药房密封件

2026-12-27 · [选型](ARCHITECTURE.md) · [社区巡逻](COMMUNITY.md) · [门店人物与物品](PEOPLE.md) · [配置入口](../../configs/simulation/street/README.md)

## 如何定义完成

“到门口”“拿到正确订单”“完整送达授权人”分别验收。面向没有机械臂的 Go2，设计锁闭载物舱，由人装卸。药房任务只涉及虚构授权订单、药师放行的密封包和交接凭据。没有接入处方、支付、医疗建议或实际供药。商户、餐柜、药师与收件人是独立回执源，不能由导航端自行签发。

[任务表](../../configs/simulation/street/errands.json) 与 [审查器](../../src/embodied_navigation/simulation/street/errands.py) 在本机完成 **21 个剧本、179 个信号**的状态迁移自验。9 个预期交付、3 个退回、3 个隔离、4 个拒绝、1 个等人、1 个仍在返回。这里统计的是契约中的预期结果。**实体收货与业务签收未验收**，无实测签收率。

| 类型 | 各场次的独立变量 | 剧本名及预期终态 |
| --- | --- | --- |
| 室内餐食 | 厨房到起居区本人签收、办公室前台授权代收、复式楼上等候 | `home_lunch`、`office_meeting`、`stairs_supper` 交付 |
| 街区及楼下交餐 | 按店招取餐到酒店、餐柜授权并关门、改约电梯厅核验 | `market_to_hotel`、`locker_delivery`、`lobby_collection` 交付 |
| 通路受限 | 电梯外无人接、上下层断开后取消并退餐 | `lift_wait` 等人、`stairs_disconnected` 退回 |
| 出餐异常 | 饮料泄漏、订单不符 | `spilled_drink` 隔离、`ticket_mixup` 拒绝 |
| 药房正常流程 | 窗口到前台本人、已授权代购到住宅入口、排队并给横穿者让行 | `pharmacy_counter`、`authorized_purchase`、`clinic_queue` 交付 |
| 身份与通路 | 收件人不符、超时、不可用电梯 | `wrong_recipient`、`missed_window` 退回，`blocked_lift` 返回中 |
| 运输异常 | 封签破损、温控器报警，均由药师接管 | `broken_seal`、`cold_alarm` 隔离 |
| 窗口拒绝 | 未授权替代、缺货、药师未放行 | `refuse_substitute`、`unavailable`、`staff_denied` 拒绝 |

上述为实验规则。实际医疗服务场景须另行审查当地供应和交付主体资质，参阅 [新加坡 HSA 电子药房资料](https://www.hsa.gov.sg/other-regulations/retail-pharmacy-licence/supply-of-registered-therapeutic-products-through-e-pharmacy/) 与 [美国 FDA 购药提示](https://www.fda.gov/consumers/consumer-updates/how-buy-medicines-safely-online-pharmacy)。

### 保管与交接

1. 顺序为取件地点到达、订单授权、厨房或药师放行、封签核对、人员装载、舱门锁闭、按序到达、收件资格核验、实际收件。餐柜走授权和关门。药房仅允许本人交接。受阻未解除时到达回执无效。退款、选药、替换、开锁和开电梯均不在运动接口内。
2. 过期、取消或收件授权不符后保留实物，返回原交付方并取得回收凭据。安全报警使交付暂停，需原交付方确认接管。无人接收、超时未归还和隔离待接管均不得算交付。拍照、语义目标识别、`waypoint_reached` 不可充当收件凭据。
3. 单集外部 JSONL 由调用方提供，逐行仅允许 `order_ref`（当前取剧本键）、`sim_time_s`（单笔起始后的秒）、`signal`、唯一 `evidence_ref`，且仅 `nav.arrived` 附带 `checkpoint`。禁止加入明文身份、联系方式与药品信息。跨引擎时上层保留顺序、换场凭据、交付时限和局部时钟映射。不能直接拼接轨迹、估计地图或 SLAM 时钟。
4. 核对 [Draft 2020-12](../../configs/simulation/street/scenario.schema.json) 和阶段合法性，拒绝乱序、重复凭据、错单、终态后继续签收等。现有核对仅检查引用字符串与状态序列。生产端的签名、内容校验、防跨运行重放和独立实物传感器仍待建设。任务文本按需下发，`timeline`、`expected`、服务区锚点留在编排与评分端。

```bash
export PYTHONPATH="src:$PYTHONPATH"
python3 -B scripts/check_street_errands.py
python3 -B scripts/check_street_errands.py --case pharmacy_counter
python3 -B scripts/check_street_errands.py --case pharmacy_counter --receipts "$RECEIPTS"
```

前两条输出 `contract_only`、`physical_execution=false`。最后一条仅在有外部来源的单集回执文件时运行，输出 `observed_receipts`，缺失阶段不会从剧本填补。自验收据为 `$R/showcase-20261227T091732Z/errands.json`。

## 室内实采

以下目录相对 `R=$PROJECT_DATA_ROOT/embodied-navigation/runs/street-game-simulation`。每帧同索引 `rgb/*.png` 与 `depth/*.npy`，960 × 540、10 Hz、相机高 0.67 米。单集 `route.mp4` 是无声预览，`frames.json` 含深度统计，`private/poses.npy` 仅供评分。室内外摘录在 `showcase-20261227T091732Z/indoor.mp4`。

| 服务场景 | 采集目录 | 帧 / 路径长度 | 实际边界 |
| --- | --- | --- | --- |
| 住宅 | `indoor-20261227T073623.423638Z` | 202 / 7.556 米 | 同层 |
| 办公区 | `indoor-20261227T073640.719043Z` | 217 / 11.320 米 | 实扫窗面有破损和空洞 |
| 复式 | `indoor-20261227T073651.683824Z` | 317 / 19.821 米 | 导航网路径上升 3.000 米 |
| 电梯候梯区 | `indoor-20261227T073706.167309Z` | 96 / 1.218 米 | 静态门，未乘梯 |
| 断开楼层负例 | `indoor-20261227T073712.407329Z` | 0 | `disconnected`，无终点图像 |
| Isaac 医院 | `indoor-20261227T074008.379151Z` | 170 / 7.859 米 | RTX 彩深逐帧渲染，最差有效深度 85.10% |

前五项基于 `006d6c4` 及每集冻结的开发差异，医院为干净 `cb85517`。[HM3D](https://aihabitat.org/datasets/hm3d/) 使用已有获许可研究副本，无语义网格输入，按导航网逐步核验，四条通路共 832 帧，最大单步残差 0.0252 米以内。资产名见 [实景表](../../configs/simulation/street/indoor.json)。服务区是研究任务赋予的角色，不代表扫描方提供了餐厅资质、办公用途或窗口营业状态。此组只验证独立机位观察，关闭物理。楼梯、可动门、载物振动和连续跨门重定位仍须在可交互碰撞场景中验证。

从仓库根执行。预先指定 `HABITAT_PYTHON`、`HM3D_ROOT`、`ISAAC_SIM_ROOT`。本机 Habitat 为 Python 3.9.19。HM3D 目录应含 `val/`、`hm3d_annotated_basis.scene_dataset_config.json` 及对应 `.basis.glb` 和 `.basis.navmesh`。

```bash
source .env.local
export PROJECT_DATA_ROOT
D="$PROJECT_DATA_ROOT/embodied-navigation"
R="$D/runs/street-game-simulation"
findmnt -T "$D" && df -h "$D"
for room in flat office duplex lift split
do
  PYTHONPATH=src "$HABITAT_PYTHON" -B scripts/run_street_indoor.py "$room" --hm3d-root "$HM3D_ROOT" || break
done
PYTHONPATH=src python3 -B scripts/prepare_street_assets.py hospital
PYTHONPATH=src "$ISAAC_SIM_ROOT/python.sh" -B scripts/run_street_indoor.py hospital
```

## 原生四足、定位、运动接口

[街道启动器](../../scripts/run_street_go2.py) 调用既有 [原生壳](../../scripts/run_dynanav_native_exploration.sh)。医院、街道分场运行，按照 [原生探索规程](../../.agents/skills/dynanav-explore/SKILL.md) 只从已观测 RGB、点云和后视觉估计选点。未给控制器导入标定机位路线。原生控制维持 PCT → SCAN → RouteTracker → MoE-CTS，未改策略或前端源码。以下所有轨迹真值和接触在结束后读取。

| 地点及代码 | 医院 `172eeb0` | 街道 `abdffca` |
| --- | --- | --- |
| 运行目录 | `go2-hospital-20261227T082444Z` | `go2-urbanverse-20261227T084928Z` |
| 仿真秒 / 控制循环墙钟秒 | 217.215 / 292.06 | 186.415 / 244.92 |
| 航点到达、终止 | 4/4，另有一次独立右转超时。序号 6 停车 | 5/5，序号 6 停车 |
| 请求上限 / 水平峰值，米每秒 | 0.50 / 0.544 | 0.50 / 0.548 |
| 最大倾角 | 9.48° | 10.62° |
| 基座水平累计 / 后端累计 / 估计净位移，米 | 22.210 / 21.454 / 0.436 | 24.770 / 24.113 / 0.264 |
| 关键帧 / 回环 | 119 / 11 | 102 / 2 |
| 已观测网格，平方米 | 64.83 → 209.60 | 101.79 → 438.61 |
| LIO 等戳配对 / 点云体素数 | 1,777 / 744,136 | 1,568 / 622,702 |
| 时钟与 IMU 各自条数 | 43,440 | 37,280 |
| RGB 与内参各自条数 | 2,171 | 1,864 |
| 雷达与完整扫描各自条数 | 2,170 | 1,863 |
| MCAP 字节 | 4,375,167,282 | 3,106,973,883 |

- 两次均有停车接收、停车完成、`capture_exit=0` 和清理回执。两份摘要中非支撑物接触为空。原生接触配置 `contact_contract_validated=false`、`body_contact_report_only=true`，未做全面碰撞安全认证。水平峰值为实际基座运动，可能超过前进指令上限。
- 0.05 米格距的已观测面积来自局部采样时刻的高度图，含障碍，不能解释为自由空间或整栋覆盖率。体素数对应同场 LIO 记录器，按 `cloud/summary.json` 复核。估计净位移取首末有效后视觉估计，不能替代总里程、闭环误差或对齐后的 ATE。
- 医院序号 3 的 `TURN_RIGHT` 请求 −0.55 rad，实际约 −0.202 rad，误差 0.348 rad，原生返回 `yaw_ttl_expired`。1,095 个转向控制步中 755 个因 `rotation_space_stale` 保持，28 个等待当前测量图，1 个空间不可用。未放松净空或超时条件。另起新航点前重新检查当前观测。
- `native/capture/multiwaypoint05_overview_and_rgb.mp4` 为调试双机位。`sensors/` 只录六路，未录 RTX 深度。`audit.json` 逐源核验时间、载荷有效性、点云指纹与完整扫描证书。消息头为仿真采样时刻，包索引为接收墙钟，比较用消息头。时钟与 IMU 200 Hz、前视 512² 与 32 线 RTX OS1 10 Hz。这两份原始包[独立复播](REPORT.md#移动长包)获得 3,955 组同戳观测。按[初始五秒对齐](REPORT.md#离线轨迹精度)给出三维位置误差。未执行 2A–2D 全套算法对比。

### 原生复跑

先按 [街角说明](REPORT.md) 导入数据根和 Jazzy。显式指定安装目录 `ISAAC_SIM_ROOT` 以及空闲域。已有两份构建缓存可复用，新机须按 [原生启动器](../../scripts/run_dynanav_native_exploration.sh) 和 [SLAM 接线](../../configs/simulation/dynanav/README_LIO.md) 先建兼容二进制。

```bash
source .env.local
export PROJECT_DATA_ROOT ISAAC_SIM_ROOT
source "$ROS_SETUP"
export PYTHONPATH="src:$PYTHONPATH"
D="$PROJECT_DATA_ROOT/embodied-navigation"
R="$D/runs/street-game-simulation"
SCAN_PREFIX="$D/build_cache/dynanav_scan_ca754ab_20261120T163007Z/install"
LIO_PREFIX="$D/build_cache/dynanav_complete_scan_20261110T231145Z"
common=(--scan-prefix "$SCAN_PREFIX" --lio-prefix "$LIO_PREFIX" --speed 0.50 --domain 87)
python3 -B scripts/run_street_go2.py "${common[@]}" --seconds 260
```

- 上例为交互式医院。街道另加 `--urbanverse "$READY"`，`READY` 是 [准备入口](PEOPLE.md#从资产到原生录包) 打印的已验证目录。确认独占域、盘符、空闲量、场景 SHA、启动器和录包消息支持后，观察 `launcher.log`、`recorder.log` 与 `native/lifecycle.log`。
- 第二终端的 `RUN` 指向本次打印目录下的 `native`。按 [规程](../../.agents/skills/dynanav-explore/references/native-interface.md) 采集并实际查看当前前视、本地及全局实测云四视角、相关高度层及估计位姿。用 `StreetGo2(Path(RUN) / "capture")` 的 `read_observation`、`submit_goto`、`submit_turn`、`submit_cancel`、`submit_stop`，或既有航点客户端。无新鲜位姿及自由空间依据时保持等待。禁止从历史轨迹、场景或本报告复制坐标发动作。
- 停机用 `PYTHONPATH=src python3 -B scripts/explore_waypoint_client.py stop --run-dir "$RUN/capture" --wait --timeout 20`。核对匹配接收、末端停车、退出与进程清理。只作驻足回归可使用 `--seconds 45 --observe-until 23`，不另发航点。默认 `recorded` 只确认录包，停车与运动须看独立字段。
- 重新审计时在独立终端加载 Jazzy 和扫描消息，`EPISODE` 指向采集根目录。启动器已自动执行录包核验。手动复核不覆盖旧收据。

```bash
source "$ROS_SETUP"
export AMENT_PREFIX_PATH="$LIO_PREFIX/install/ros:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="$LIO_PREFIX/install/ros/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="src:$LIO_PREFIX/install/ros/lib/python3.12/site-packages:$PYTHONPATH"
python3 -B scripts/audit_street_native_bag.py "$EPISODE" --motion
```

### 医院失败样本

四集复查保留在 `isaac-survey-20261227T083137Z/go2-hospital-*.json`。按源重新核对，早期目录名和旧脚本只作追溯。

| 目录 | 负结果与处置 |
| --- | --- |
| `go2-hospital-20261227T074133Z` | 236.915 秒，基座 21.237 米，5/6 航点到达，序号 5 返回 `planner_goal_support_unobserved`。首轮缺 390 相机、579 点云、347 完整扫描，排除出完整回归集。后续独立录包进程使用既有 UDP 接收配置 |
| `go2-hospital-20261227T075559Z` | 125.615 秒，10.731 米，3/3，包完整。35.885–49.060 秒与垃圾桶、49.130–51.880 秒与玻璃门有接触记录，不能按无碰撞成功处理 |
| `go2-hospital-20261227T081755Z` | 185.015 秒，16.295 米，4/4，运动预算用尽，未确认停车。旧摘要遇缺失结束字段报错。修正后用 `recovery.json`、`private/reaudit.json` 单列完整包与失败终止 |

## 连续配送尚缺的工程环节

按门店、楼栋和楼层建立可交互的同一物理世界。把门扇、门禁、升降厢、装载舱和载荷惯量装成有接触和传感器的实体。门前重定位、进出电梯、信号中断、人员让行和断网恢复须独立验收。务必先验证同一次运行从到店、放行、装载、锁闭、跨门、收货到返航的原始记录，再计算按时交付率、漏交率、误交率、退回闭环率与风险分布。
