# 街道仿真实验选型与接线

2026-12-28 · 本地实验 `exp/street-game-simulation`，父提交及建支时与本地 `main` 的共同祖先均为 `20019d7`。非商用科研。下文的“实测”仅指列出收据的项目。

[在线人群与原生巡查](LIVING.md) · [分场验收与负例](REPORT.md) · [逐帧复查](REPORT.md#逐帧复查) · [4 公顷社区](COMMUNITY.md) · [门店人物与物品](PEOPLE.md) · [室内外配送](DELIVERY.md) · [剧本](../../configs/simulation/street/README.md)

## 决策

选 **Isaac Sim 做 Go2 物理闭环与 SLAM**，配合 **CARLA 做四公顷人流、交通与任务对照**，用已有 HM3D 室内实扫验证跨房间视觉与连通性。单卡分场运行。共用任务、事件和计分定义，各自冻结资产、外参、时钟和坐标系。`6a9c2ad` 之后的[三种原生闭环关卡](LIVING.md#移动重访与负对照)在同一物理世界中实测移动、密集穿行与正常日常，覆盖 15–100 人。下表保留早期分场基线。四公顷统计和百人同场是两个实验。

| 优先级 | 落地路径 | 现在能证明什么 | 扩大投入的条件 |
| --- | --- | --- | --- |
| 1 | Isaac 6 + UrbanVerse / Hospital + 人物库 | [原生 Go2 走街道 5/5、医院 4/4](DELIVERY.md#原生四足定位运动接口)，另有一次独立转向超时。原生 OS1 和 200 Hz IMU 实录。[五集复播](REPORT.md#原生录包独立回放)共 4,681 组估计。[移动段离线评分](REPORT.md#离线轨迹精度)后视觉三维位置均方根为街道 8.50 毫米、医院 6.40 毫米。[同场驻足观测](PEOPLE.md)，可见步行、挥手、跌倒、拿包和转身 | 移动时的让人、抢占与碰撞因果，门、电梯和载货接触，长程地图一致性 |
| 2 | CARLA 0.9.16 + 低机位传感器架 | [街角](REPORT.md#街角实测)双人错身及临停车切出，每集六路各 120 帧。[社区](COMMUNITY.md)完成三圈独立采集，单圈 979.884 米、146 或 164 人，有同种子保留对照 | 人流与实测口径标定，信号过街、群体避碰及盲区。运动学机位只作离线观测 |
| 3 | CARLA 1.0、离线 SimReady 导出或实拍重建 | 官方支持范围与迁移成本预研 | 同一批路线在纹理、行人、深度/反射、显存和帧延迟上实测获益才替换 |

### 本机与证据位置

- Ubuntu 24.04.4，Core Ultra 7 265KF，20 逻辑核，内存 62 GiB，初查可用 46 GiB。单卡 RTX 5070 Ti，驱动 580.196.07，`nvidia-smi` 初查占用 1,769 / 16,303 MiB，显示 CUDA 13.0 驱动能力。
- `findmnt -T` 和 `df -h` 核对项目卷为独立 NVMe 分区、ntfs3，804 GiB，开跑前可用 181 GiB。主目录分区余 236 GiB。以下记 `D=$PROJECT_DATA_ROOT/embodied-navigation`，`A=$D/runtime_assets/street`，`R=$D/runs/street-game-simulation`。新下载的 CARLA 发行包和街道资产、原始数据和录像均在数据卷。含复播与对照，资产约 41 GiB、运行目录约 129 GiB，余约 12 GiB。一次全圈预检需约 36.1 GiB，目前应先扩容。不得改写到其他盘。
- `VERSION` 为 `6.0.1-rc.7+release.42383.32955d8d.gl`。本地扩展 `isaacsim.ros2.bridge` 5.1.2、`isaacsim.replicator.agent.core` 1.6.8、`omni.anim.navigation.core` 110.1.4。系统 Python 3.12.3，Jazzy 环境下已导入 `rclpy`、`rosbag2_py`，`ros2 bag list storage` 列出 mcap、sqlite3。
- 本机以 `ls` 核查扩展目录，实际命中行为库与导航扩展。旧教程中的 `omni.anim.people` 未命中，对照 [6.0.1 人物行为配置](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/action_and_event_data_generation/ext_replicator-agent/ext_isaacsim_replicator_agent_configuration.html)。样板使用该扩展的参考骨架和 Kit 动作重定向，未实测整套行为树。3DGS 训练另行离线部署。首次场景预检曾发生 [Kit 转储上传](REPORT.md#异常与数据边界)，当前入口关闭上传和旧转储补传。

## 三类路线与许可核查

| 路线和来源 | 资产、人和事件 | 传感器、复用与限制 | 许可及证据 |
| --- | --- | --- | --- |
| [CARLA 0.9.16](https://github.com/carla-simulator/carla/releases/tag/0.9.16) · UE4.26 | Town10HD 街区、交通灯、交通管理器、天气、骨骼行人，支持[逐骨查询](https://carla.readthedocs.io/en/latest/tuto_G_control_walker_skeletons/)。转身、拿取和跌倒需另验动画及接触 | [RGB、深度、IMU、射线雷达](https://carla.readthedocs.io/en/latest/ref_sensors/)，32/64 线可设。单步点云为场景快照，强度模型以距离/大气衰减为主，玻璃与逐束畸变不宜当标定真值 | [代码 MIT、CARLA 自有资产 CC BY、UE 单独条款](https://github.com/carla-simulator/carla/blob/0.9.16/README.md#licenses)。保留 CARLA 项目、版本、作者、链接与改动记录，外部素材分查 |
| [CARLA 1.0](https://carla.org/2026/11/17/release-1.0/) · UE5.8 | 恢复经典城镇、动态天气和地图分层。早期 0.10.0 只有部分地图与光照能力 | 新相机、原生 ROS 2、神经重建有吸引力。需复测 API、GPU 预算、行人和深度一致性 | [Ubuntu 包](https://github.com/carla-simulator/carla/releases/tag/1.0) 实查 14,097,432,298 B，约 13.13 GiB，未跑。选旧线样板为锁定地图、客户端和较小下载 |
| [Isaac + UrbanVerse](https://huggingface.co/datasets/UCLA-VAIL/UrbanVerse-Training-Scenes-Sim-Ready) | 375 份训练场景，保留真实街道视频启发的结构，布局为生成变体。原生 USD 支持替换碰撞、人物、道具 | 最大限度复用已有机器人、传感器、原生控制与 ROS 时钟。静态 USD 另加行为图、车流、OCR 纹理 | 卡面 CC BY 4.0，逐物保留出处。Isaac 组件和资产分别按 [NVIDIA 许可](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/common/license-faq.html) 核对 |
| [SimReady](https://docs.omniverse.nvidia.com/simready/latest/) / Rivermark | 规范可表达语义、物理与非视觉属性。Isaac 官方 S3 的 `Isaac/Environments/Outdoor/Rivermark/rivermark.usd` 可匿名读取 | 对象列表约 11.74 GB，含工具与缩略图，入口仅 2,858 B。需逐材质、逐物确认。备选整街资源 | [资产额外条款](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/common/license-isaac-sim-additional.html)。[UrbanVerse 道具](https://huggingface.co/datasets/UCLA-VAIL/UrbanVerse-SimReady-Validated) 可供补齐，卡面 CC BY 4.0 |
| [MetaUrban](https://github.com/metadriverse/metaurban) | 人行空间和社交避碰值得对照。小示例约 500 MB，[示例代码](https://github.com/metadriverse/metaurban/blob/main/metaurban/examples/tiny_example.py) 为静态环境 | 单独的模拟栈，ORCA 需编译。复用人流配置、比较行为分布，转换 USD 及 RTX 标定要另做 | 代码 Apache-2.0，完整资产另需注册/密码，未下载 |
| [UE City Sample](https://www.fab.com/listings/4898e707-7855-404b-af0e-a505ee690e68) | 城市、Mass AI、MetaHuman、车流。动画内容丰富 | ROS 时钟、四足、雷达、真值隔离需自行联调，大场景先切块 | 免费领取须核对 Fab/Epic 与逐物跨引擎使用权，本次不迁出 |
| [Unity AWSIM](https://github.com/autowarefoundation/AWSIM) | 交通、地图、交通场景编排强 | ROS 2、相机、IMU、雷达已有，四足接触、深度和人物需追加 | 项目代码 Apache-2.0，自有资产 CC BY-NC，Unity 与其他资产另计 |
| [Godot 与 Kenney 城市包](https://store.godotengine.org/asset/kenney/starter-kit-city-builder/) | 快速原型，风格化，现成几何和人物达不到本任务验收门槛 | 引擎开放，需另接 ROS、扫描、碰撞、人群与渲染标定 | 引擎 MIT，示例模型 CC0，仅调研 |
| 实拍街区 + [3DGS](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/LICENSE.md) + 碰撞网格 | 静态外观逼真，动态物需从底图去除、另行实例化 | RGB 用已标定新视角渲染，LiDAR、深度、接触共享对齐三角网与传感材质。防止漂浮点、双影和穿墙 | 原版实现限非商用研究，街摄授权、隐私脱敏、训练/测试视角须分查 |

CARLA 接入分三步。① 运动学代理只检验观测与脚本。② [0.9.16 的 SimReady 导出器](https://carla.org/2025/09/16/release-0.9.16/) 在有编辑器、资产许可和源码工程时离线烘焙静态图层，另存道路、信号和人流锚点，重建导航网、碰撞与传感材质，不能假定发行包可无损导出行为。③ 若双引擎联仿确有收益，Isaac 独占机器人动力学与传感器，CARLA 只推进交通。固定时钟屏障，Isaac 每 10 个 5 ms 子步对齐 1 个 50 ms 交通步，交通状态只进仿真端。丢步整集标无效，先量化跨引擎轨迹、接触和遮挡误差。

[传统 ROS 桥](https://carla.readthedocs.io/projects/ros-bridge/en/latest/ros_installation_ros2/) 文档列 Foxy，不能直接推断本机 Jazzy 已兼容。0.9.16 同时提供原生 ROS 2。样板采用 Python 原生回调 + Jazzy 的顺序写包器，避免全世界对象和绝对 TF 混入回放。后续切实时发布必须保留相同白名单，只有一个时钟发布者。

## Isaac 原生街景实测

选自 UCLA-VAIL / Liu 等的 [UrbanVerse 训练集固定修订](https://huggingface.co/datasets/UCLA-VAIL/UrbanVerse-Training-Scenes-Sim-Ready/tree/0a818e0711a49c71f25a6fd58c5822003ebaf785)，`Asia_Turkey_Istanbul_walk_04_Cousin_12`，CC BY 4.0。实取 563,456,000 B，SHA-256 `8f4604126e051a8eda3df85a41a6ec83da6059723dc3761fe8910c671d5bf631`，解包 288 文件。仅供本地研究，发布时附作者、许可、版本与以下派生改动。

1. `$R/urbanverse-20261227T063832Z` 保存归属、下载脚本和 USD 审计。OpenUSD 0.25.11 实开 `World0.usd`，Z 向上，1 米/单位，包围盒约 42.32 × 51.94 × 8.56 米。35 层，906 个图元，19 网格共 762,898 面，0 合成错误。离线解析有 7 个未解项，包括 Kit 内置材质标识、3 个 MDL 与 2 个 PNG。详见 `dependencies.json`、`binding.json`。
2. 19 个网格声明启用碰撞。另有 21 个共面碰撞平面和 15 个运动学刚体。原场景 `/Visuals/RayCaster` 含 187 个调试点，传感器加载前须显式停用。
3. `$R/isaac-20261227T064107Z` 用仓库的 `start_simulation_app` 实启无头 RTX，采集 4 组 1280×720 的 RGB 与 `distance_to_image_plane`。原版车道发黑，日志出现 8 条贴图解析警告。检查 `Concrete_Rough.mdl` 发现同时引用了 `./textures` 和 `../textures`。
4. `$R/isaac-textures-20261227T064422Z` 的 `prepare.sh` 在**副本**内令 `SubUSDs/materials/textures` 指向 `../textures`，`render.py` 在会话层停用 `/Visuals`，四视角重拍。上述警告降为 0。前视路面区域 `[580:700,320:800]` 的 RGB 均值从 0 升至 229.55，标准差从 0 升至 8.48。四对深度矩阵逐元素相等。初测仍有局部过曝和白色立牌。样本只有两栋楼。
5. [派生街区](../../src/embodied_navigation/simulation/street/urbanverse.py) 在覆盖层将 `/World` 预设为 Xform，停用 21 张重叠平面、调试标记和 3 个无绑定的失效材质模板。原件保留。`$R/urbanverse-ready-20261227T092734.427898Z` 校验所有子文件、别名与出生设置，38 条射线通过，其中 37 条直达地面、1 条先命中停车。4 个落球通过。只对这些点成立，玻璃、反射与接触仍需专项验收。
6. 新部署按[从资产到原生录包](PEOPLE.md#从资产到原生录包)执行。动作层对齐物理时钟，角色采用真实蒙皮骨架与分段随动凸包。早期街道移动与同场驻足为独立运行。在线居民改用[实时骨骼和社会反应](LIVING.md#同一物理世界的七个环节)，复用同一动捕和角色资产。诊断与终止失败样本详见 [报告](REPORT.md)。

以下仅供复核早期四视角贴图差异，使用保留脚本与数据。先把 `ISAAC_SIM_ROOT` 指向本地安装，从仓库根执行，每次复拍到新目录。

```bash
source .env.local
export PROJECT_DATA_ROOT
R="$PROJECT_DATA_ROOT/embodied-navigation/runs/street-game-simulation"
out=$(mktemp -d "$R/isaac-check-XXXXXXXX")
cp "$R/isaac-textures-20261227T064422Z"/{prepare.sh,render.py,cameras.json} "$out/"
git rev-parse HEAD > "$out/base"
git status --porcelain -uall > "$out/status"
bash "$out/prepare.sh" && PYTHONPATH=src "$ISAAC_SIM_ROOT/python.sh" -B "$out/render.py" > "$out/isaac.log" 2>&1
```

### 资产获取与容量

- 本机原件 `$A/urbanverse/Asia_Turkey_Istanbul_walk_04_Cousin_12/World0.usd`。在新数据卷按[固定归档](https://huggingface.co/datasets/UCLA-VAIL/UrbanVerse-Training-Scenes-Sim-Ready/resolve/0a818e0711a49c71f25a6fd58c5822003ebaf785/Asia_Turkey_Istanbul_walk_04_Cousin_12/scene.tar)下载、对照上方哈希，解到同名目录。不得移动单个 USD 脱离 `SubUSDs`。
- 商业街推荐 [CraftBench](https://huggingface.co/datasets/Oatmealliu/UrbanVerse-CraftBench) 的十字路口、施工丁字路和长椅集。卡面 CC BY-NC 4.0，匿名请求返回 401，需权利人登录确认共享资料。批准后执行下列命令。十字路口约 2.31 GB，另两个包约 2.42 和 1.04 GB，解包再留同等空间。大规模 [100K 道具集](https://huggingface.co/datasets/Oatmealliu/UrbanVerse-100K) 单独授权，不与开放训练集混用。
- Isaac 官方 [人物资产根](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/People/MotionLibrary/HumanMotionLibrary.usd) 匿名可读，动作库列表 194 项约 444 MB，`F_Business_02` 目录约 37 MB。已按依赖实际取得 1.195 GB 人物与动作、1.091 GB 医院及照明。[清单和转载边界](PEOPLE.md#资产与动作机制)分资产核对。

```bash
hf auth login
asset="$PROJECT_DATA_ROOT/embodied-navigation/runtime_assets/street/craft"
hf download Oatmealliu/UrbanVerse-CraftBench --repo-type dataset \
  --revision 9505c3a3315cbb3e973bf4f30ba5047d187b6e88 --include 'scene_10_*/*' --local-dir "$asset"
cd "$asset/scene_10_cbd_cross_intersection_diverse_obstacles"
tar -xf Collected_export_version.tar
test -f Collected_export_version/export_version.usd
```

## 剧本、人物与任务验收

[统一契约](../../configs/simulation/street/README.md) 按 `stage` 区分 `sample / target / community / errands / storefront / living`。街角、社区与店面各有真实样本。`errands` 的 21 个委托只验信号顺序与保管责任，室内实际采集另计。`district.json` 的 26 个资产角色、30 名行人、12 辆车、9 个事件、5 项任务是完整街区目标。统一在集边界重读、校验、冻结并重启时钟，未实现运行中修改物理场景。

- **人物**。样板通过原生 `WalkerControl` 驱动骨骼角色。相向接近时各向自身右侧让行，迎面者降低巡航速度，错身后回中。记录双脚相对躯体位移、中心间距和纵向顺序变化。该检查可拒绝整人平移，不能单独排除滑步。人审需回看脚底触地段速度、转身角速度、重心变化与手臂提物约束。
- **规模化人群**。[社区实现](../../src/embodied_navigation/simulation/street/population.py) 已使用 CARLA 导航网、分区配额、驻留与再出发，`set_pedestrians_cross_factor(0.0)`。该分场的结伴、近场避让、注意延迟与锚点容量仍有限。原生 [living](../../configs/simulation/street/living.json) 由人格、受限感知、场景点和局部互惠避碰驱动，有独立的实测与复播收据。人行灯红时在等待区排队，绿灯且冲突车流让行再穿越，已上斑马线者继续清空。盲区切出者从遮挡物后真实走出。交通管理器固定种子，逐灯复核轨迹。
- **动作**。已验证行走、站立、招手、跌倒恢复、拿取和携物转身。[动作层](../../src/embodied_navigation/simulation/street/storefront_cast.py) 复用原始根位移，按手足接续，随动碰撞另用射线复核。后续用 `routines`、`triggers` 编排多人日程。动作库的 `MoveJog/Dodge/Sit` 等须另验过渡、脚锁和速度，摔倒、抬手和手提只证明运动学，未验施力。
- **街道**。逐项绑定十字路口、路缘、坡道、台阶、斑马线、护栏、站台、橱窗、玻璃镜面、街树、垃圾桶、长椅、快递柜、围挡、灯和停靠车。静态碰撞网格对照渲染深度，活动物拆凸体并记录质量、摩擦和接触。角色按骨段或关节代理校核贴合度，内部碰撞代理不替代人物网格。测玻璃正斜入射、镜像、树叶、水面、车漆和逆反射标牌的深度空洞、回波率与强度，按距离、角度、昼夜、雨雾分桶，天气渲染不自动代表传感噪声。
- **文字**。已从 CARLA 原始图读到 707 等门牌。另将 `TIDELINE PHARMACY` 和 27 实际渲染到虚构门店雨篷，原生 Go2 机位两项同时整框精确匹配 31/282 帧。应补相似店名、同名不同门牌、多语言、夜间发光和反光条件，按字符像素高度、距离、视角分桶。答案和目标坐标留在评分端。
- **事件**。排队→发令→物理生效→结束/撤销，每步写时间和原因。倒箱/桶用冲量和姿态阈值，泄漏用扩张液面及湿滑材料区，施工需实际移入可碰撞围挡。拾取须手部接触、解除支撑、随手运动并离开原视野。车停与切出按实测速度/位移判定，反光事件改变光源、视角或材质。每条事件保存前后观测窗口和可见性，失败触发单列，禁止把发令当检出。

| 任务 | 冻结条件与对照 | 离线计分 |
| --- | --- | --- |
| 高密度穿行 | 同一路线，空街、独行、结伴、突然切出 | 成功率、耗时、让行、最小间距、碰撞、TTC |
| 店招找店 | 只给文字指令，禁地址查询和带标签地图，换视角与光照 | 文本精确率、门牌绑定、目标到达、误店率 |
| 围挡与玻璃 | 固定起终点，分别改变封路和镜面 | 重规划时延、绕行长度、碰撞、跟踪丢失 |
| 三圈巡逻 | 区分拿走、遮挡、未观察，跨圈保持地图版本 | 事件召回、检出延迟、存在性、带帧证据问答 |
| 3DGS 审计 | 保留原生采集图和独立留出路线，禁止用训练视角或合成补帧代测 | 静态/动态遮罩分列 PSNR、SSIM、LPIPS、深度 RMSE、残影。轨迹 Online 与 Final 分列 |

完整评测另存估计/真值两条时间轴。碰撞按实体对从分离到接触计一次，跨帧持续接触合并。水平圆足迹近似下，用相对位置、速度和半径和求 `||p + tv||² = r²` 的首个非负根，已相交取 0，静止或远离且未相交记无穷。按每帧最近风险报有限 TTC 直方图、P05、低于 1 秒占比及无穷比例，车辆再用定向包围盒复核。任务成功率分母为全部计划集，另报中断、触发失败、覆盖和空观测。检出延迟为首个匹配报告减物理生效时刻，同时报告从首次可见起算的时延、漏报和提前误报。采集代理无 Go2 碰撞几何，相关指标留空。

## 接口与真值隔离

**现有树与拟接线分开**。在父提交执行 `git grep -n WorldTransport 20019d7 -- src tests` 仅命中 `tests/unit/test_world_transport_conformance.py:19`。实际为 [world.py 的端口组](../../src/embodied_navigation/agent/contracts/world.py)。场景进程持有世界句柄，仅单向输出传感器。调试面板、剧本、绝对位姿、骨骼、碰撞对象、导航网、种子、交通信号真值、语义标签和评分键单独留存。本次未启动完整大脑。传感器消费端仅挂载 `bag/`、`sensors/` 或单独的观测三路包，隔离服务器端口、文件权限和 DDS 域，拒绝全量桥和调试 TF。每次改桥后反序列化审计并注入污染样本做负测。

1. [DynaNavAdapter](../../src/embodied_navigation/agent/adapters/dynanav_adapter.py) 的 `SensorPerceptionPort.read_observation()` 读邮箱，生产者须白名单构造估计位姿 `pose.position_xyz_m/yaw_rad`、感知和动作状态。以 [StateProvenance](../../src/embodied_navigation/common/state_contract.py) 和 `validate_state_provenance(..., purpose=NAVIGATION)` 核来源、时钟、run_id、样本时间和 `SLAM_ESTIMATE`。禁用 `--truth-pose`、真值去畸变与预先移除动态物的真值点云。
2. `LocomotionActuatorPort.submit_goto(goal_xyz)` 输入估计地图米制坐标，`WaypointActuator` 回执 `goal_xyz_m`，检查 `run_id/ttl_s/action_epoch`。仅准入航点、限幅转向、取消和停止，未来接收预案 ID 须先经执行侧白名单翻译。走 PCT → SCAN → RouteTracker → MoE-CTS。保留 `LoopClearanceGate`，任务结束只提醒。`EpisodeHostPort.close()` 释放，`SpatialMemoryPort` 只读估计图和版本，评分另走 `BenchmarkSpec`。
3. **正式 SLAM**。沿用 [D 路径启动器](../../scripts/run_dynanav_native_exploration.sh) 和 [标定约束](../../configs/simulation/dynanav/README_LIO.md)。先 `/clock`，再 `/dynanav/imu` 200 Hz、`/dynanav/camera` 与 `camera_info` 前视 512²、RTX OS1 32 线 10 Hz，静止初始化覆盖 `init_min_span=2.9` 秒。门店[七路采集](PEOPLE.md#原生七路与四维事件)在同一渲染事件实录 `/dynanav/depth`。普通街道、医院移动使用原生六路。深度不反投为雷达，不另发内参。外参以冻结的 `sensor_installation` 为准，`p_optical=Rcl·p_go2_imu+Pcl`，`Pcl=Rcl·(imu_mount−camera_mount)`，已转至 IMU 的云不能再施一次外参。
4. [点云契约](../../src/embodied_navigation/simulation/dynanav/capture/lidar.py) 的 `/dynanav/lidar_rtx/complete_scan` 要求 OS1 资产和发射时序认证、原生扫描起点、真实 `ring` 与 `t` 纳秒偏移，保留 `complete_scan_watermark` 与 `same_pair_vio_handoff`。`/dynanav/rtx_livo/{cloud_registered_full,aft_mapped_to_init}` 保持 LIO 配对，`post_vio_odometry` 只作位姿，经关键帧 → `BackendNode.ingest` → `SlamBackend.ingest` → `/dynanav/backend/corrected_odometry`。[原生核验器](../../scripts/audit_street_native_bag.py) 已对街道、医院与人物实录逐消息核验。离线 [回放器](../../scripts/replay_street_livo.py) 只重发时钟、惯导、完整扫描与原始 RGB，逐帧核查后视觉状态。CARLA 街角 20 Hz、社区 10 Hz IMU，雷达仅 XYZI。不能用于原生 OS1 回归，未向该前端注入 CARLA 数据。

### 本轮三处接口对齐

- **同一份剧本**。[社区](../../configs/simulation/street/community.json) 的 `stops/profiles/corridors/sidewalk/events[]` 有显式分支。[编译器](../../src/embodied_navigation/simulation/street/patrol.py) 对照外部步道、停靠顺序、配额和事件时序。[单测](../../tests/unit/test_street_contracts.py) 与 [Draft 测试](../../tests/native/test_street_schemas.py) 分别覆盖跨表约束与模式本身。
- **闭环与回放**。[StreetGo2](../../src/embodied_navigation/agent/adapters/street.py) 通过 `SensorPerceptionPort` 仅返回 `pose + action_epoch`。固定 `livo_post_vio`，保留 `fresh,stamp_ns`，坐标为 `dynanav_lio_map → go2_imu`。基础 `LocomotionActuatorPort` 只有 `submit_goto`。适配层另有 `preempt=True`、`submit_cancel/submit_stop`、`submit_turn("TURN_LEFT"|"TURN_RIGHT", step_rad=...)`。步角由上层表指定，正左负右。使用已有序列与动作代次，无直写速度。医院、街道的航点和停机实跑，动态抢占因果未验。
- **S0**。主控的 12 个固定动作、二维膨胀扫掠自由空间证明与动态 TTC 属决策和安全链。街道接口只提供观测与受限执行。保持本地避碰优先。未知格、陈旧量测与转向超时均不得由面板或上层发令覆盖。CARLA 的 `ApplyTransform` 不能作反馈执行器。
- **S1**。独立只读 `StreetView.read_observation()` 返回 `stamp_ns,color_sensor,local_occupancy,resolution_m,front_bev_rgb`。[双联图](../../src/embodied_navigation/visualization/street_bev.py) 为 768 × 384，左侧保留完整前视，右侧为 360° 自车栅格，机头朝图上方，机身左侧朝图左方，2 米间隔标尺。192² 格，每格 0.1 米，未知 −1、地面回波 0、障碍回波 1。地面拟合失败全未知。不补自由射线，不充当通行证明。四态 `signal` 与非阻塞异步阶梯对冲 Fork 由主控产生，尚未联调，异步响应须按帧、状态及动作代次作废。
- **输入校验**。CARLA 只使用同戳 RGB、XYZI、加速度。[感知解码](../../src/embodied_navigation/perception/street.py)从同纳秒相机 + LIO 全分辨率云 + 同阶段估计位姿构造，按冻结惯导安装偏移变换到本体系，绝不混用后视觉位姿。实测 `$R/go2-urbanverse-20261227T084928Z/view-input/` 96.7–168.2 秒连续 716 组，最少 2,310 个实测地面格。另录的三路包与六路传感器包独立。门店七路包已复播 3 集共 726 组，另有街道和医院 [长包复播](REPORT.md#移动长包) 3,955 组。716 组街道在线与回放的原图相同，障碍格总体交并比为 0.99008。双联图的两个画面都不读真值。复现命令见下。
- **S2/S3**。[私有四维表](COMMUNITY.md#对接四维台账) 显式约束 `movability,optical_trust,ghost_kind,xyz_m,floor_id,room_id,sim_time_s,evidence_ref,severity` 与 `physical_effect_s,first_visible_s,first_reported_s`。按主控给出的 `FourDCurationLedger` 字段对齐，未导入其实现。证据端只能用观测构建 [SpatioTemporalMemoryLog](../../src/embodied_navigation/localization_mapping/semantic_mapping/memory_ir/log.py) 的 `append_batch`，按 `slice(as_of_ns,pose_revision)` 查当时已知事实。台账工具不可见评分表。慢脑任务报告与封存的轨迹、事件交离线评分，普通导航结束维持纯提醒，报告校验和动态避碰保留。

在已导入 Jazzy、`PYTHONPATH` 含 `src` 的仓库根执行。示例外参只适用于对应采集，不可当成通用外参。

```bash
R="$PROJECT_DATA_ROOT/embodied-navigation/runs/street-game-simulation"
python3 -B scripts/render_street_views.py "$R/go2-urbanverse-20261227T084928Z/view-input" \
  --imu-mount 0.020153064280748367 0 -0.005108955316245556 --indices $(seq 0 715)
```

### 调试与评测分流

[街角启动](../../scripts/run_street_sample.py) 的 `--preview` 提供彩色、俯视轨迹、深度和激光视图。原生另有双机位录像与估计云视图。门店片段中原生总览有黑屏，使用实采前视与深度人审。社区全程跟踪真值、事件和 TTC 在私有目录。[原生人审页](../../scripts/build_street_review.py)只从已完成的[私有评分](../../scripts/score_street_replay.py)及对应观测构建。按同一时刻联动轨迹、运动物体、原始前视、占据或深度、误差曲线和事件。禁止在决策端挂载整页。统一实时面板还需支持跨引擎跟随、切换实体、暂停和回看。建议单向订阅、只读快照，过载丢调试帧并记数，不得影响动作裁决。在线决策只读估计数据，离线评分另对齐任务、地面接触、事件与消息头。未见、未执行、未报告和零次严格区分。

### 中端与大脑消费表

以下为历史**只读主题提交对接设计**，没有摘取、导入或运行相应主题分支。可用 `git show <提交>:<文件>` 核验。2A–2D 依 `69e8ee1` 的 `docs/plan/slam-three-tier-blueprint.md` 第 213–216 行。下表以 `src/embodied_navigation/` 为路径起点。

| 消费者 | 身份与接口 | 街区用法与防错 |
| --- | --- | --- |
| 共用中端输入 | `9199867` 的 `localization_mapping/midterm_map/{types,store}.py`，`MidtermSpatialMap.ingest_raw_frame(RawRayFrame)` | `frame_id,stamp_ns,submap_id,T_odom_body,T_body_lidar,points_lidar,ray_origins_lidar,point_time_offsets_ns,image_ref`。位姿来自估计器，未知束时填空值，仅跑不要求束时的路径。位姿修订须 `published_ns` 不晚于决策时刻 |
| 2A 动态占据 | `9199867`，`SphericalOccupancyEngine.process_frame(frame,tracker=...)`，`DynamicSegmentationResult` | 逐束判命中、空闲、遮挡、未知，输出 `dynamic_mask/track_snapshots/invalidated_visual_ids/hot_patch`。相向人、临停车、移走包裹考查进入、消失、再激活和误逐出 |
| 2B 多视角面元 | `9199867` 的 `bind_visual_patch(VisualPatchRef)`，`95acece` 的 `VisualMotionProbe` | 以 `visual_point_id,surface_id,submap_id,host_frame_id,local_pos` 绑定，撤面作废视觉索引。店招、玻璃、切向慢行测跨视角一致性，光流不能直接写占据 |
| 2C 退化保护 | `01e8597`，`midterm_map/degeneracy_guard.py` 的 `dalio_incremental_select`、`project_observable_subspace_update` | `update_degeneracy_status(DegeneracyStatus(stamp_ns,min_eigenvalue,weak_direction_odom,is_degenerate))`，同读可观测性快照。长墙、弱纹理、夜雨分组，语义怀疑不能直接降前端权重 |
| 2D 局部 BA | `d15b26b`，`midterm_map/native/window.hpp` 的 `Window::push`、`ReanchorGate` | 对照基准、纯地图、重锚。 `publish_pending_hot_patch` → `FrontendHotPatch` → `HotMapDoubleBuffer.consume()` 仅帧界应用，记录 `pose_seq`。禁止把后验当独立测量或将离线终图回灌 |
| S0 共用观测与本地反射 | 本实验约定，`20019d7` 的 `FourDEmbodiedLoop.step(FourDLoopStepInput)`，`907b2cc` 的 `LocalFastProbe.probe` | 估计 `T_world_body`、轨迹修订、原始点、物体观测和自由射线生成 `DynamicOccupancy/SceneDelta`，输出 `FastProbeSignal`。避碰抢占优先 |
| S1 快速响应 | `bc2d98a`、`907b2cc` 的 `ThreeSegmentContextBuilder`、`FastSelectorVerdict` | 传感器图像、探针增量和检索证据形成 `ThreeSegmentContextBundle`。按 `frame_seq/action_epoch/state_epoch` 拒过期结果，快选只交 `playbook_id` 或升级慢脑 |
| S2 语义记忆 | `6ed1ed3`，`semantic_mapping/dynamic_tag_bridge.py` 的 `DynamicTrackTagger.tag_step_output`、`sync_quarantine_to_memory` | 估计坐标统一后将 2A 的 `center_odom/velocity_odom` 映射为 `center_xyz/velocity_xyz`，保留生命周期与体素键。动态物隔离，标牌保留原始图块、OCR 与观测 ID，禁止注入答案 |
| S3 常识工具与评测 | `1ec170e`，`agent/tools/embodied_tools/commonsense.py` 的 `handle_inspect_signage`、`handle_query_memory_schema` | 慢脑按证据读牌、查记忆、更新子目标。仅评分端关联事件与任务真值。找店基准禁外部问路工具，单列人工辅助条件 |

旧设计中的三路职责取自 `907b2cc:docs/design/fast-embodied-agent-harness.md` 第 256–258 行。该文件 `git grep -E 'S0|S1|S2|S3'` 无匹配。上表只描述可参考的早期类和函数。本轮接入以主控提供的接口语义及上节实测字段为准。`tracks` 与 `track_snapshots` 要显式适配，预案式 `submit_maneuver` 不能直接透传。

### 同名的视觉消融如何复用

父提交 [E-MEM-2](../../docs/plan/BRANCH_EXPERIMENTS.md) 第 92 行另有明确的 S0–S3 累积实验。独立记录实验臂与大脑职责，避免把能力增益归给错误的模块。按该定义对接时，冻结同一组路线、估计位姿来源、检索与计算预算。

| 实验臂 | 街道输入与现有调用位置 |
| --- | --- |
| S0 | 前向 RGB-D → SAM3 → 单视角入库，参照 `agent/adapters/habitat_daemon_ingest.py:519` 的 `ingest_sensor_frame`。替换世界位姿读取为 SLAM 估计。样板只有这组相机，尚未跑 SAM3 |
| S1 | 再装左、右、后同步 RGB-D，各自有内外参，按 `agent/tools/observation_views.py` 的 `ingest_views=surround4` 逐视角入库。禁止用调试俯视图补齐 |
| S2 | 在 `world.occ_grid.extract_frontiers` 的可通行候选上按目标文本与已观测图块的 SigLIP 相似度重排。街道侧需新增打分接线，不读取地图标签 |
| S3 | 再接 B3 遮挡和 B4 检索，参考 `occlusion_eval.check_occlusion_mesh_first_hit` 和 `TreeGraphRetriever.retrieve(query_text, as_of_ns=..., pose_revision=...)`，仅使用截至当时已估计的网格与记忆 |
