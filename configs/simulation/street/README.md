# 街道剧本契约

[统一 JSON Schema](scenario.schema.json) 使用 Draft 2020-12，所有引用都在同一文件内。[街角样板](corner.json) 和 [目标街区](district.json) 各自包含完整的四张表。样板描述采集意图，运行成功与否以数据卷中的原始传感器和收据为准。目标街区仅供设计与验收准备，地图名是占位标识，资产尚未绑定，示例店名、门牌和街名用于定义待制作的可读纹理。

| 字段 | 编排约定 |
| --- | --- |
| `stage`、`seed` | 采集器只应接受支持的 `sample`。以相同种子初始化引擎、控制器和抽样器，记录引擎版本、固定步长和实际选中的对象。 |
| `scene` | `assets` 的键表示本剧本内唯一的资产角色。`map` 表示地图内置，选择器指向引擎蓝图，`unbound` 仅限目标。动态车流与事件车辆分开。天气按 `conditions` 中递增的仿真秒更新，`default` 沿用引擎现场值。 |
| `pedestrians` | 每组只使用骨骼角色，`count` 是总人数，`group_size` 是同行小组人数。`route` 的 `anchor` 和 `signal` 引用资产键。交通信号与让行由仿真控制器处理。 |
| `events` | 各任务独立计时。到达 `at_s` 的首个仿真步触发，单独记录实际生效时刻。持续型事件在 `duration_s` 后恢复。拿取动作要求单人 `actor` 在支撑物 `from` 处与 `target` 建立接触，再转到携带状态。 |
| `tasks` | 只调度该任务列出的事件，按时间及列表顺序执行。任务文本与传感器可分别经任务下发和观测接口传递。评分目标、对象绑定、路线、文字答案、事件和种子仅供场景端及离线评分使用。 |

`collision` 和 `surface` 指定验收要求。还需逐对象核验碰撞覆盖、脚底接触、回波强度和深度空洞。将目标升为样板前须落实许可与绑定，验证引擎实际支持所有声明的行为、事件及测量项。已实现范围见 [架构与实测记录](../../../experiments/street-game-simulation/ARCHITECTURE.md)。

## 校验

在仓库根目录执行。第一段使用可选的 `jsonschema`，本机实测版本为 4.10.3。第二段仅依赖标准库，检查跨表引用、事件顺序、传感器白名单和任务覆盖。

```bash
python3 -B - <<'PY'
import json
from pathlib import Path
from jsonschema import Draft202012Validator

root = Path("configs/simulation/street")
schema = json.loads((root / "scenario.schema.json").read_text(encoding="utf-8"))
Draft202012Validator.check_schema(schema)
validator = Draft202012Validator(schema)
for name in ("corner.json", "district.json"):
    validator.validate(json.loads((root / name).read_text(encoding="utf-8")))
    print(name, "通过")
PY
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -p test_street_contracts.py
```

## 采集参数与边界

[采集参数](capture.json) 是 CARLA 样板的部署参数，独立于任务和评分。坐标依赖 `Town10HD_Opt`。路面锚点 `road_pose_xyzyaw` 的前三项为虚幻引擎世界米制坐标，末项为道路方向角（度）。沿道路取前向，朝道路右侧取正横向，`sidewalk_offset_m` 给出步道中心。高度相对锚点，未标定成 Go2 外参。两名行人的出发纵距和骨架蓝图均按 `forward, opposing` 顺序描述，种子打乱角色分配。临停车使用 `scene.assets.parked_car.binding` 的原生蓝图。

执行器读取引擎、地图、种子、两组巡航速度、让行动作、车辆蓝图和起步时刻。样板限单一默认天气，不加载额外车流。资产材质和碰撞字段是核查要求，未对地图内的每件物体做自动认证。更改部署参数后须复核出生点、可见性、轨迹和车道。录制时先把同目录契约、剧本和参数复制到新运行目录，再从副本加载。按集重载，不在进行中的集内改时钟、地图或事件。
