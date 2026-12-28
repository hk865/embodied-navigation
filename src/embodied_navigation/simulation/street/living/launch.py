"""冻结本次居民世界的输入。街区与医院沿用原来的出生配置和传感器标定。"""

import os

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from ..launch import validate_scenario


def validate_layout(spec, layout, episode, count):
    """交互点是跨表引用。缺角、缺目的地或少了相应的演员都不能算有效关卡。"""
    points = layout["points"]
    destinations = [row[4] for row in layout["cast"]]
    destinations += list(layout["departures"].values()) + [q for pair in layout["crossings"] for q in pair]
    if set(destinations) - points.keys():
        raise ValueError("交互点引用不存在")
    tasks = {r[5] for r in layout["cast"][:count]}
    for name, roles in {"fall": {"senior", "first_aid"}, "drop": {"carrier"},
                        "removal": {"owner", "watch_bag"}}.items():
        if name in spec["episodes"][episode]["incidents"] and not roles.issubset(tasks):
            raise ValueError(f"人口过少，缺少 {name} 对应的角色")
    if episode == "calm_bustling_negative_control" and (count < 15 or spec["episodes"][episode]["incidents"]):
        raise ValueError("日常负对照须有至少十五名居民且无异常剧本")
    for name, values in spec["archetypes"].items():
        if any(values[k][0] > values[k][1] for k in ("speed_mps", "reaction_s")):
            raise ValueError(f"角色 {name} 的取值区间反向")


def prepare(root, folder, street, kind, episode, bank, seed, population, seconds):
    from jsonschema import Draft202012Validator

    config = folder / "config"
    spec = load_json(config / "living.json")
    validate_scenario(config, spec)
    case = spec["episodes"][episode]
    layout = spec["layouts"][kind]
    district = load_json(config / layout)
    schema = load_json(config / "scenario.schema.json")
    Draft202012Validator({"$defs": schema["$defs"], "$ref": "#/$defs/district_layout"}).validate(district)
    count = population if population is not None else case["count"]
    validate_layout(spec, district, episode, count)
    bank = bank.resolve()
    bank.relative_to(root / "runs/street-game-simulation")
    receipt = load_json(bank / "manifest.json")
    if (receipt["status"] != "verified" or receipt["kit_exit"] != 0
            or sha256_file(bank / "config/living_motion.json") != sha256_file(config / "living_motion.json")):
        raise ValueError("动作库验收状态或角色配置不匹配")
    furniture = root / "runtime_assets/street/furniture"
    for name, (size, digest) in load_json(config / "furniture.json").items():
        src = furniture / name
        if src.stat().st_size != size or sha256_file(src) != digest:
            raise ValueError(f"街具有缺损 {name}")
    ref = os.path.relpath(street, folder)
    if any(c in ref for c in "@\n\r"):
        raise ValueError("舞台来源路径不可编码")
    plan = dict(episode=episode, stage=kind, layout=layout, population=count, source=str(street.relative_to(root)),
                source_sha256=sha256_file(street), bank=str(bank.relative_to(root)),
                seed=seed if seed is not None else case.get("seed", spec["seed"]), seconds=seconds,
                inputs={name: sha256_file(config / name) for name in
                        ("living.json", "living_motion.json", layout, "storefront.json", "furniture.json")})
    atomic_write_json(folder / "private/plan.json", plan, ensure_ascii=False, indent=2)
    scene = folder / "district.usda"
    prim = "World" if kind == "urbanverse" else "Root"
    scene.write_text(f"""#usda 1.0
(
    customLayerData = {{
        string animationClock = "living"
    }}
    defaultPrim = "{prim}"
    endTimeCode = {(seconds + 6) * 200}
    framesPerSecond = 200
    metersPerUnit = 1
    subLayers = [@{ref}@]
    timeCodesPerSecond = 200
    upAxis = "Z"
)
""", encoding="utf-8")
    return scene
