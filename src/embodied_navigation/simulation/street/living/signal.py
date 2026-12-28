"""共用行人通行相位和真实信号灯箱的离线、在线显示。"""

from __future__ import annotations

import math


# 复用原灯箱自带图集。绿灯照亮行人，黄灯和红灯只照亮手掌，均保留原来的点阵和遮光罩。
_TINT = {"red": (3.2, .045, .018, 1.), "green": (.022, 2.7, .20, 1.), "amber": (3.2, 4., .02, 1.)}


def phase(signal_s, now):
    """按原生时钟取左闭右开区间，黄灯只允许已经进入人行横道的居民通过。"""
    # 时间戳和原包同用纳秒。小数周期直接取浮点余数会让整周期第一步仍显示黄灯。
    red, green, amber = (round(seconds * 1e9) for seconds in signal_s)
    elapsed = round(now * 1e9) % (red + green + amber)
    if elapsed < red:
        return "red"
    return "green" if elapsed < red + green else "amber"


def transitions(signal_s, rate, last):
    """只保留实际物理步发生切换的时刻，既不插值颜色，也不借用人物决策周期。"""
    if len(signal_s) != 3 or not all(math.isfinite(t) and t * rate >= 1 for t in signal_s):
        raise ValueError("行人信号的三个相位都必须覆盖至少一个物理步")
    previous = None
    for tick in range(math.floor(last) + 1):
        state = phase(signal_s, tick / rate)
        if state != previous:
            yield tick, state
            previous = state


def _materials(stage, texture):
    """在会话层覆盖灯面的着色，按原有 UV 采样，保留金属底座和灯罩的原生材质。"""
    from pxr import Sdf, UsdShade

    types = Sdf.ValueTypeNames
    result = {}
    for name, tint in _TINT.items():
        root = f"/District/Indicators/{name}"
        mat = UsdShade.Material.Define(stage, root)
        st = UsdShade.Shader.Define(stage, root + "/Coordinates")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", types.String).Set("st")
        atlas = UsdShade.Shader.Define(stage, root + "/Pictogram")
        atlas.CreateIdAttr("UsdUVTexture")
        atlas.CreateInput("file", types.Asset).Set(Sdf.AssetPath(str(texture)))
        atlas.CreateInput("sourceColorSpace", types.Token).Set("sRGB")
        atlas.CreateInput("st", types.Float2).ConnectToSource(st.CreateOutput("result", types.Float2))
        atlas.CreateInput("scale", types.Float4).Set(tint)
        bulb = UsdShade.Shader.Define(stage, root + "/Lens")
        bulb.CreateIdAttr("UsdPreviewSurface")
        bulb.CreateInput("diffuseColor", types.Color3f).Set((.009, .012, .015))
        bulb.CreateInput("roughness", types.Float).Set(.58)
        bulb.CreateInput("emissiveColor", types.Color3f).ConnectToSource(atlas.CreateOutput("rgb", types.Float3))
        mat.CreateSurfaceOutput().ConnectToSource(bulb.CreateOutput("surface", types.Token))
        result[name] = mat
    return result


def _lenses(stage, fixture):
    """原模型两个同面显示屏均带碰撞。固定红灯面承担同一块玻璃的碰撞，显示切换不改物理。"""
    from pxr import Usd, UsdGeom, UsdPhysics

    instance = stage.GetPrimAtPath(fixture + "/Model/crosswalk_signal_01_inst")
    if not instance:
        raise ValueError(f"路口缺少原生灯箱 {fixture}")
    if instance.IsInstance():
        instance.SetInstanceable(False)
    meshes = {p.GetName(): p for p in Usd.PrimRange(instance) if p.IsA(UsdGeom.Mesh)}
    stop, walk = meshes["light_DontWalk"], meshes["light_walk"]
    # 黄灯继承原灯箱的手掌面和纹理坐标。引用局部网格，不重复引入灯架或整套模型。
    amber = stage.DefinePrim(stop.GetParent().GetPath().AppendChild("Clearance"))
    amber.GetReferences().AddInternalReference(stop.GetPath())
    for mesh in (walk, amber):
        UsdPhysics.CollisionAPI(mesh).CreateCollisionEnabledAttr(False)
    return {"red": stop, "green": walk, "amber": amber}


def signal_fixtures(layout, furniture):
    """只为真实存在且朝向对岸等待点的灯箱接线。老场次只有未通电灯箱，不能补写新信号。"""
    keys = layout["pedestrian_signals"]
    opposite = {k: v for a, b in layout["crossings"] for k, v in ((a, b), (b, a))}
    fixtures = [p for p in furniture if p["name"] == "crosswalk_signal_01"]
    poles = {tuple(p["xyz_m"][:2]) for p in furniture if p["name"] == "lamppost_single_01"}
    if sorted(keys) != sorted(opposite) or len(keys) != len(fixtures):
        raise ValueError("同一路口两岸各需要一只行人灯箱")
    for key, fixture in zip(keys, fixtures):
        x, y, _ = fixture["xyz_m"]
        a, b = layout["points"][opposite[key]]["xy"]
        yaw = math.radians(fixture["angle"])
        # 本地模型的正面法向为正 Y，校验目标在灯箱前方，避免误翻转南岸灯箱。
        closest = min(opposite, key=lambda k: math.dist((x, y), layout["points"][k]["xy"]))
        facing = (b - y) * math.cos(yaw) - (a - x) * math.sin(yaw)
        if (x, y) not in poles or closest != key or facing <= 0:
            raise ValueError(f"路口灯箱未安装到灯柱或没有朝向对岸 {key}")
        yield key, fixture


def install_signals(stage, assets, layout, facts):
    """供街景组装和同帧复播共用。依据冻结布场区分未装灯的医院和旧录包。"""
    if "pedestrian_signals" not in layout or not layout["crossings"]:
        return
    from pxr import Usd, UsdGeom, UsdShade

    fixtures = list(signal_fixtures(layout, facts["furniture"]))
    texture = assets / "furniture/nv_content/common_assets/shared_textures/Signals_Lights01_Diff.png"
    if not texture.is_file():
        raise ValueError("缺少原街具的行人灯图集")
    samples = list(transitions(layout["signal_s"], stage.GetTimeCodesPerSecond(), stage.GetEndTimeCode()))
    # 取当前会话层的新编辑目标，防止初始每秒二十四个时间码的映射偏移。
    session = stage.GetSessionLayer()
    session.timeCodesPerSecond = stage.GetTimeCodesPerSecond()
    with Usd.EditContext(stage, session):
        materials = _materials(stage, texture)
        paths = {}
        for key, fixture in fixtures:
            lenses = _lenses(stage, fixture["path"])
            for name, mesh in lenses.items():
                UsdShade.MaterialBindingAPI.Apply(mesh).Bind(materials[name])
                visibility = UsdGeom.Imageable(mesh).CreateVisibilityAttr()
                visibility.Set("inherited" if name == "red" else "invisible")
                for tick, state in samples:
                    visibility.Set("inherited" if name == state else "invisible", tick)
            paths[key] = {k: str(p.GetPath()) for k, p in lenses.items()}
    facts["pedestrian_signals"] = {"paths": paths, "signal_s": layout["signal_s"],
                                   "time_codes_per_s": stage.GetTimeCodesPerSecond(), "switches": samples}
