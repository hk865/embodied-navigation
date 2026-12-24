"""独立材质反例。生成器只写传感器原件与隔离的评分几何，不管理机器人的执行器。"""

import argparse
from pathlib import Path
import sys

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from capture_rig import sensors, wait_sample
from echo_pairs import pair_slots
from exposure_packet import render_clock
from appearance import finish

CALIBRATION = (640, 448, 362.)
PANE_NAMES = ("frosted", "matte", "clear", "open", "mirror", "tinted")


def dielectric(stage, key, color, rough):
    """在台架场景中创建指定颜色和粗糙度的介质材质。"""
    from pxr import UsdShade, Sdf, Gf

    mat = UsdShade.Material.Define(stage, "/World/Finishes/"+key)
    shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Glass"))
    shader.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    shader.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(1.49)
    shader.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(rough)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    return mat


def room(stage, reverse, challenge, distances, backlit, physical, split, screen):
    """按试验条件布置面板、背景、光照和干扰物。"""
    from pxr import Gf, UsdGeom, UsdLux, UsdShade

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetTimeCodesPerSecond(60.)
    floor = finish(stage, "Floor", (.14, .19, .24), .32, .06)
    wall = finish(stage, "Wall", (.53, .53, .51), .78, .01)
    frame = finish(stage, "Bar", (.09, .12, .15), .22, .55)
    materials = dict(clear=dielectric(stage, "Clear", (1., 1., 1.), 0.),
                     frosted=dielectric(stage, "Frosted", (.93, .97, .96), .22),
                     tinted=dielectric(stage, "Tinted", (.33, .65, .79), .02),
                     mirror=finish(stage, "Specular", (.91, .91, .91), .07 if challenge else .015, 1.),
                     printed=wall,
                     matte=finish(stage, "Solid", (.004, .006, .008), .95, 0.))
    if physical:
        from isaacsim.core.experimental.materials import NonVisualMaterial
        # 只为前板声明独立的非视觉传感器材质。估计文件不携带材质号、物体号或路径。
        types = dict(clear="clear_glass", tinted="clear_glass", frosted="frosted_glass", mirror="mirror")
        for k, base in types.items():
            NonVisualMaterial(str(materials[k].GetPath()), bases=base, coatings="none",
                              attributes="visually_transparent" if k != "mirror" else "none")
    colors = [(.85, .15, .03), (.01, .16, .54), (.95, .72, .16), (.05, .51, .32),
              (.75, .78, .8), (.03, .01, .03), (.44, .07, .21)]
    palette = [finish(stage, f"Swatch{i}", color, .65, .04) for i, color in enumerate(colors)]
    tile_palette = palette
    if backlit or screen in ("lit", "offsets"):
        from pxr import Sdf
        tile_palette = []
        for i, color in enumerate(colors):
            mat = finish(stage, f"Display{i}", color, .65, .04)
            shader = UsdShade.Shader.Get(stage, mat.GetPath().AppendChild("Preview"))
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color)*.45)
            tile_palette.append(mat)
    boxes = []

    def box(center, size, mat, label="scene"):
        obj = UsdGeom.Cube.Define(stage, f"/World/Solid_{len(boxes)}")
        obj.CreateSizeAttr(1.)
        obj.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
        obj.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
        UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(mat)
        boxes.append(dict(center=list(map(float, center)), size=list(map(float, size)), material=label))

    box((1., 0., -.05), (10., 10.8, .1), floor)
    box((1., 0., 3.5), (10., 10.8, .1), wall)
    for side in (-1., 1.):
        box((1., 5.3*side, 1.7), (10., .1, 3.5), wall)
        box((1.+4.78*side, 0, 1.7), (.1, 10.6, 3.5), wall)
    seeds = {"upper": 1283, "lower": 2039, "side": 3169}
    seed = 7121 if screen == "offsets" else seeds.get(split, 791 if challenge else 148 if reverse else 513)
    rng = np.random.default_rng(seed)
    # 两端都有纹理和明显深度起伏，使反射、透射与真实前层可以相互混淆。
    for side in (-1., 1.):
        for i in range(24):
            for j in range(7):
                color = palette[rng.integers(len(palette))]
                y = (i-11.5)*.42
                depth = rng.uniform(.085, .75)
                box((1.+side*(4.7-depth/2), y, .29+.456*j), (depth, .391, .421), color)
        for i in range(5):
            box((-.95+.88*i, side*5.05, .75+.17*i), (.26, .32, 1.42+.32*i), palette[i])
    order = tuple(reversed(PANE_NAMES)) if reverse else PANE_NAMES
    if challenge:
        order = ("tinted", "mirror", "printed", "frosted", "open", "clear")
    if distances:
        order = ("very_close", "clear", "printed", "middle", "short", "long")
    if split:
        layout = ("grating", "frosted", "split", "mirror", "clear", "printed")
        order = tuple(reversed(layout)) if split == "lower" else layout
        if split == "side":
            order = ("printed", "mirror", "clear", "split", "frosted", "grating")
    spacing = dict(very_close=.03, clear=.24, middle=.12, short=.07, long=.40, printed=-.003)
    if screen:
        # 成对反例共用前层几何、场景与视线，分别测试无纹理、微小层间距和黑色不透明高光。
        order = ("polished", "clear", "matte", "contact", "frosted", "tinted")
        materials["polished"] = finish(stage, "GlossyBlack", (.004, .006, .008), .08, .75)
        materials["contact"] = materials["clear"]
        spacing = dict(contact=.018, clear=.08, tinted=.08, frosted=.08)
    if screen == "offsets":
        # 冻结算法后的新测试，近零间距与两种不透明干扰项同场，更换纹理及观察角度。
        order = ("contact", "frosted", "printed", "clear", "tinted", "polished")
        spacing = dict(contact=.008, frosted=.016, clear=.022, tinted=.032, printed=-.003)
    for i, material in enumerate(order):
        y = (i-2.5)*1.53
        if material == "split" and split == "side":
            # 改变分界方向与面积占比，检验同一局部证据在侧向窄片上的迁移。
            box((3.4, y+1.42/3, 1.43), (.012, 1.42/3, 2.1), materials["clear"], "split_clear")
            box((3.4, y-1.42/6, 1.43), (.012, 2*1.42/3, 2.1), materials["matte"], "split_solid")
        elif material == "split":
            # 上下两片正面共面且物理连通，检验连续面的标签是否越过材料分界。
            sign = 1. if split == "upper" else -1.
            box((3.4, y, 1.43+.525*sign), (.012, 1.42, 1.05), materials["clear"], "split_clear")
            box((3.4, y, 1.43-.525*sign), (.012, 1.42, 1.05), materials["matte"], "split_solid")
        elif material == "grating":
            for bar in range(12):
                box((3.4, y+(bar-5.5)*.118, 1.43), (.012, .045, 2.1), frame, "bar")
        elif material != "open":
            mat = materials["clear"] if distances and material != "printed" else materials[material]
            box((3.4, y, 1.43), (.012, 1.42, 2.1), mat, material)
        if (distances or (challenge and material in ("printed", "clear")) or
                (split and material == "printed") or (screen and material in spacing)):
            # 同样的彩色纹理，一组紧贴实心板，一组放在透明片后方约十八厘米。
            x = 3.392 if material == "printed" else 3.576
            if distances or screen:
                x = 3.395+spacing[material]
            for j in range(8):
                for k in range(12):
                    tile = tile_palette[rng.integers(len(tile_palette))]
                    if screen == "dark":
                        tile = materials["matte"]
                    box((x, y+(j-3.5)*.176, 1.43+(k-5.5)*.174), (.002, .175, .173), tile)
        for z in (.32, 2.54):
            box((3.4, y, z), (.16, 1.54, .12), frame, "rim")
    for j in range(7):
        box((3.4, (j-3)*1.53, 1.43), (.16, .105, 2.14), frame, "rim")
    dome = UsdLux.DomeLight.Define(stage, "/World/Sky")
    dome.CreateIntensityAttr(40.)
    for i, x in enumerate((-1.7, 1.6, 4.5)):
        for j, y in enumerate((-3.2, 0., 3.2)):
            lamp = UsdLux.SphereLight.Define(stage, f"/World/Light{i}_{j}")
            lamp.CreateRadiusAttr(.22)
            power = 36000. if not reverse and split != "lower" else 14000.
            lamp.CreateIntensityAttr((22000., 12000., 40000.)[i] if challenge else power)
            lamp.CreateColorAttr(Gf.Vec3f(1., .97, .89) if not reverse else Gf.Vec3f(.84, .94, 1.))
            lamp.AddTranslateOp().Set(Gf.Vec3d(x, y, 3.06))
    return dict(objects=boxes, order=order, spacing=spacing if distances or screen else {})


def route(count):
    """往返两次高度与横向视差不同。仅采集器掌握设计视线。"""
    for t in np.linspace(0., 1., count):
        y = -3.5+14*min(t, 1.-t)
        x = .34*np.sin(2*np.pi*t)
        z = 1.28-.33*np.cos(np.pi*t)
        eye = [x, y, z]
        yield eye, [x+3.4, y-.5*np.sin(4*np.pi*t), z+.22*np.cos(2*np.pi*t)]


def collect(app, asset, out, count, reverse, challenge, distances, backlit, returns, split, screen):
    """从独立台架记录传感器原件，另存仅供评分的参考几何。"""
    import carb
    import omni.usd
    import omni.timeline
    from PIL import Image

    for part in ("sensors/laser", "sensors/rgb", "scoring"):
        (out/part).mkdir(parents=True, exist_ok=False)
    carb.settings.get_settings().set("/rtx/post/aa/op", 2)
    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    distances = distances or backlit
    scene = room(stage, reverse, challenge, distances, backlit, returns == "material", split, screen)
    set_pose, product, ann, lidar, writer = sensors(stage, asset, dict(camera=CALIBRATION))
    if returns:
        (out/"sensors"/"echoes").mkdir()
        prop = next(p for p in stage.Traverse() if p.GetTypeName() == "OmniLidar")
        prop.GetAttribute("omni:sensor:Core:skipDroppingInvalidPoints").Set(True)
        record = {n: prop.GetAttribute("omni:sensor:Core:"+n).Get()
                  for n in ("maxReturns", "skipDroppingInvalidPoints", "rayType", "numberOfChannels")}
        print("原始回波通道", record, flush=True)
        scene["profile"] = dict(returns=returns, **record)
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_time_codes_per_second(60.)
    timeline.play()
    poses, stamps = {}, {}
    for i, (eye, target) in enumerate(route(count)):
        if distances:
            for position in (eye, target):
                position[0] += .42
                position[2] -= .1
        if screen == "offsets":
            for position in (eye, target):
                position[0] -= .19
                position[1] *= -.95
                position[2] += .065
        if split:
            for position in (eye, target):
                position[1] *= -.97 if split == "lower" else 1.03
                position[0] += -.25 if split == "lower" else .21
                position[2] += .08
        view, laser = set_pose(eye, target)
        scan, real, _, _, _ = wait_sample(app, writer, ann["CameraParams"], view, laser, 55 if not i else 13)
        clock = render_clock(ann)
        rgb = ann["rgb"].get_data()
        if clock != render_clock(ann):
            raise RuntimeError("读取图像期间时钟改变")
        key = f"{i:05d}"
        hit = np.isfinite(scan["xyz"]).all(1) & ((scan["flags"] & 64) != 0)
        hit &= np.linalg.norm(scan["xyz"], axis=1) > .3
        if returns:
            values = {k: scan[k] for k in ("xyz", "echo", "strength", "channel", "emitter", "offset", "flags")}
            np.savez_compressed(out/"sensors"/"echoes"/(key+".npz"), **values)
            if not i:
                print("槽位", len(hit), np.unique(scan["flags"], return_counts=True),
                      np.unique(scan["echo"][hit], return_counts=True), flush=True)
            keep = pair_slots(values).nearest
            hit[:] = False
            hit[keep] = True
        np.savez_compressed(out/"sensors"/"laser"/(key+".npz"), xyz=scan["xyz"][hit],
                            intensity=scan["strength"][hit], dt_ns=scan["offset"][hit],
                            channel=scan["channel"][hit], raw_index=np.flatnonzero(hit))
        Image.fromarray(np.ascontiguousarray(rgb[:, :, :3])).save(out/"sensors"/"rgb"/(key+".png"))
        poses[key] = (real.T @ np.diag([1., -1., -1., 1.])).tolist()
        stamps[key] = [scan["stamp"], scan["end_ns"], clock["camera_ns"]]
        if not i % 20:
            print("停稳采集", i, int(hit.sum()), float(rgb[:, :, :3].mean()), flush=True)
    timeline.stop()
    atomic_write_json(out/"scoring"/"reference.json", dict(poses=poses, **scene))
    atomic_write_json(out/"sensors"/"index.json", dict(stamps=stamps, calibration=CALIBRATION,
                                                         sensor=sha256_file(asset)))
    for annotation in ann.values():
        annotation.detach(product)
    writer.detach()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=127)
    parser.add_argument("--returns", choices=("stock", "material"))
    style = parser.add_mutually_exclusive_group()
    style.add_argument("--reverse", action="store_true")
    style.add_argument("--challenge", action="store_true")
    style.add_argument("--distances", action="store_true")
    style.add_argument("--backlit", action="store_true")
    style.add_argument("--screen", choices=("dark", "lit", "offsets"))
    style.add_argument("--split", choices=("upper", "lower", "side"))
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    from office_capture import start
    sim = start()
    try:
        collect(sim, **vars(args))
    except BaseException:
        # 快速关闭会吞掉未捕获异常的退出码，先把异常写入运行日志。
        import traceback
        traceback.print_exc()
        raise
    finally:
        sim.close()
