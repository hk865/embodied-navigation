"""把招手、步行、跌倒起身和双手取包动作排入同一条街的独立短剧。"""

from pathlib import Path

import numpy as np

from embodied_navigation.common.geometry.rigid import pose_from_xyz_yaw
from embodied_navigation.common.runtime_io import sha256_file
from .rigging import Skin, begin_cast, bind, ground_contact, join_clips, repeat_stride


LIBRARY = "MotionLibrary/BuiltinActions/"


def _fall(stage, create, cfg):
    walker, stride = create("Walker", "F_Business_02", cfg["walker"],
                            {"Stride": "Animations/stand_walk_loop.skelanim.usd"})
    repeat_stride(stride["Stride"], cfg["frames"] - 1)
    staff, greeting = create("Staff", "F_Medical_01", cfg["staff"], {
        "Wave": "Animations/stand_idle_wave_loop.skelanim.usd",
        "Watch": LIBRARY + "Idle/IdleCautious.usd",
    })
    wave = join_clips(stage, "Reaction", greeting["Wave"], greeting["Watch"], cfg["frames"], 72, 21)
    visitor, motion = create("Visitor", "male_adult_construction_03", cfg["visitor"],
                             {"Fall": LIBRARY + "Fall/FallForward.usd"})
    return {"Walker": (walker, stride["Stride"]), "Staff": (staff, wave), "Visitor": (visitor, motion["Fall"])}


def _hand_pair(skin, time):
    matrix = skin.matrices(time)
    return np.array([matrix[skin.names.index(side + "_Mid1"), 3, :3] for side in ("L", "R")])


def _porter(stage, create, cfg, keep):
    """由长椅支撑点和动作里的实际掌距求出生位，转身时以右脚为锚。"""
    from pxr import Gf

    seat = np.asarray(cfg["seat_m"])
    z = cfg["pavement_m"]
    start, offset, blend = (cfg[key] for key in ("join_frame", "turn_frame", "blend_frames"))
    if not 0 < cfg["grip_frame"] < start < start + blend < cfg["frames"]:
        raise ValueError("抓取、起身与转向的时间窗矛盾")
    sk, clips = create("Porter", "M_Medical_01", [0, 0, z, cfg["pickup_deg"]], {
        "Pick": LIBRARY + "PickupPlaceObject/PickupPlaceObjectKneeHeightBothHands.usd",
        "Turn": LIBRARY + "MoveCarryObject/CarryObjectForwardBothHands.usd",
        "Stand": "Animations/stand_idle_loop.skelanim.usd",
    })
    bind(sk, clips["Pick"])
    palm = _hand_pair(Skin(sk), cfg["grip_frame"]).mean(axis=0)
    location = seat - palm
    location[2] = z
    stage.GetPrimAtPath("/Players/Porter").GetAttribute("xformOp:translate").Set(Gf.Vec3d(*location))
    pick = Skin(sk)
    if keep:
        # 对照保留同一站位与朝向，空手站立动作的根在脚下而取包动作的根有初始偏移。
        origin = pick.joint("Hip", 0)
        bind(sk, clips["Stand"])
        location[:2] += origin[:2] - Skin(sk).joint("Hip", 0)[:2]
        role = stage.GetPrimAtPath("/Players/Porter")
        role.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*location))
        role.GetAttribute("xformOp:rotateZ").Set(cfg["pickup_deg"] + 90)
        repeat_stride(clips["Stand"], cfg["frames"] - 1)
        return {"Porter": (sk, clips["Stand"])}
    # 两段都烘焙到同一人物，先在该人物局部系匹配落脚相位，再合成动作。
    anchor = start + blend // 2
    i = pick.names.index("R_Foot")
    foot = np.array(pick.skel.ComputeJointSkelTransforms(anchor)[i].ExtractTranslation())
    bind(sk, clips["Turn"])
    turn = Skin(sk)
    step = np.array(turn.skel.ComputeJointSkelTransforms(offset + anchor - start)[i].ExtractTranslation())
    degrees = cfg["depart_deg"] - cfg["pickup_deg"]
    rotation = pose_from_xyz_yaw([0, 0, 0], np.deg2rad(degrees))[:3, :3]
    delta = foot - rotation @ step
    delta[2] = 0
    motion = join_clips(stage, "Retrieve", clips["Pick"], clips["Turn"], cfg["frames"],
                        start, blend, offset, degrees, delta.tolist())
    return {"Porter": (sk, motion)}


def create_parcel(stage, key, path, scale):
    """将原生道具包围盒中心与运动刚体原点对齐，保持米制缩放。"""
    from pxr import Gf, UsdGeom, UsdPhysics

    node = UsdGeom.Xform.Define(stage, key)
    scaled = UsdGeom.Xform.Define(stage, key + "/Scale")
    scaled.AddScaleOp().Set(Gf.Vec3f(scale))
    pivot = UsdGeom.Xform.Define(stage, key + "/Scale/Center")
    bag = stage.DefinePrim(key + "/Scale/Center/Bag")
    bag.GetReferences().AddReference(str(path))
    box = UsdGeom.BBoxCache(0, ["default", "render"]).ComputeUntransformedBound(bag).ComputeAlignedRange()
    pivot.AddTranslateOp().Set(-box.GetMidpoint())
    UsdPhysics.RigidBodyAPI.Apply(node.GetPrim()).CreateKinematicEnabledAttr(True)
    return node, np.asarray(box.GetSize()) * scale


def _parcel(stage, path, cfg, skin, keep, receipt):
    """真实道具的刚性握持约束。抬起前始终坐落于同一长椅，运动由手指关节决定。"""
    from pxr import Gf

    node, extent = create_parcel(stage, "/Parcel", path, cfg["scale"])
    shift = node.AddTranslateOp()
    heading = node.AddRotateZOp()
    hands = np.stack([_hand_pair(skin, t) for t in range(cfg["frames"])])
    grips = hands.mean(axis=1)
    across = hands[:, 0] - hands[:, 1]
    yaw = np.rad2deg(np.unwrap(np.arctan2(across[:, 1], across[:, 0])))
    initial = np.array(cfg["seat_m"], dtype=float)
    initial[2] += extent[2] / 2
    start = cfg["grip_frame"]
    for t in range(cfg["frames"]):
        if keep or t <= start:
            xyz = initial
            angle = cfg["pickup_deg"] + 90
        else:
            xyz = initial + grips[t] - grips[start]
            angle = cfg["pickup_deg"] + 90 + yaw[t] - yaw[start]
        shift.Set(Gf.Vec3d(*xyz), t)
        heading.Set(float(angle), t)
    receipt["parcel"] = dict(source=path.name, sha256=sha256_file(path), size_xyz_m=extent.tolist(),
                             initial_center_m=initial.tolist(), attachment="seat" if keep else "two_hands",
                             gap_at_grip_m=None if keep else float(np.linalg.norm(grips[start] - initial)),
                             median_palm_span_m=None if keep else float(np.median(np.linalg.norm(across[start:], axis=1))))


def cast(stage, assets: Path, kit_root, case, cfg, receipt):
    """先解算骨架及最终修正，再从同一套骨骼派生持物与碰撞。"""
    create = begin_cast(stage, assets / "people/Isaac/People", kit_root, receipt)
    roles = _fall(stage, create, cfg) if case == "fall" else _porter(stage, create, cfg, case == "keep")
    bodies = {}
    for name, (sk, anim) in roles.items():
        bind(sk, anim)
        receipt[name].update(ground_contact(sk, anim, cfg["frames"], airborne=name == "Visitor"))
        bodies[name] = Skin(sk)
    if case != "fall":
        _parcel(stage, assets / "indoor/Isaac/Environments/Hospital/Props/SM_MedicalBag_01a.usd",
                cfg, bodies["Porter"], case == "keep", receipt)
    stage.RemovePrim("/Basis")
    stage.RemovePrim("/Source")
    return bodies
