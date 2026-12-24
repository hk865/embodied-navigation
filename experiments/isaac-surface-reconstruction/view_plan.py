"""预先冻结独立的训练轨迹、留出轨迹和空间范围。坐标单位为米。"""

import argparse
from pathlib import Path
import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json


RUST = [.64, .176, .055]
TEAL = [.024, .28, .30]
LIGHTS = [[[-12.5, 1.8, 2.6], .34, 1700, 4700], [[-9.3, -1.2, 2.5], .38, 1200, 7000]]
OFFICE = "build_cache/offline_office_freeze_20261111T030623Z/office_deinstanced_flattened.usdc"
LASER = "runtime_assets/sensors/isaacsim_6_0_1_rc7/OS1_REV6_32ch10hz1024res.usd"


def placement(asset, x, y, z=.001, turn=0., **style):
    """给出资产在场景中的位置与转向。"""
    return dict(prim="/Root/" + asset, base=[x, y, z], turn=turn, **style)


def pose(eye, target, split):
    """按相机位置、注视点和数据划分登记机位。"""
    return dict(eye=np.round(eye, 7).tolist(), target=np.round(target, 7).tolist(), split=split)


def chair(dark):
    """三圈螺旋扫描。额外留出斜视和更接近地面、头顶的视线。"""
    views = []
    for i in range(145):
        t = 2*np.pi*i/48 + 1.1
        z = .24 + i / 144 * 1.85 + .13*np.sin(2*t)
        r = 1.40 + .1*np.cos(t*3) - .22*max(0., z - 1.2)
        views.append(pose([-11+r*np.cos(t), r*np.sin(t), z], [-11, 0, .57], "train"))
    for i in range(36):
        t = 2*np.pi*i/36 + .27
        z = [.92+.25*np.sin(t), .125, 2.30][i % 3]
        r = [1.57, 1.55, .90][i % 3]
        views.append(pose([-11+r*np.cos(t), r*np.sin(t), z], [-11, 0, .55], "test"))
    move = placement("SM_ChairOffice8", -11., 0.)
    if not dark:
        move["fabric"] = RUST
    return dict(arrangement=[move], lights=LIGHTS, views=views,
                region=[[-11.53, -.53, .008], [-10.47, .53, 1.28]])


def lounge_path(intervals):
    """起伏轨迹用相同的解析函数取样，让停稳与连续采集有精确对应的曝光机位。"""
    views = []
    for i in range(intervals+1):
        t = 2*np.pi*i/intervals + .7
        eye = [-11+2.76*np.cos(t), .22+3.08*np.sin(t), 1.34+.58*np.sin(3*t-.7)]
        target = [-11+.15*np.sin(t*2), .23+.17*np.sin(t), .62+.08*np.cos(t*2)]
        views.append(pose(eye, target, "train"))
    return views


def travel(intervals, office=False):
    """以每秒六十次的仿真步进移动，回放独立停稳采集的留出视角做评估。"""
    room = library(intervals * 6) if office else lounge()
    if office:
        room["views"] = [v for v in room["views"] if v["split"] == "train"]
    else:
        room["views"] = lounge_path(intervals * 6)
    room["ticks_per_scan"] = 6
    room["render_ahead"] = 2
    return room


def lounge():
    """同一条起伏回环穿过不同遮挡关系，另留出近距、正常和俯视轨迹。"""
    moves = [placement("SM_ChairOffice8", -10.03, -.56, turn=67., fabric=RUST),
             placement("SM_ChairOffice3", -10.02, .56, turn=-83., fabric=[.91, .52, .14]),
             placement("SM_Sofa_598", -12.05, 0., .011, tint=TEAL),
             placement("SM_TableC6", -11., 0., tint=[.43, .26, .145]),
             placement("SM_Plant9", -11.88, 1.7, turn=70.),
             placement("SM_CoffeeToGo7", -10.85, -.36, .451, turn=25.),
             placement("SM_NotebookOpen6", -10.98, .02, .451, turn=10.),
             placement("SM_Plant14", -11.11, .435, .451)]
    views = lounge_path(144)
    for i in range(36):
        t = 2*np.pi*i/36 + .249
        r = [2.48, 3.0, 2.14][i % 3]
        z = [1.46, .49, 2.38][i % 3]
        views.append(pose([-11+r*np.cos(t), .24+(r+.39)*np.sin(t), z], [-11., .21, .58], "test"))
    return dict(arrangement=moves, lights=LIGHTS, views=views,
                region=[[-13.5, -2.36, -.10], [-8.45, 2.85, 2.04]])


def revisit():
    """将杯子横移后再绕桌采样，姿态锚定和留出规则同大回环。"""
    scene = lounge()
    cup = next(item for item in scene["arrangement"] if item["prim"].endswith("/SM_CoffeeToGo7"))
    cup["base"][0] -= .285
    views = []
    for i in range(49):
        t = 2*np.pi*i/48 - 1.23
        eye = [-11+.51*np.cos(t), -.36+.58*np.sin(t), 1.32+.24*np.sin(2*t+.4)]
        views.append(pose(eye, [-11., -.36, .47], "train"))
    for i in range(18):
        t = 2*np.pi*i/18 + .257
        eye = [-11+.48*np.cos(t), -.36+.57*np.sin(t), [.96, 1.19, 1.66][i % 3]]
        views.append(pose(eye, [-11., -.36, .47], "test"))
    scene.update(views=views, region=[[-11.36, -.68, .38], [-10.64, -.05, .68]])
    return scene


def occlusion(recess, moved):
    """固定托盘外缘和全部机位。杯子遮蔽时、移开后各跑一次平底与凹底。"""
    scene = revisit()
    cup = next(item for item in scene["arrangement"] if item["prim"].endswith("/SM_CoffeeToGo7"))
    if not moved:
        cup["base"] = [-10.85, -.36, .475]
    scene["coaster"] = dict(base=[-10.85, -.36, .451], height=.024, radius=.128,
                            opening=.018, depth=.022 if recess else 0.)
    return scene


def library(intervals=300):
    """保留办公室原始陈设，走过书柜、会议桌和走道，沿途分别扫视立面和低矮家具。"""
    from scipy.interpolate import CubicSpline

    controls = np.array([
        [-2.85, 37.9, 1.48, 31, -7], [-1.38, 37.46, 1.35, 4, -16],
        [.82, 36.67, 1.16, 40, -9], [2.74, 36.57, 1.66, 87, -21],
        [4.66, 36.84, 1.63, 127, -9], [4.81, 38.62, 1.13, 157, -16],
        [4.89, 40.41, .92, 205, -12], [4.73, 42.46, 1.36, 214, -22],
        [4.61, 43.77, 1.49, 167, -8], [4.24, 45.50, 1.39, 130, 3],
        [3.98, 45.96, 1.27, 83, 8], [3.05, 46.38, 1.68, 44, -4],
        [2.14, 46.44, 1.75, 108, -11], [1.25, 46.30, 1.63, 160, -9],
        [.13, 45.54, 1.16, 240, 5], [.04, 43.47, 1.45, 315, -16],
        [.71, 41.75, 1.37, 349, -25], [.32, 40.39, 1.65, 386, -15],
        [-.66, 40.76, 1.23, 428, -3], [-.18, 42.69, 1.46, 416, -11],
        [.54, 43.83, 1.28, 385, -4], [1.79, 43.64, 1.61, 428, -10],
        [3.21, 43.74, 1.76, 465, -19], [2.51, 43.65, 1.59, 521, -6],
        [.35, 43.94, 1.26, 551, 4], [-2.52, 45.61, 1.37, 506, -3],
        [-3.16, 46.30, 1.46, 441, -9], [-3.17, 45.03, 1.63, 378, -6],
        [-3.46, 42.59, 1.51, 339, -16], [-2.63, 40.74, 1.20, 294, 3],
        [-2.80, 38.80, 1.35, 334, -8], [-2.85, 37.90, 1.48, 391, -7],
    ])
    duration = np.linalg.norm(np.diff(controls, axis=0) / [.18, .18, .18, 5.5, 5.5], axis=1)
    knots = np.r_[0, np.cumsum(duration)]
    spline = CubicSpline(knots, controls)
    views = []

    def shot(t, test):
        x, y, z, yaw, pitch = spline(t)
        a = np.radians(yaw)
        if test:
            x -= .12*np.sin(a)
            y += .12*np.cos(a)
            z += .23*np.cos(t*.15)
            a += .09*np.cos(t*.07)
            pitch -= 6*np.sin(.05*t)
        return pose([x, y, z], [x+np.cos(a), y+np.sin(a), z+np.tan(np.radians(pitch))],
                    "test" if test else "train")

    views.extend(shot(t, False) for t in np.linspace(0., knots[-1], intervals+1))
    views.extend(shot(t, True) for t in np.linspace(.045, .975, 54)*knots[-1])
    return dict(arrangement=[], lights=[], views=views,
                region=[[-5.02, 35.48, -.10], [6.05, 47.51, 3.12]])


def reverse():
    """沿同一走廊反向扫视，改变高度。复核机位分为低位、高位、侧向三组。"""
    scene = library()
    primary = [row for row in scene["views"] if row["split"] == "train"]
    views = []
    for i, item in enumerate(reversed(primary)):
        t = 2*np.pi*i/(len(primary)-1)
        focus = np.asarray(item["target"])
        camera = np.array(item["eye"])
        dx, dy, _ = focus-camera
        eye = camera + [.08*dy, -.08*dx, 0.]
        eye[2] = 1.3-.54*np.cos(4*t)
        target = eye + [-dx, -dy, -.15+.30*np.cos(4*t)]
        views.append(pose(eye, target, "train"))
    for i in range(90):
        item = primary[int(1.5+(i+.5)*(len(primary)-3)/90)]
        a = i % 3
        x, y, _ = item["eye"]
        dx, dy, _ = np.array(item["target"])-item["eye"]
        turn = np.arctan2(dy, dx)+[.43, 2.73, -1.39][a]
        offset = [-.06, .06, .16][a]
        eye = [x-offset*dy, y+offset*dx, [.46, 2.12, 1.12][a]]
        target = eye+np.array([np.cos(turn), np.sin(turn), [.09, -.32, -.12][a]])
        views.append(pose(eye, target, "test"))
    scene["views"] = views
    return scene


def desks(moving):
    """用原办公区的连续工位检验重复物体和遮挡。伴随位姿的高度、视线与训练分开。"""
    from scipy.interpolate import CubicSpline

    controls = np.array([
        [-20.5, 33.9, 1.51, 45., -17.], [-18.8, 33.55, 1.24, 81., -19.],
        [-16., 33.57, 1.34, 95., -18.], [-14., 34.36, 1.7, 145., -25.],
        [-13.5, 36.7, 1.4, 194., -14.], [-15., 37.4, 1.12, 178., -12.],
        [-15.5, 40., 1.57, 160., -20.], [-15., 42.8, 1.3, 164., -10.],
        [-13.1, 43.5, 1.55, 145., -14.], [-12.65, 45., 1.28, 179., -12.],
        [-13.7, 46.9, 1.51, 235., -21.], [-16., 47.4, 1.16, 270., -16.],
        [-18.5, 47.25, 1.6, 259., -18.], [-21.4, 46.99, 1.47, 295., -15.],
        [-22.35, 45., 1.43, 355., -16.], [-21.7, 43.7, 1.41, 398., -12.],
        [-20.65, 42.7, 1.07, 392., -9.], [-20.77, 40.8, 1.37, 360., -15.],
        [-21.5, 38.92, 1.55, 373., -21.], [-21.4, 36.8, 1.46, 333., -17.],
        [-21.65, 35.2, 1.11, 358., -9.], [-20.5, 33.9, 1.51, 405., -17.],
    ])
    intervals = np.linalg.norm(np.diff(controls, axis=0)/[.17, .17, .17, 5., 5.], axis=1)
    knots = np.r_[0., intervals.cumsum()/intervals.sum()]
    controls[:, 3] -= 360.*knots
    path = CubicSpline(knots, controls, bc_type="periodic")

    def shot(s, index=None):
        x, y, z, yaw, pitch = path(s)
        az = np.radians(yaw + 360.*s)
        if index is not None:
            x += .16*np.cos(az)
            y += .16*np.sin(az)
            z, pitch = [(.57, 8.), (1.33, -15.), (2.04, -33.)][index % 3]
            az += .24*np.cos(9*s)
        return pose([x, y, z], [x+np.cos(az), y+np.sin(az), z+np.tan(np.radians(pitch))],
                    "train" if index is None else "test")

    interval_count = 252*(6 if moving else 1)
    scene = dict(views=[shot(t) for t in np.linspace(0., 1., interval_count+1)], arrangement=[],
                 lights=[], region=[[-22.1, 34.2, .04], [-13.55, 46.5, 2.04]])
    if moving:
        scene.update(ticks_per_scan=6, render_ahead=2)
    else:
        scene["views"].extend(shot(t, i) for i, t in enumerate((np.arange(60)+.37)/60.))
    return scene


def sector(asset):
    """完整采集过程与里程计都限制在正面扇区，背后只用于独立评分。"""
    settings = {
        "seat": (placement("SM_ChairOffice8", -11., 0., turn=16.), 1.54, .57, .55, 1.30),
        "table": (placement("SM_TableC6", -11., 0., turn=69., tint=[.43, .26, .145]), 1.68, .24, .82, .67),
        "leaves": (placement("SM_Plant9", -11., 0., turn=41.), 1.90, .73, .77, 1.74),
    }
    model, radius, height, crop, top = settings[asset]
    views = []
    for s in np.linspace(0., 1., 81):
        az = np.pi/2+.96*np.sin(3*np.pi*s-.4)
        distance = radius+.11*np.cos(4*np.pi*s)
        z = .18+top*.99*s
        eye = [-11.+distance*np.cos(az), distance*np.sin(az), z]
        views.append(pose(eye, [-11., 0., height], "train"))
    for i, az in enumerate(np.arange(36)*np.pi/18.+.19):
        distance = radius*[1.07, .97, .88][i % 3]
        eye = [-11.+distance*np.cos(az), distance*np.sin(az), [height+.07, .14, top+.56][i % 3]]
        views.append(pose(eye, [-11., 0., height], "test"))
    return dict(arrangement=[model], lights=LIGHTS, views=views,
                region=[[-11.-crop, -crop, .01], [-11.+crop, crop, top]])


def plan(name):
    """返回指定场景预先冻结的轨迹与空间范围。"""
    if name in ("chair", "dark"):
        scene = chair(name == "dark")
    elif name in ("desks", "aisle"):
        scene = desks(name == "aisle")
    elif name in ("seat", "table", "leaves"):
        scene = sector(name)
    elif name.startswith(("flat_", "socket_")):
        scene = occlusion(name.startswith("socket_"), name.endswith("_open"))
    elif name == "tour":
        scene = travel(300, office=True)
    elif name in ("walk", "brisk", "sprint"):
        scene = travel({"walk": 288, "brisk": 144, "sprint": 72}[name])
    elif name == "revisit":
        scene = revisit()
    elif name == "reverse":
        scene = reverse()
    elif name == "library":
        scene = library()
    else:
        scene = lounge()
    return dict(camera=[960, 720, 604], office=OFFICE, laser=LASER, **scene)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["chair", "dark", "walk", "brisk", "sprint", "tour", "lounge", "library", "reverse", "revisit",
                                         "flat_hidden", "flat_open", "socket_hidden", "socket_open",
                                         "seat", "table", "leaves", "desks", "aisle"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    atomic_write_json(args.out, plan(args.scene), indent=2)
