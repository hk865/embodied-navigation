"""按掌骨局部标定握持设备，调整指尖和拍摄时的肩部朝向，不修改人物骨长。"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import blend, transform_array
from .laces import reach_arm


def viewing_angle(rig, q, tag):
    """用动捕的腕向为起点，让屏幕朝眼睛、后摄像头朝视线方向。"""
    wrist = rig.names.index("L_Hand")
    parent = rig.parent_orientation(q, wrist)
    yaw, down = (-.18, .52) if tag == "phone" else (0., .025)
    aim = Rotation.from_euler("ZYZ", [yaw, down, -np.pi/2])
    local = (parent.inv() * aim).as_quat()
    q[:, wrist] = blend(q[:, wrist], local, .76)


def reading_pose(rig, walk, t, q, offset):
    """在读屏片段里收肘。以本人的步行胸廓和双眼校准，使用同一掌心偏置反算腕位。"""
    chest = rig.parents[rig.arms["L"][0]]
    eyes = [rig.names.index(s + "_Eye") for s in ("L", "R")]
    base = walk[:, chest]
    eye = walk[:, :, :3, 3][:, eyes].mean(axis=1)
    torso = Rotation.from_matrix(base[:, :3, :3])
    relative = torso.inv().apply(eye - base[:, :3, 3]).mean(axis=0)
    world = rig.world(t, q)
    frame = Rotation.from_matrix(world[:, chest, :3, :3])
    basis = frame * torso.mean().inv()
    # 读屏时的自然持距短于举机取景。仰角和视线分别给定，避免将前臂与机背法线强行对齐。
    screen = world[:, chest, :3, 3] + frame.apply(relative)
    screen += basis.apply(Rotation.from_euler("ZY", [.33, .53]).apply([.49, 0., 0.]))
    wrist = rig.names.index("L_Hand")
    arm = rig.names.index("L_Upperarm")
    # 让持机一侧的肘、腕与掌根更接近直线，留出拇指活动所需的斜视角。
    aim = basis * Rotation.from_euler("ZYZ", [.10, .07, -np.pi/2])
    held = Rotation.from_matrix(world[:, wrist, :3, :3])
    target = Rotation.from_quat(blend(held.as_quat(), aim.as_quat(), .92))
    reach = world[:, wrist, :3, 3] - world[:, arm, :3, 3]
    goal = screen - target.apply(offset) + .17 * (reach - reach.mean(axis=0))
    parent = reach_arm(rig, world, q, "L", wrist, goal, basis.apply([.03, .23, -1.]))
    q[:, wrist] = (parent.inv() * target).as_quat()


class HandsetGrip:
    def __init__(self, rig, t, q):
        self.wrist = rig.names.index("L_Hand")
        joint = rig.world(t, q)
        wrist = joint[:, self.wrist]
        middle = joint[:, rig.hands[0], :3, 3]
        # 每个模型的掌长不同。机身的近边贴食指根，拇指在屏幕一侧，四指向背壳内扣。
        self.offset = np.einsum("nji,nj->ni", wrist[:, :3, :3], middle - wrist[:, :3, 3]) + [.042, .006, .018]
        self.indices, angles = [], []
        for finger in ("Index", "Mid", "Ring", "Pinky", "Thumb"):
            bends = (.30, .14, .05) if finger == "Thumb" else (.52, 1.12, .27)
            for i, angle in enumerate(bends, 1):
                self.indices.append(rig.names.index("L_" + finger + str(i)))
                angles.append([.0, .0, -angle])
        n = len(self.indices)
        source = Rotation.from_quat(q[:, self.indices].reshape(-1, 4))
        curve = Rotation.from_rotvec(np.tile(angles, (len(t), 1)))
        self.fingers = (source * curve).as_quat().reshape(len(t), n, 4)

    def targets(self, world, actors, models):
        matrices = world[actors, self.wrist].copy()
        matrices[:, :3, 3] += np.einsum("nij,nj->ni", matrices[:, :3, :3], self.offset[models])
        return transform_array(matrices)


def create_device(stage, path):
    """亮屏只在靠近拇指的一面。背壳、镜头和前面的文字行使用无语义的显示色。"""
    from pxr import UsdGeom, UsdPhysics

    device = UsdGeom.Xform.Define(stage, path)

    def plate(name, width, height, radius, color, y, depth, x=0., z=0.):
        outline = []
        for i, (u, v) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            for theta in np.linspace(i*np.pi/2, (i+1)*np.pi/2, 6, endpoint=radius < width/2):
                outline.append((x+u*(width/2-radius)+radius*np.cos(theta),
                                z+v*(height/2-radius)+radius*np.sin(theta)))
        n = len(outline)
        part = UsdGeom.Mesh.Define(stage, path + "/" + name)
        vertices = [(a, b, c) for b in (y-depth/2, y+depth/2) for a, c in outline]
        ids = list(range(n)) + list(reversed(range(n, 2*n)))
        for j in range(n):
            m = (j+1) % n
            ids.extend([m, j, j+n, m+n])
        part.CreateSubdivisionSchemeAttr("none")
        part.CreatePointsAttr(vertices)
        part.CreateFaceVertexCountsAttr([n, n] + [4]*n)
        part.CreateFaceVertexIndicesAttr(ids)
        part.CreateDisplayColorAttr([color])
        return part.GetPrim()

    case = plate("Case", .074, .154, .009, (.024, .033, .044), 0., .009)
    UsdPhysics.CollisionAPI.Apply(case)
    UsdPhysics.MeshCollisionAPI.Apply(case).CreateApproximationAttr("convexHull")
    plate("Screen", .067, .144, .006, (.19, .38, .58), -.0046, .0007)
    for i, width in enumerate((.045, .028, .049)):
        plate("Chat" + str(i), width, .013, .004, (.58, .72, .87), -.005, .0003, -.025+width/2, .039-.021*i)
    plate("Cover", .019, .032, .005, (.11, .14, .17), .0049, .001, .021, .053)
    for i in range(2):
        plate("Lens" + str(i), .011, .011, .0055, (.004, .006, .009), .0055, .0005, .021, .046+.013*i)
    UsdPhysics.RigidBodyAPI.Apply(device.GetPrim()).CreateKinematicEnabledAttr(True)
    return device, np.array([.074, .0109, .154])
