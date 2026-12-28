"""由可见人体蒙皮生成分骨骼凸包，独立检查碰撞体在 PhysX 中是否随动作移动。"""

import numpy as np
from scipy.spatial import ConvexHull


PARTS = {"Head", "Spine02", "Waist", "Hip"} | {
    side + "_" + name for side in ("L", "R")
    for name in ("Thigh", "Calf", "Foot", "Upperarm", "Forearm", "Hand")
}


def dominant_bones(body):
    """先为扭转骨与指关节找到所属肢段，再按各肢段蒙皮权重和选择主要附着骨。"""
    owners = [next((s for s in reversed(path.split("/")) if s in PARTS), "Hip") for path in body.paths]
    owner_ids = np.array([body.names.index(name) for name in owners])
    groups = np.unique(owner_ids)
    result = []
    for attr, skin in body.meshes:
        count = len(attr.Get())
        joints, weights = skin.ComputeVaryingJointInfluences(count)
        local = skin.GetJointOrder()
        mapping = [body.paths.index(str(path)) for path in local] if local else np.arange(len(owner_ids))
        labels = owner_ids[mapping][np.asarray(joints).reshape(count, -1)]
        w = np.asarray(weights).reshape(count, -1)
        scores = np.stack([(w * (labels == label)).sum(axis=1) for label in groups])
        result.append(groups[np.argmax(scores, axis=0)])
    return np.concatenate(result)


def surface_hull(points):
    """从真实表面选取最多 32 个支撑点，三角面数不超过 60，避免引擎二次截断。"""
    # 上下两极与等面积球面采样，避免按顶点序号抽稀导致鞋尖、鼻尖或手指整段漏掉。
    i = np.arange(30)
    z = 1 - 2 * (i + 0.5) / len(i)
    r = np.sqrt(1 - z*z)
    angle = i * np.pi * (3 - np.sqrt(5))
    axes = np.vstack([np.column_stack([r*np.cos(angle), r*np.sin(angle), z]), [0, 0, 1], [0, 0, -1]])
    selected = np.unique(np.argmax(points @ axes.T, axis=0))
    vertices = points[selected]
    hull = ConvexHull(vertices)
    faces = hull.simplices.copy()
    u, v, w = vertices[faces].transpose(1, 0, 2)
    flip = np.sum(np.cross(v - u, w - u) * hull.equations[:, :3], axis=1) < 0
    faces[flip] = faces[flip, ::-1]
    return vertices, faces, hull.equations


def create_hull(stage, path, points, faces):
    """离线动作与在线人物共用完全相同的凸包几何和刚体约束。"""
    from pxr import PhysxSchema, UsdGeom, UsdPhysics, Vt

    # Fabric 会跳过不可见网格自身的变换采样。运动刚体挂在父节点，只隐藏碰撞网格。
    body = UsdGeom.Xform.Define(stage, path)
    geom = UsdGeom.Mesh.Define(stage, path + "/Shape")
    geom.CreateSubdivisionSchemeAttr("none")
    geom.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    geom.CreateFaceVertexCountsAttr([3] * len(faces))
    geom.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.ravel(), dtype=np.int32)))
    geom.MakeInvisible()
    prim = geom.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    PhysxSchema.PhysxConvexHullCollisionAPI.Apply(prim).CreateHullVertexLimitAttr(128)
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim()).CreateKinematicEnabledAttr(True)
    location = body.AddTranslateOp()
    orientation = body.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)
    return location, orientation


def _animate_hull(stage, path, points, faces, poses):
    from pxr import Gf

    location, orientation = create_hull(stage, path, points, faces)
    for i, matrix in enumerate(poses):
        pose = Gf.Matrix4d(matrix.tolist()).RemoveScaleShear()
        location.Set(pose.ExtractTranslation(), i)
        orientation.Set(pose.ExtractRotationQuat(), i)


def bake_body(stage, name, body, count):
    """离线冻结逐帧变换，并测量近似凸包到真实表面顶点的最大外侧平面偏差。"""
    groups = dominant_bones(body)
    matrices = np.stack([body.matrices(i) for i in range(count)])
    samples = sorted(set([0, count - 1, *range(0, count, 10)]))
    vertices = [(body.points(t) @ body.world[:3, :3]) + body.world[3, :3] for t in samples]
    stats = {}
    for i in np.unique(groups):
        part = body.names[i]
        mask = groups == i

        def local(k):
            m = matrices[samples[k], i]
            return (vertices[k][mask] - m[3, :3]) @ m[:3, :3].T

        hull, faces, planes = surface_hull(local(0))
        _animate_hull(stage, f"/BodyShapes/{name}/{part}", hull, faces, matrices[:, i])
        error = np.concatenate([(local(k) @ planes[:, :3].T + planes[:, 3]).max(axis=1)
                                for k in range(len(samples))])
        stats[part] = dict(source_vertices=int(mask.sum()), support_points=len(hull), triangles=len(faces),
                           outside_p95_m=float(np.percentile(np.maximum(error, 0), 95)),
                           worst_plane_m=float(error.max()))
    return matrices, stats


def finish_mesh_jobs(app):
    """小型检查场景也需要排空异步几何任务，防止 Kit 关闭时任务组仍在使用中。"""
    from omni.physx.scripts.ifaces import get_physx_cooking_private_interface

    api = get_physx_cooking_private_interface()
    for _ in range(360):
        app.update()
        status = api.get_cooking_statistics()
        if status.total_scheduled_tasks == status.total_finished_tasks:
            return int(status.total_finished_tasks)
    raise RuntimeError("凸包转换仍未完成")


def check_dynamics(app, stage, matrices, names, parcel, fps):
    """在独立物理播放中向各人头部与包中心投射垂线，并持续复查最初的地面位置。"""
    import carb
    import omni.physx
    import isaacsim.core.experimental.utils.app as au
    from isaacsim.core.simulation_manager import SimulationManager

    targets = {key: values[:, names[key].index("Head"), 3, :3] for key, values in matrices.items()}
    if parcel is not None:
        targets["Parcel"] = parcel
    SimulationManager.enable_fabric(False)
    SimulationManager.setup_simulation(dt=0.005, device="cpu")
    carb.settings.get_settings().set_bool("/physics/updateToUsd", True)
    cooked = finish_mesh_jobs(app)
    query = omni.physx.get_physx_scene_query_interface()

    def ray(point):
        origin = carb.Float3(float(point[0]), float(point[1]), 3.0)
        hit = query.raycast_closest(origin, carb.Float3(0, 0, -1), 3.6)
        return dict(path=str(hit.get("collision", "")), height=float(hit["position"][2]) if hit["hit"] else None)

    rows = []
    count = len(next(iter(targets.values())))
    au.play()
    app.update()
    try:
        for i in range(int(np.ceil(count * 200 / fps))):
            SimulationManager.step(steps=1, update_fabric=False)
            omni.physx.get_physx_simulation_interface().fetch_results()
            omni.physx.get_physx_interface().update_transformations(False, True, False, False)
            if i % 20:
                continue
            seconds = float(SimulationManager.get_simulation_time())
            index = round(seconds * fps)
            if index >= count:
                break
            for name, points in targets.items():
                actual = ray(points[index])
                initial = ray(points[0])
                prefix = "/Parcel/" if name == "Parcel" else "/BodyShapes/" + name + "/"
                rows.append(dict(name=name, frame=index, physics_s=seconds, sample_m=points[index].tolist(),
                                 hit=actual, initial_site=initial, matched=actual["path"].startswith(prefix),
                                 initial_site_occupied=initial["path"].startswith(prefix)))
    finally:
        au.stop()
        finish_mesh_jobs(app)
    if stage.GetCompositionErrors():
        raise RuntimeError("检查物理场景时遇到组合错误")
    summary = {}
    for name in targets:
        samples = [row for row in rows if row["name"] == name]
        matched = [row for row in samples if row["matched"]]
        heights = [row["hit"]["height"] for row in matched]
        summary[name] = dict(rays=len(samples), matched=len(matched),
                             first_hit=samples[0]["matched"], last_hit=samples[-1]["matched"],
                             last_at_initial_site=samples[-1]["initial_site_occupied"],
                             initial_site_left=sum(not row["initial_site_occupied"] for row in samples),
                             min_z_m=min(heights, default=None), max_z_m=max(heights, default=None))
    return dict(checked_mesh_jobs=cooked, summary=summary, samples=rows)


def verify_motion(episode, summary, pavement):
    """一条命中不能排除只生成第一帧碰撞。比较离场前后和跌倒中段的真实形状。"""
    depart = {"fall": {"Walker", "Visitor"}, "parcel": {"Porter", "Parcel"}, "keep": set()}[episode]
    expected = {"Walker", "Staff", "Visitor"} if episode == "fall" else {"Porter", "Parcel"}
    if set(summary) != expected or not all(x["first_hit"] and x["last_hit"] for x in summary.values()):
        return False
    if any(summary[name]["last_at_initial_site"] for name in depart):
        return False
    if episode == "fall":
        visitor = summary["Visitor"]
        return visitor["min_z_m"] < pavement + 0.65 and visitor["max_z_m"] > pavement + 1.35
    if episode == "parcel":
        item = summary["Parcel"]
        return item["max_z_m"] - item["min_z_m"] >= 0.08
    return summary["Parcel"]["initial_site_left"] == 0
