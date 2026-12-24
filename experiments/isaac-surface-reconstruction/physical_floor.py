"""在独立 Isaac 会话中检验重建办公室的支撑和静态碰撞。原始三角形仅用于独立评估。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from native_contact import gravity, static_mesh, probes_at


def floor_grid():
    """在建模区域内部按十厘米布点，对比两侧实际物理查询。"""
    y, x = np.mgrid[-57:58, -52:53]
    return np.stack((x, y), axis=2).astype(float)*.1


def original_meshes(source, center):
    """只选落入测试房间的可见原始三角面，不读简化碰撞体或仿真兜底地面。"""
    from pxr import Usd, UsdGeom

    original = Usd.Stage.Open(str(source))
    boxes = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    cache = UsdGeom.XformCache()
    xy = floor_grid()
    lo = center + [*xy[0, 0], -.12] - [.18, .18, 0.]
    hi = center + [*xy[-1, -1], 3.2] + [.18, .18, 0.]
    for prim in original.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        geom = UsdGeom.Mesh(prim)
        if geom.ComputeVisibility() == "invisible" or geom.ComputePurpose() not in ("default", "render"):
            continue
        box = boxes.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            continue
        if (np.asarray(box.GetMax()) < lo).any() or (np.asarray(box.GetMin()) > hi).any():
            continue
        vertices = np.asarray(geom.GetPointsAttr().Get())
        transform = np.asarray(cache.GetLocalToWorldTransform(prim))
        if not np.all(np.asarray(geom.GetFaceVertexCountsAttr().Get()) == 3):
            raise ValueError(f"参考模型存在非三角面 {prim.GetPath()}")
        world = vertices @ transform[:3, :3] + (transform[3, :3] - center)
        triangles = np.asarray(geom.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        yield world, triangles


def add_geometry(stage, name, vertices, faces):
    """仅在临时测试场景启用静态三角碰撞。"""
    from pxr import UsdGeom, Vt

    surface = UsdGeom.Mesh.Define(stage, "/World/" + name)
    surface.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(vertices, dtype=np.float32)))
    surface.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    surface.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.ravel(), dtype=np.int32)))
    surface.CreateSubdivisionSchemeAttr("none")
    surface.CreateDoubleSidedAttr(True)
    static_mesh(surface.GetPrim())


def layer(asset, info):
    """在独立清单中只给主体三角面启用碰撞，视觉补充层不参与。"""
    from pxr import UsdGeom, Usd

    path = asset/"collision.usda"
    scene = Usd.Stage.CreateNew(str(path))
    scene.GetRootLayer().subLayerPaths = ["./primary.usda"]
    UsdGeom.SetStageUpAxis(scene, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(scene, 1.)
    scene.SetDefaultPrim(scene.GetPrimAtPath("/Reconstruction"))
    gravity(scene)
    for node in info["nodes"]:
        if "display_offset_m" not in node:
            prim = scene.GetPrimAtPath("/Reconstruction/"+node["name"]+"/Surface")
            static_mesh(prim)
    scene.GetRootLayer().Save()


def write_layer(asset, mesh, filename):
    """将接触面与视觉层分开存放。该层不可见，不会改变渲染、光照或原有模型。"""
    from pxr import Usd, UsdGeom


    info = load_json(asset/"scene.json")
    center = np.array(info["origin"])
    proxy = Usd.Stage.CreateNew(str(asset/filename))
    UsdGeom.SetStageUpAxis(proxy, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(proxy, 1.)
    proxy.GetRootLayer().subLayerPaths = ["./primary.usda"]
    proxy.SetDefaultPrim(proxy.GetPrimAtPath("/Reconstruction"))
    gravity(proxy)
    add_geometry(proxy, "Support", mesh.vertices-center, mesh.faces)
    surface = UsdGeom.Mesh(proxy.GetPrimAtPath("/World/Support"))
    surface.CreateVisibilityAttr("invisible")
    proxy.GetRootLayer().Save()


def prepare(app, args, ctx):
    """在独立场景加载待测地面与物理查询装置。"""
    from pxr import UsdGeom, UsdPhysics

    info = load_json(args.asset/"scene.json")
    center = np.array(info["origin"])
    result = {}
    if args.original or args.mesh:
        ctx.new_stage()
        stage = ctx.get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        gravity(stage)
        if args.original:
            result["reference"] = sha256_file(args.original)
            for i, (xyz, triangles) in enumerate(original_meshes(args.original, center)):
                add_geometry(stage, f"Reference_{i}", xyz, triangles)
        else:
            result["mesh"] = sha256_file(args.mesh)
            with np.load(args.mesh) as arrays:
                add_geometry(stage, "Measured", arrays["vertices"] - center, arrays["faces"])
    elif args.proxy:
        if args.shape:
            from surface_mesh import load
            result["mesh"] = sha256_file(args.shape)
            write_layer(args.asset, load(args.shape), args.proxy)
        ctx.open_stage(str(args.asset/args.proxy))
        for _ in range(10):
            app.update()
        stage = ctx.get_stage()
        result["assets"] = {n: sha256_file(args.asset/n) for n in (args.proxy, "primary.usda", "scene.usdc")}
        active = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
        if active != ["/World/Support"]:
            raise ValueError("隐藏碰撞层与渲染层未隔离")
    else:
        overlay = args.asset/"collision.usda"
        if not overlay.is_file():
            layer(args.asset, info)
        ctx.open_stage(str(overlay))
        for _ in range(10):
            app.update()
        stage = ctx.get_stage()
        result["assets"] = {n: sha256_file(args.asset/n) for n in ("collision.usda", "primary.usda", "scene.usdc")}
        for node in info["nodes"]:
            prim = stage.GetPrimAtPath("/Reconstruction/"+node["name"]+"/Surface")
            if prim.HasAPI(UsdPhysics.CollisionAPI) != ("display_offset_m" not in node):
                raise ValueError("碰撞启用范围不符")
    stage.SetEditTarget(stage.GetSessionLayer())
    colliders = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    result.update(meshes=len(colliders), faces=sum(len(UsdGeom.Mesh(p).GetFaceVertexCountsAttr().Get()) for p in colliders),
                  origin=center.tolist())
    return stage, result


def query_grid(scene):
    """向下量测第一层支撑，另用六个高度球面检查柱状空间的碰撞。"""
    import carb

    xy = floor_grid()
    hits = np.full(xy.shape[:2], np.nan)
    z = np.arange(6)*.13+.12
    blocked = np.zeros((*hits.shape, len(z)), bool)
    ray = carb.Float3(0., 0., -1.)
    for i, j in np.ndindex(hits.shape):
        x, y = xy[i, j]
        record = scene.raycast_closest(carb.Float3(x, y, .85), ray, .97, True)
        if record["hit"]:
            hits[i, j] = record["position"][2]
        for k, h in enumerate(z):
            blocked[i, j, k] = scene.overlap_sphere_any(.095, carb.Float3(x, y, h))
    return dict(xy=xy, height=hits, occupied=blocked, levels=z, radius=.095)


def run(app, args):
    """执行地面支撑和静态碰撞查询并保存结果。"""
    import omni.physx
    import omni.timeline
    import omni.usd
    from pxr import UsdGeom
    from isaacsim.core.simulation_manager import SimulationManager

    args.out.mkdir(exist_ok=False, parents=True)
    stage, summary = prepare(app, args, omni.usd.get_context())
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_time_codes_per_second(120.)
    timeline.play()
    for _ in range(16):
        app.update()
    grid = query_grid(omni.physx.get_physx_scene_query_interface())
    np.savez_compressed(args.out/"grid.npz", **grid)
    summary["grid"] = sha256_file(args.out/"grid.npz")
    floor = np.abs(grid["height"]) <= .04
    print("碰撞体和有效地面", summary["meshes"], summary["faces"], floor.sum(), flush=True)
    if args.selection:
        indices = np.asarray(load_json(args.selection)["indices"], dtype=int)
    else:
        # 原始场景独立选出各自互不接触的落球位置，所有重建共用这个清单。
        if not args.original:
            raise ValueError("重建模型需使用原始场景固定的测试位置")
        sample = np.zeros_like(floor)
        i, j = args.phase
        sample[i::7, j::7] = True
        indices = np.argwhere(floor & ~grid["occupied"].any(2) & sample)
        atomic_write_json(args.out/"probes.json", dict(indices=indices.tolist(), grid=summary["grid"], phase=args.phase))
    centers = grid["xy"][tuple(indices.T)]
    initial = np.column_stack([centers, np.full(len(centers), .22)])
    probes_at(stage, initial, .03, .05)
    balls = [UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/Probe_{i}")) for i in range(len(initial))]
    samples = []
    for i in range(120):
        app.update()
        xyz = np.array([list(ball.ComputeLocalToWorldTransform(0).ExtractTranslation()) for ball in balls])
        samples.append([float(SimulationManager.get_simulation_time()), *xyz.ravel()])
    timeline.stop()
    samples = np.array(samples)
    if samples[-1, 0]-samples[0, 0] < .5 or np.median(xyz[:, 2]) > .17:
        raise ValueError("全局探针未正常步进")
    np.savez_compressed(args.out/"positions.npz", start=initial, sample=samples, indices=indices)
    summary.update(balls=len(xyz), radius=.03, mass=.05, positions=sha256_file(args.out/"positions.npz"),
                   falls=int((xyz[:, 2] < -.02).sum()), final_height=np.percentile(xyz[:, 2], [0, 50, 100]).tolist())
    atomic_write_json(args.out/"audit.json", summary, indent=2)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("out", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--original", type=Path)
    group.add_argument("--mesh", type=Path)
    group.add_argument("--proxy", help="同一目录中独立的碰撞代理场景")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--phase", type=int, nargs=2, choices=range(7), default=[2, 3],
                        help="参考场景七格采样的行列起点，独立复测时更改")
    parser.add_argument("--shape", type=Path, help="导出隐藏碰撞体的三角面")
    opts = parser.parse_args()
    sys.argv = sys.argv[:1]
    from office_capture import start
    simulator = start()
    try:
        run(simulator, opts)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        simulator.close()
