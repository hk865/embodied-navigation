"""逐个预测历史平面快照到后续留出视角的测距，不读取图像强度或位姿真值。"""
import ctypes as ct
import struct

import numpy as np
import yaml

from .trajectory_score import poses


def snapshots(path):
    """依次读出实际提交后的叶子，不以点云再次拟合。"""
    with path.open("rb") as f:
        while header := f.read(12):
            stamp, n = struct.unpack("<dI", header)
            points = np.fromfile(f, "<f4", count=n*12).reshape(n, 12)
            if not np.isfinite(points).all():
                raise ValueError(f"nonfinite leaf at {stamp}")
            yield stamp, points


def renderer(lib, with_ids=False):
    """输入原点与射线向量，输出光轴深度或激光距离，未覆盖为缺测。"""
    native = ct.CDLL(str(lib))
    fn = native.render_leaf_ids if with_ids else native.render_leaves
    contiguous = np.ctypeslib.ndpointer
    f32 = contiguous(np.float32, flags="C_CONTIGUOUS")
    f64 = contiguous(np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [f32, ct.c_int, ct.c_double, f64, f64, ct.c_int,
                   ct.c_double, ct.c_double, f32]
    if with_ids:
        fn.argtypes += [contiguous(np.int32, flags="C_CONTIGUOUS")]
    fn.restype = ct.c_int

    def render(planes, h, origins, rays):
        origins = np.ascontiguousarray(np.broadcast_to(origins, rays.shape), dtype=float)
        rays = np.ascontiguousarray(rays, dtype=float)
        planes = np.ascontiguousarray(planes, dtype="f4")
        if planes.shape[1:] != (12,) or rays.shape[1:] != (3,) or not (
                np.isfinite(origins).all() and np.isfinite(rays).all()):
            raise ValueError("invalid ray or plane")
        out = np.empty(len(rays), dtype="f4")
        ids = [np.empty(len(rays), dtype=np.int32)] if with_ids else []
        if fn(planes, len(planes), h, origins, rays, len(rays), .4, 6., out, *ids):
            raise ValueError("bad root grid")
        return (out, ids[0]) if ids else out
    return render


class Depth:
    """M3DGR 的已对齐 Z 轴深度通道。"""

    def __init__(self, path, stride=8):
        self.step = stride
        with np.load(path) as f:
            self.time = f["time"]
            a = stride//2
            self.z = f["depth"][:, a::stride, a::stride].reshape(len(self.time), -1)/1000.

    def bind(self, folder, trace):
        f, c, poses_map = camera_poses(folder, {0: trace}, self.time)
        self.ok, self.p, self.r = poses_map[0]
        a, b = self.step//2, self.step
        v, u = np.mgrid[a:480:b, a:640:b]
        self.rays = np.stack(((u-c[0])/f[0], (v-c[1])/f[1], np.ones_like(u)), axis=2).reshape(-1, 3)

    def targets(self, i):
        idx = np.flatnonzero(self.ok[i] & (self.z[i] >= .4) & (self.z[i] <= 6))
        return idx, self.z[i, idx], self.p[i], self.rays[idx] @ self.r[i].T


class Laser:
    """Hilti 按原始索引留出，Avia 整通道留出。均按发射时刻插值。"""

    def __init__(self, path):
        with np.load(path) as f:
            self.time = f["scan_ns"] * 1.e-9
            self.offsets = f["offsets"]
            self.dt = f["dt_ns"].astype(float) * 1.e-9
            self.xyz = f["xyz"].astype(float)
            self.z = np.linalg.norm(self.xyz, axis=1)
            self.transform = np.eye(4)
            if "T_MID_Avia" in f:
                self.transform = f["T_MID_Avia"]
                self.z[f["tag"] != 16] = np.nan
            elif (f["index"] % 5 == 0).any():
                raise ValueError("overlapping samples")

    def bind(self, folder, trace):
        e = config(folder)["extrin_calib"]
        self.r = np.array(e["extrinsic_R"]).reshape(3, 3)
        self.t = np.array(e["extrinsic_T"])
        self.t = self.r @ self.transform[:3, 3] + self.t
        self.r = self.r @ self.transform[:3, :3]
        self.trace = trace

    def targets(self, i):
        a, b = self.offsets[i:i+2]
        ids = np.flatnonzero((self.z[a:b] >= .4) & (self.z[a:b] <= 6)) + a
        ok, p, r = poses(self.trace, self.time[i]+self.dt[ids], True)
        q = ids[ok]
        d = (self.xyz[q] / self.z[q, None]) @ self.r.T
        return q-a, self.z[q], p[ok]+r[ok]@self.t, np.einsum("ijk,ik->ij", r[ok], d)


def config(folder):
    return yaml.safe_load((folder/"frontend.yaml").read_text())["/**"]["ros__parameters"]


def predict(folder, source, render, gap, dst, query=None):
    """记录目标编号，只有同一输入视角与相同射线才参与后续比较。"""
    trace = np.loadtxt((query or folder)/"post_vio_odometry.tum", ndmin=2)
    cfg = config(folder)
    source.bind(folder, trace)
    width = cfg["lio"]["voxel_size"]
    rows, offsets, ids, truth, pred = [], [0], [], [], []
    for t, planes in snapshots(folder/"planes.bin"):
        i = int(np.argmin(np.abs(source.time-(t+gap))))
        delay = source.time[i]-t
        if delay <= 0 or abs(delay-gap) > .26:
            continue
        keys, z, p, rays = source.targets(i)
        if not len(keys):
            continue
        rows.append((t, i, delay, len(planes)))
        offsets.append(offsets[-1]+len(z))
        ids.append(keys)
        truth.append(z)
        pred.append(render(planes, width, p, rays))
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, frames=rows, offsets=offsets, ids=np.concatenate(ids).astype("i4"),
                        truth=np.concatenate(truth).astype("f4"), pred=np.concatenate(pred))


def summarize(paths, select=None):
    """完整目标、各自可见分母、共同可见分母分列。"""
    ref, errors, leaves = {}, {}, {}
    for name, path in paths.items():
        with np.load(path) as f:
            arrays = dict(frames=f["frames"][:, :3], ids=f["ids"],
                          offsets=f["offsets"], truth=f["truth"])
            if not ref:
                ref = arrays
            if any(not np.array_equal(ref[key], a) for key, a in arrays.items()):
                raise ValueError(f"different target rays: {name}")
            errors[name] = np.abs(f["pred"]-arrays["truth"])
            leaves[name] = np.median(f["frames"][:, 3])
    use = np.ones(len(ref["truth"]), dtype=bool) if select is None else select(ref)
    common = use & np.logical_and.reduce([np.isfinite(e) for e in errors.values()])

    def partial(e):
        return dict(n=len(e), median_mm=1000*np.median(e), p90_mm=1000*np.percentile(e, 90),
                    hit=float((e <= .10).mean()))

    out = {"views": len(ref["frames"]), "rays": int(use.sum()),
           "delay_s": np.percentile(ref["frames"][:, 2], [0, 50, 100]).tolist()}
    for arm, e in errors.items():
        valid = use & np.isfinite(e)
        out[arm] = dict(coverage=float(valid.sum()/use.sum()), leaves=float(leaves[arm]),
                        hit=float((e[use] <= .10).mean()), native=partial(e[valid]),
                        common=partial(e[common]))
    return out


def camera_poses(path, traces, times):
    def load(name):
        return yaml.safe_load((path / name).read_text())["/**"]["ros__parameters"]

    c = load("camera.yaml")
    e = load("frontend.yaml")["extrin_calib"]
    rci = np.array(e["Rcl"]).reshape(3, 3) @ np.array(e["extrinsic_R"]).reshape(3, 3).T
    pci = np.array(e["Pcl"]) - rci @ np.array(e["extrinsic_T"])
    ric = np.linalg.inv(rci)
    pic = -ric @ pci
    result = {}
    for k, tr in traces.items():
        ok, p, r = poses(tr, times, True)
        result[k] = ok, p + r @ pic, r @ ric
    return np.array([c["cam_fx"], c["cam_fy"]]), np.array([c["cam_cx"], c["cam_cy"]]), result
