"""把同步标定的光学深度转成锚局部有限面和首回波，交给统一地图独立验真。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from importlib import import_module
from threading import RLock
from time import monotonic_ns

import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points
from .rgbd_objects import ObjectCamera, measured_box


@dataclass(frozen=True)
class DepthTile:
    pixels: tuple
    points_K: np.ndarray
    polygon_K: tuple
    normal_K: tuple
    component: str
    role: str
    z_range: tuple


def _as_rows(matrix):
    return tuple(tuple(map(float, p)) for p in matrix)


def measure_view(view, anchor_pose, base_z):
    """在标定光学系反投影，按有深度连续证据的像素片保留实测四边界点。"""
    if not view.calibrated_pose:
        return (), ()
    depth = np.asarray(view.depth_m, dtype=float)
    if depth.ndim == 3:
        depth = depth[:, :, 0]
    h, w = depth.shape
    if min(w, h) < 3:
        return (), ()
    k = np.asarray(view.K)
    camera = PinholeCamera(k[0, 0], k[1, 1], k[0, 2], k[1, 2])
    local = inverse_transform(anchor_pose) @ view.T_world_camera
    tile = max(4, int(np.ceil(max(h, w) / 12)))
    rays, tiles = [], []
    vertical = {}
    for v in range(0, h - 2, tile):
        for u in range(0, w - 2, tile):
            v1, u1 = min(v + tile, h - 1), min(u + tile, w - 1)
            patch = depth[v:v1 + 1, u:u1 + 1]
            cy, cx = (v1 + v) // 2, (u1 + u) // 2
            d = depth[cy, cx]
            if np.isfinite(d) and 0.05 < d <= 10.:
                hit = local[:3, :3] @ camera.backproject(cx, cy, d) + local[:3, 3]
                rays.append((f'{cx}.{cy}', tuple(local[:3, 3]), tuple(hit)))
            if not np.all(np.isfinite(patch) & (patch > 0.05) & (patch <= 10.)):
                continue
            # 同一四边形的全像素深度均须落在拟合面上，深度断层和孔洞不能补平。
            y, x = np.mgrid[v:v1 + 1, u:u1 + 1]
            image = camera.backproject(x, y, patch)
            corners = image[[0, 0, -1, -1], [0, -1, -1, 0]]
            n = np.cross(corners[1] - corners[0], corners[3] - corners[0])
            norm = np.linalg.norm(n)
            if norm < 1e-6:
                continue
            n /= norm
            if np.max(np.abs((image - corners[0]) @ n)) > 0.025:
                continue
            if (corners.mean(axis=0) @ n) > 0:
                n = -n
            n_world = view.T_world_camera[:3, :3] @ n
            normal = local[:3, :3] @ n
            boundary = transform_points(local, corners)
            world_z = corners @ view.T_world_camera[2, :3] + view.T_world_camera[2, 3]
            role = 'other'
            if n_world[2] >= 0.97:
                role = 'floor' if np.max(np.abs(world_z - base_z)) <= 0.11 else 'support_surface'
            elif abs(n_world[2]) <= 0.20:
                role = 'vertical'
            # 用采集时的重力对齐平面对跨宿主重叠片粗分组；核心还复核距离、方向与有限面的交叠。
            plane_point = view.T_world_camera[:3, :3] @ corners[0] + view.T_world_camera[:3, 3]
            bins = (*np.rint(n_world / 0.12).astype(int), int(np.rint((plane_point @ n_world) / 0.1)))
            component = role + '/' + '.'.join(map(str, bins))
            if role == 'vertical':
                zrange = vertical.setdefault(component, [float('inf'), -float('inf')])
                zrange[0] = min(zrange[0], world_z.min())
                zrange[1] = max(zrange[1], world_z.max())
            # 采样保留至少三排三列供核心重分桶；四角与所有参与矩的采样均可追溯至像素。
            ys = np.unique(np.linspace(0, patch.shape[0] - 1, min(7, patch.shape[0])).astype(int))
            xs = np.unique(np.linspace(0, patch.shape[1] - 1, min(7, patch.shape[1])).astype(int))
            yy, xx = np.meshgrid(ys, xs, indexing='ij')
            points = transform_points(local, image[yy, xx].reshape(-1, 3))
            samples = tuple(f'{u+px}.{v+py}' for px, py in zip(xx.ravel(), yy.ravel()))
            tiles.append(DepthTile(samples, points, _as_rows(boundary), tuple(normal), component, role,
                                   (float(world_z.min()), float(world_z.max()))))
    classified = []
    for t in tiles:
        if t.role == 'vertical':
            z0, z1 = vertical[t.component]
            role = 'wall' if z0 <= base_z + 0.18 and z1 >= base_z + 1.65 else 'other'
            t = DepthTile(t.pixels, t.points_K, t.polygon_K, t.normal_K, t.component, role, t.z_range)
        classified.append(t)
    return tuple(classified), tuple(rays)


@dataclass(frozen=True)
class BodySample:
    capture_id: str
    sequence: int
    end_offset: int
    observed_ns: int
    learned_ns: int
    anchor_id: str
    local_xyz: tuple
    original_xyz: tuple


@dataclass(frozen=True)
class TrajectoryCoverage:
    coverage: object
    trajectory_segments: tuple

    def __getattr__(self, name):
        return getattr(self.coverage, name)


class RGBDMapCapture:
    """同一捕获的所有相机在一个事务中提交，回环只重发宿主位姿。"""

    def __init__(self, core, types, events, moments):
        self.core = core
        self.types = types
        self.events = events
        self.moments = moments
        self.completed = set()
        self._object_cameras = {}
        self._object_views = set()
        self._body_samples = []
        self._sequence = 0
        self._lock = RLock()

    def break_trajectory(self):
        with self._lock:
            self._sequence += 1

    def _with_body(self, snapshot):
        key = snapshot.key
        segments = []
        previous = None
        for sample in self._body_samples:
            if sample.end_offset > key.end_offset or max(sample.observed_ns, sample.learned_ns) > key.as_of_ns:
                previous = None
                continue
            pose = snapshot.anchors.get(sample.anchor_id)
            if pose is None:
                previous = None
                continue
            point = np.asarray(pose)[:3, :3] @ sample.local_xyz + np.asarray(pose)[:3, 3]
            if previous is not None and sample.sequence == previous[0].sequence:
                # 相机共同捕获只留一个机身点；修订不产生位移，跳转或静止不能充当穿门证据。
                distance = np.linalg.norm(np.subtract(sample.original_xyz, previous[0].original_xyz))
                if 0.01 < distance <= 1.5 and np.linalg.norm(point - previous[1]) <= distance + 0.20:
                    segments.append((tuple(previous[1]), tuple(point)))
            previous = (sample, point)
        return replace(snapshot, coverage=TrajectoryCoverage(snapshot.coverage, tuple(segments)))

    def latest(self):
        with self._lock:
            return self._with_body(self.core.latest())

    def slice(self, as_of_ns, pose_revision, *, end_offset=None):
        with self._lock:
            return self._with_body(self.core.slice(as_of_ns, pose_revision, end_offset=end_offset))

    def changes(self, since, until):
        return self.core.changes(since, until)

    def publish_poses(self, poses, ns, source):
        with self._lock:
            previous = self.core.latest()
            changed = {k: v for k, v in poses.items()
                       if k not in previous.anchors or not np.array_equal(previous.anchors[k], v)}
            if changed:
                rev = previous.key.pose_revision
                batch = self.types.PoseRevisionBatch(f'pose-{rev+1}', rev, rev+1, ns, changed, source)
                self.core.publish_poses(batch)

    def publish_loop_poses(self, poses, *, published_ns=None):
        snap = self.core.latest()
        if published_ns is None:
            published_ns = monotonic_ns() if snap.clock_id == 'monotonic' else snap.key.as_of_ns
        self.publish_poses(poses, max(published_ns, snap.key.as_of_ns), 'pose_revision_update')

    def capture(self, *, capture_id, views, anchor_id, anchor_pose, body_xyz, observed_ns, learned_ns, pose_source, action_epoch=0):
        with self._lock:
            if capture_id in self.completed:
                return
            self.publish_poses({anchor_id: anchor_pose}, learned_ns, pose_source)
            cameras = {}
            obs, support, blocks = [], [], []
            for view in views:
                tiles, rays = measure_view(view, anchor_pose, body_xyz[2])
                if not rays:
                    continue
                oid = f'{capture_id}/{view.sensor_id}'
                local = inverse_transform(anchor_pose) @ view.T_world_camera
                tag = sha256(view.sensor_id.encode())
                for values in (view.K, getattr(view, 'T_body_camera', None), view.depth_m.shape):
                    if values is not None:
                        tag.update(np.asarray(values, dtype='<f8').tobytes())
                calib = tag.hexdigest()
                metadata = dict(sensor_id=view.sensor_id, capture_id=capture_id, pose_source=pose_source,
                                K=_as_rows(view.K), optical_depth_unit='m')
                if getattr(view, 'T_body_camera', None) is not None:
                    metadata['T_body_camera'] = _as_rows(view.T_body_camera)
                obs.append(dict(observation_id=oid, ts_ns=observed_ns, submap_id=anchor_id,
                                T_submap_obs=_as_rows(local), calib_ref=calib, media_refs=metadata,
                                action_epoch=action_epoch))
                def reference(eid):
                    return self.types.EvidenceRef(eid, oid, capture_id, anchor_id, observed_ns, learned_ns,
                                                  'habitat_rgbd:' + pose_source, calib)
                block_ref = reference(oid + '/rays')
                k = view.K
                optics = PinholeCamera(k[0, 0], k[1, 1], k[0, 2], k[1, 2])
                cameras[(capture_id, view.sensor_id)] = ObjectCamera(
                    block_ref, optics, _as_rows(local), tuple(view.depth_m.shape[:2]))
                blocks.append(self.events.LocalRayBlockEvent(
                    block_ref, tuple(self.events.RaySample(pid, a, b) for pid, a, b in rays)))
                for i, t in enumerate(tiles):
                    ref = reference(f'{oid}/surface/{i}')
                    members = tuple((pid, p, 1.) for pid, p in zip(t.pixels, _as_rows(t.points_K)))
                    points = t.points_K
                    cell = tuple(np.floor(points.mean(axis=0) / self.core.settings.voxel_m).astype(int))
                    block = sha256((' '.join(t.pixels)).encode() + points.astype('<f8').tobytes()).hexdigest()
                    contrib = self.types.AnchorContribution(
                        ref.event_id, anchor_id, tuple(map(int, cell)), t.component, self.moments(points), len(points),
                        t.normal_K, (tuple(points.min(axis=0)), tuple(points.max(axis=0))), block, ref)
                    ceiling = ((anchor_pose[:3, :3] @ t.normal_K)[2] < -0.97
                               and t.z_range[0] >= body_xyz[2] + 1.8)
                    role = 'permanent' if t.role in ('floor', 'wall') or ceiling else 'semi_static_aux'
                    support.append(self.events.LocalSurfaceSupportEvent(
                        ref, contrib, members, t.role, role, t.component, t.polygon_K))
            if obs:
                frame = self.types.FrameEvidenceBatch(self.core.map_id, self.core.session_id, 'rgbd/' + capture_id,
                                                      capture_id, tuple(obs), tuple(support), tuple(blocks))
                receipt = self.core.submit_frame(frame)
                local = inverse_transform(anchor_pose) @ (*body_xyz, 1.0)
                self._body_samples.append(BodySample(capture_id, self._sequence, receipt.end_offset, observed_ns,
                                                     learned_ns, anchor_id, tuple(local[:3]), tuple(body_xyz)))
                self._object_cameras.update(cameras)
                self.completed.add(capture_id)

    def record_objects(self, capture_id, sensor_id, depth, detections, *, policy_projection=False):
        """将稍后返回的掩码连接至原观察；同一视角和实例只提供一次测量。"""
        with self._lock:
            camera = self._object_cameras.get((capture_id, sensor_id))
            if camera is None:
                return
            snap = self.core.latest()
            now = monotonic_ns() if snap.clock_id == 'monotonic' else snap.key.as_of_ns
            measurements = {}
            for entity_id, detection in detections:
                identity = (capture_id, sensor_id, entity_id)
                if identity in self._object_views or identity in measurements:
                    continue
                box = measured_box(camera, depth, detection.mask, policy_projection=policy_projection)
                if box is None:
                    continue
                local_pose, half, flags = box
                event_id = camera.evidence.observation_id + '/object/' + entity_id
                ref = replace(camera.evidence, event_id=event_id, learned_ns=max(now, camera.evidence.learned_ns),
                              source_kind='habitat_mask_depth:' + detection.backend)
                likelihood = tuple((str(k), float(v)) for k, v in detection.candidate_scores.items())
                if not likelihood:
                    likelihood = ((detection.label, detection.score),)
                measurements[identity] = self.events.LocalObjectMeasurementEvent(
                    ref, entity_id, _as_rows(local_pose), half, 'obb', likelihood, 'semi_static_aux', 1., flags)
            if measurements:
                ordered = tuple(measurements[k] for k in sorted(measurements))
                token = sha256(repr(tuple(m.evidence.event_id for m in ordered)).encode()).hexdigest()
                frame = self.types.FrameEvidenceBatch(self.core.map_id, self.core.session_id, 'objects/' + token,
                                                      capture_id, object_measurements=ordered)
                self.core.submit_frame(frame)
                self._object_views.update(measurements)


def make_rgbd_capture(session_id, clock_id='monotonic'):
    """主题分支独立运行时允许核心尚未安装；联合运行时使用权威地图写端。"""
    module = 'embodied_navigation.localization_mapping.verified_map'
    try:
        types = import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name == module:
            return None
        raise
    events = import_module('embodied_navigation.localization_mapping.semantic_mapping.memory_ir.map_events')
    moments = import_module(module + '.moments').accumulate_moments
    return RGBDMapCapture(types.VerifiedMapCore('habitat', session_id, voxel_m=0.25, clock_id=clock_id), types, events, moments)
