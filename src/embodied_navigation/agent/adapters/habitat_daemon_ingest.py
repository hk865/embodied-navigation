"""Habitat 守护进程的传感器摄入服务：视角外参、检测融合与关键帧记录。"""

from __future__ import annotations

from .scene_vision_cache import vision_at_pose

from dataclasses import dataclass
import math
from hashlib import blake2b
from time import monotonic_ns
from uuid import uuid4
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from embodied_navigation.agent.contracts.world import LandmarkFrame, MissingLandmarkFrame
from embodied_navigation.agent.tools.observation_views import (
    SURROUND_VIEW_SPECS,
    StrictIngestParityError,
    SurroundViewSpec,
)
from embodied_navigation.common.geometry import quaternion_matrix, wrap_angle
from embodied_navigation.localization_mapping.backend.pose_graph import invert
from embodied_navigation.localization_mapping.semantic_mapping import (
    ImmutableObservation,
    InstanceObservationLink,
    ReasoningPrior,
    extract_rgbd_surface_voxels,
    load_depth_16bit_png,
    save_depth_16bit_png,
)
from embodied_navigation.localization_mapping.semantic_mapping.core import validate_rigid_pose
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory import (
    label_match_score,
    label_strict_match,
)
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
    original_standoff_projection,
    viewpoint_standoff_m,
)
from embodied_navigation.perception.vision_tools import (
    GroundedDetection,
    build_vision_prompts,
    ground_detections_with_depth,
    render_visual_enhancement_overlay,
)
from embodied_navigation.planning.exploration.habitat import (
    hab_quat_to_mem_yaw,
    hab_to_mem,
    pose_matrix_zup,
)


_label_strict_match = label_strict_match


_pose_matrix_zup = pose_matrix_zup


@dataclass(frozen=True)
class CapturedRGBDView:
    """属于同一捕获的光学深度、相机内参与变换。"""

    sensor_id: str
    rgb: np.ndarray
    depth_m: np.ndarray
    K: np.ndarray
    T_world_camera: np.ndarray
    calibrated_pose: bool
    T_body_camera: np.ndarray | None = None


@dataclass(frozen=True)
class MotionFrameIndex:
    """用于保存关键帧之间高频位姿帧的轻量级轨迹索引。"""

    step_seq: int
    xyz_mem: tuple[float, float, float]
    yaw_rad: float
    median_depth_m: float
    zone_id: str
    promoted_kf_id: str | None = None


class ObservationIngestService:
    """按当前平台观测更新关键帧、检测和运动索引。"""

    def __init__(self, world, project_waypoint):
        self.world = world
        self.project_waypoint = project_waypoint
        self.capture_session = uuid4().hex
        self._file_seq = 0
        self._vis_seq = 0
        self._last_ledger_T: np.ndarray | None = None
        self._last_ledger_kf_id: str | None = None
        self._last_kf_xyz: np.ndarray | None = None
        self._recorded_region_prior_sigs: set[tuple[str, str, int]] = set()
        self._last_motion_xyz: np.ndarray | None = None
        self._last_kf_yaw: float = 0.0
        self._last_motion_yaw: float = 0.0
        self._target_text_emb_cache: dict[str, list[float] | None] = {}

    def reset_capture_session(self):
        self.capture_session = uuid4().hex

    def _sensor_capture_id(self, obs, episode, robot_mem, yaw):
        token = obs.get("capture_id")
        if token is not None:
            return str(token)
        seq = getattr(episode, "sequence", None)
        if seq is not None:
            return f"{self.capture_session}:{seq}"
        # 缺采集序号的旧传输重复读取同一渲染时，以传感器字节与位姿消除重复投票。
        identity = blake2b(digest_size=16)
        identity.update(np.asarray((*robot_mem, yaw), dtype="<f8").tobytes())
        for key in sorted(obs):
            if ("depth" in key or "color" in key) and isinstance(obs[key], np.ndarray):
                identity.update(key.encode())
                identity.update(np.ascontiguousarray(obs[key]).data)
        return self.capture_session + ":" + identity.hexdigest()

    @staticmethod
    def _extract_rgb_uint8(raw_rgb: Any) -> np.ndarray | None:
        if (
            not isinstance(raw_rgb, np.ndarray)
            or raw_rgb.ndim != 3
            or raw_rgb.shape[0] <= 0
            or raw_rgb.shape[1] <= 0
            or raw_rgb.shape[2] < 3
        ):
            return None
        arr = raw_rgb[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr

    @staticmethod
    def _validate_depth_array(raw_depth: Any) -> np.ndarray | None:
        """校验深度数组为受支持的实数数值数组且形状符合 16 位 PNG 编码器口径（2D 或单通道 3D）。"""
        if not isinstance(raw_depth, np.ndarray):
            return None
        if np.issubdtype(raw_depth.dtype, np.bool_) or not (
            np.issubdtype(raw_depth.dtype, np.floating)
            or np.issubdtype(raw_depth.dtype, np.integer)
        ):
            return None
        if raw_depth.ndim == 2:
            if raw_depth.shape[0] <= 0 or raw_depth.shape[1] <= 0:
                return None
            return raw_depth
        if raw_depth.ndim == 3 and raw_depth.shape[0] > 0 and raw_depth.shape[1] > 0 and raw_depth.shape[2] == 1:
            return raw_depth
        return None

    def _resolve_view_pose_mem(
        self,
        view_spec: SurroundViewSpec,
        robot_mem: Sequence[float],
        yaw_rad: float,
        sensor_poses: Mapping[str, Any] | None,
    ) -> tuple[
        tuple[float, float, float],
        float,
        float,
        np.ndarray,
        np.ndarray,
        bool,
    ]:
        """将单个相机槽位外参（Habitat Y-up 6-DoF）精确变换到 Z-up 记忆坐标系 ``(x, -z, y)`` 与针孔光学外参。"""
        world = self.world
        base_z = float(robot_mem[2])
        cam_h = float(world.occ_grid.camera_height_m)
        sp_pose = (sensor_poses or {}).get(view_spec.depth_uuid)
        has_sensor_pose = False
        T_body_cam_optical: np.ndarray | None = None
        if sp_pose is not None and len(sp_pose) >= 2:
            pos_hab = np.asarray(sp_pose[0], dtype=np.float64).reshape(3)
            quat_arr = np.asarray(sp_pose[1], dtype=np.float64).reshape(4)
            q_norm = float(np.linalg.norm(quat_arr))
            if np.all(np.isfinite(pos_hab)) and np.all(np.isfinite(quat_arr)) and q_norm > 1e-9:
                quat_wxyz = quat_arr / q_norm
                pos_mem = hab_to_mem(pos_hab)
                view_yaw = float(hab_quat_to_mem_yaw(quat_wxyz))
                dz = float(pos_mem[2]) - base_z
                if math.isfinite(dz) and dz > 0.05:
                    cam_h = dz
                # T_world_view 始终锚定机器人基座原点 (robot_mem[0], robot_mem[1], base_z)，
                # 使 T_body_cam_optical 完整保留相机相对基座的水平偏置与 STOP 基座距离口径一致
                view_xyz = (float(robot_mem[0]), float(robot_mem[1]), base_z)
                T_world_view = _pose_matrix_zup(view_xyz, view_yaw)
                # Habitat 世界向 Z-up 记忆世界转换矩阵（行列式为 +1）：(x_h, -z_h, y_h)
                M_hab_to_mem = np.array(
                    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
                    dtype=np.float64,
                )
                R_hab = quaternion_matrix(
                    float(quat_wxyz[0]),
                    float(quat_wxyz[1]),
                    float(quat_wxyz[2]),
                    float(quat_wxyz[3]),
                )
                # Habitat 相机局部轴为右/上/后，标准针孔光学轴为右/下/前，右乘 diag(1, -1, -1)
                R_opt_world = M_hab_to_mem @ R_hab @ np.diag([1.0, -1.0, -1.0])
                T_world_cam_opt = np.eye(4, dtype=np.float64)
                T_world_cam_opt[:3, :3] = R_opt_world
                T_world_cam_opt[:3, 3] = np.asarray(pos_mem, dtype=np.float64)
                T_body_cam_optical = validate_rigid_pose(np.linalg.inv(T_world_view) @ T_world_cam_opt)
                has_sensor_pose = True
        if not has_sensor_pose:
            view_yaw = float(wrap_angle(float(yaw_rad) + math.radians(view_spec.yaw_offset_deg)))
            view_xyz = (float(robot_mem[0]), float(robot_mem[1]), base_z)
            T_world_view = _pose_matrix_zup(view_xyz, view_yaw)
            T_body_cam_optical = np.array(
                [
                    [0.0, 0.0, 1.0, 0.0],
                    [-1.0, 0.0, 0.0, 0.0],
                    [0.0, -1.0, 0.0, cam_h],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
        return view_xyz, view_yaw, cam_h, T_world_view, T_body_cam_optical, has_sensor_pose

    @staticmethod
    def _median_valid_depth(depth_m: np.ndarray) -> float:
        arr = depth_m[:, :, 0] if depth_m.ndim == 3 else depth_m
        h, w = arr.shape[:2]
        band = arr[int(0.25 * h) : int(0.75 * h), int(0.25 * w) : int(0.75 * w)]
        valid = band[np.isfinite(band) & (band >= 0.25) & (band <= 10.0)]
        if valid.size == 0:
            return 3.0
        return float(np.median(valid))

    def _fuse_detections(
        self,
        detections: Sequence[GroundedDetection],
        kf_id: str,
        kf_seq: int,
        *,
        min_score: float,
        depth=None,
    ) -> int:
        world = self.world
        object_hits = []
        fused = 0
        for gd in detections:
            if gd.abstain:
                continue
            if (
                gd.range_source == "vision_mask_depth_backproj"
                and gd.score >= float(min_score)
                and gd.valid_pixels >= 30
                and gd.surface_distance_m <= 8.0
            ):
                local_xyz = tuple(float(v) for v in gd.local_xyz)
                node, fusion_status = world.memory.add_or_fuse_object_with_status(
                    label=gd.label,
                    keyframe_id=kf_id,
                    local_xyz=list(local_xyz),
                    local_extent_xyz=gd.extent_xyz_m,
                    confidence=gd.score,
                    producer=f"{gd.backend}_depth_grounded",
                    range_source=gd.range_source,
                    evidence_frame="habitat_world",
                    evidence_stamp_s=float(kf_seq),
                    embedding=gd.embedding,
                )
                meta = world.memory.object_metadata(node.object_id)
                if fusion_status in ("suppressed", "blocked_low_trust") or (
                    meta is not None
                    and (meta.stale or world.memory.is_object_refuted_for_query(node, meta, gd.label))
                ):
                    # 已被显式否定或淘汰的标签不再向因果账本追加正观测，也不计入新融合命中
                    continue
                if len(gd.candidate_scores) > 1 and meta is not None:
                    meta.label_scores = dict(gd.candidate_scores)
                inst_ver = max(1, int(meta.instance_version)) if meta is not None else 1
                obs_rec = world.causal_ledger.get_observation(kf_id)
                if obs_rec is not None:
                    world.events.link_sequence += 1
                    learned_ns = world.next_event_ns(kf_seq)
                    app_key: str | None = None
                    if gd.embedding is not None:
                        try:
                            app_key, _ = world.causal_ledger.attach_appearance_embedding(
                                kf_id,
                                obs_rec.frame_id,
                                world.feature_model_ver,
                                gd.embedding,
                                produced_ns=learned_ns,
                                crop_id=f"det_{world.events.link_sequence:05d}",
                                source_label=node.label,
                            )
                        except ValueError:
                            app_key = None
                    world.causal_ledger.attach_instance_observation(
                        InstanceObservationLink(
                            link_id=f"link_{world.events.link_sequence:06d}",
                            instance_id=node.object_id,
                            observation_id=kf_id,
                            frame_id=obs_rec.frame_id,
                            timestamp_ns=obs_rec.timestamp_ns,
                            learned_ns=learned_ns,
                            local_center_xyz=local_xyz,
                            local_extent_xyz=tuple(float(v) for v in gd.extent_xyz_m),
                            label=node.label,
                            confidence=float(gd.score),
                            feature_model_ver=world.feature_model_ver,
                            appearance_key=app_key,
                            action_epoch=world.action_epoch,
                            instance_version=inst_ver,
                        )
                    )
                    world.memory_views.mark_mutation()
                object_hits.append((node.object_id, gd))
                fused += 1
                world.total_vision_fused += 1
        capture = getattr(world, "rgbd_capture", None)
        if capture is not None and depth is not None and object_hits and obs_rec is not None:
            metadata = obs_rec.metadata
            capture.record_objects(metadata.get("capture_id"), metadata.get("view_name"), depth, object_hits,
                                   policy_projection=getattr(world, "episode", None) is not None)
        return fused

    def record_landmark_to_causal_ledger(
        self,
        object_id: str,
        *,
        keyframe_id: str,
        label: str,
        local_xyz: Sequence[float],
        extent_xyz: Sequence[float],
        confidence: float = 0.8,
    ) -> None:
        """将 ``observe_landmark`` 锚定的物体同步写入因果账本，消除 B3/B4 与旧记忆分裂。"""
        world = self.world
        obs_rec = world.causal_ledger.get_observation(keyframe_id)
        if obs_rec is None:
            return
        meta = world.memory.object_metadata(object_id)
        inst_ver = max(1, int(meta.instance_version)) if meta is not None else 1
        world.events.link_sequence += 1
        learned_ns = world.next_event_ns(world.memory.allocate_step_seq())
        world.causal_ledger.attach_instance_observation(
            InstanceObservationLink(
                link_id=f"link_{world.events.link_sequence:06d}",
                instance_id=object_id,
                observation_id=keyframe_id,
                frame_id=obs_rec.frame_id,
                timestamp_ns=obs_rec.timestamp_ns,
                learned_ns=learned_ns,
                local_center_xyz=tuple(float(v) for v in local_xyz),
                local_extent_xyz=tuple(float(v) for v in extent_xyz),
                label=str(label).strip(),
                confidence=float(confidence),
                feature_model_ver=world.feature_model_ver,
                appearance_key=None,
                action_epoch=world.action_epoch,
                instance_version=inst_ver,
            )
        )
        world.memory_views.mark_mutation()

    def _refresh_recent_keyframe_clearances(self, max_recent: int = 8) -> None:
        """随着墙体逐步建图，重新估计近期关键帧的 360 度占据净空。"""
        world = self.world
        kf_ids = list(world.memory.graph.keyframe_poses.keys())[-max(1, int(max_recent)) :]
        for kid in kf_ids:
            pose = world.memory.graph.keyframe_poses.get(kid)
            if pose is None:
                continue
            p_xyz = [float(pose[0, 3]), float(pose[1, 3]), float(pose[2, 3])]
            clr_m, sec_clr = world.occ_grid.estimate_clearance_profile(
                p_xyz, num_sectors=16, max_range_m=4.5
            )
            world.memory.graph.keyframe_clearances[kid] = clr_m
            world.memory.graph.keyframe_sector_clearances[kid] = sec_clr

    def _record_observation_and_keyframe(
        self,
        *,
        seq: int,
        capture_id: str,
        rgb: np.ndarray,
        depth: np.ndarray,
        robot_mem: Sequence[float],
        yaw_rad: float,
        T_world_body: np.ndarray,
        clr_m: float | None,
        sec_clr: np.ndarray | None,
        med_depth: float,
        submap_id: str,
        vox_q: dict[tuple[int, int, int], float] | None = None,
        admit_texture: bool = False,
        region_hint: str = "",
        embed_image: bool = True,
        obs_id_override: str | None = None,
        parent_obs_id_for_chain: str | None = None,
        parent_T_world_body: np.ndarray | None = None,
        chain_segment_id: str = "default",
        update_current_front: bool = True,
        view_name: str = "front",
        yaw_offset_deg: float = 0.0,
        cam_height_m: float | None = None,
        T_body_cam_optical: np.ndarray | None = None,
        has_sensor_pose: bool = False,
    ) -> tuple[str, Path]:
        """持久化 RGB 与 16 位深度 PNG，并在 causal_ledger 中绑定不可变观测记录。"""
        world = self.world
        from PIL import Image

        self._file_seq += 1
        kf_id = obs_id_override or f"kf_{seq:04d}"
        raw_path = world.frames_dir / f"frame_{self._file_seq:05d}_{kf_id}_rgb.png"
        depth_path = world.frames_dir / f"frame_{self._file_seq:05d}_{kf_id}_depth.png"
        Image.fromarray(rgb).save(raw_path)
        depth_meta = save_depth_16bit_png(
            depth_path, depth, scale_m_per_unit=world.depth_scale_m_per_unit
        )
        eff_cam_h = float(cam_height_m if cam_height_m is not None else world.occ_grid.camera_height_m)
        w_px = int(depth_meta["width"])
        h_px = int(depth_meta["height"])
        K_mat = self._build_camera_K(depth, has_sensor_pose=has_sensor_pose)
        eff_T_bc = (
            np.asarray(T_body_cam_optical, dtype=np.float64).reshape(4, 4)
            if T_body_cam_optical is not None
            else np.array(
                [
                    [0.0, 0.0, 1.0, 0.0],
                    [-1.0, 0.0, 0.0, 0.0],
                    [0.0, -1.0, 0.0, eff_cam_h],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
        )
        obs_metadata: dict[str, Any] = {
            "capture_id": capture_id,
            "depth_encoding": depth_meta["encoding"],
            "width": w_px,
            "height": h_px,
            "valid_depth_pixels": depth_meta["valid_pixels"],
            "overflow_pixels": depth_meta["overflow_pixels"],
            "view_name": str(view_name),
            "yaw_offset_deg": float(yaw_offset_deg),
            "sensor_pose_used": bool(has_sensor_pose),
            "camera_convention": "pinhole_optical",
            "K": K_mat.tolist(),
            "T_body_cam_optical": eff_T_bc.tolist(),
        }
        reg_meta = world.region_memory.regions.get(submap_id)
        if reg_meta is None and world.current_zone_id:
            reg_meta = world.region_memory.regions.get(str(world.current_zone_id))
        if reg_meta is not None:
            if reg_meta.primary_label not in ("", "open_area", "unknown"):
                obs_metadata["room_label"] = str(reg_meta.primary_label)
            if getattr(reg_meta, "floor_id", ""):
                obs_metadata["floor_label"] = str(reg_meta.floor_id)
        with world.causal_ledger.frame_batch() as batch:
            ts_ns = world.event_time_for_frame(seq)
            submap_pose = batch.memory_log.slice().pose(submap_id)
            if submap_pose is None:
                T_ws = np.eye(4, dtype=np.float64)
                batch.publish_submap_pose(
                    submap_id, world.pose_revision, T_ws, published_ns=ts_ns, source="habitat_world",
                )
            else:
                T_ws = submap_pose.T_world_submap
            T_submap_obs = np.linalg.inv(T_ws) @ T_world_body
            obs_rec = ImmutableObservation(
                observation_id=kf_id,
                timestamp_ns=ts_ns,
                frame_id=f"habitat_rgbd:{kf_id}",
                submap_id=submap_id,
                rgb_ref=str(raw_path),
                depth_16bit_png_ref=str(depth_path),
                depth_scale_m_per_unit=world.depth_scale_m_per_unit,
                extrinsic_ver="habitat_zup_v1",
                feature_model_ver=world.feature_model_ver,
                lighting_anchor="habitat_static",
                T_submap_obs=T_submap_obs,
                action_epoch=world.action_epoch,
                metadata=obs_metadata,
            )
            batch.record_observation(obs_rec)
            if update_current_front:
                if self._last_ledger_kf_id is not None and self._last_ledger_T is not None:
                    batch.record_trajectory_step_from_poses(
                        from_observation_id=self._last_ledger_kf_id,
                        to_observation_id=kf_id,
                        T_world_from=self._last_ledger_T,
                        T_world_to=T_world_body,
                        submap_id=submap_id,
                        segment_id="default",
                    )
            elif parent_obs_id_for_chain is not None and parent_T_world_body is not None:
                batch.record_trajectory_step_from_poses(
                    from_observation_id=parent_obs_id_for_chain,
                    to_observation_id=kf_id,
                    T_world_from=parent_T_world_body,
                    T_world_to=T_world_body,
                    submap_id=submap_id,
                    segment_id=chain_segment_id,
                )
        world.events.ledger_ns = max(world.events.ledger_ns, ts_ns)
        if update_current_front:
            self._last_ledger_kf_id = kf_id
            self._last_ledger_T = T_world_body.copy()
        world.memory.graph.add_keyframe(
            kf_id,
            T_world_body,
            clearance_m=clr_m,
            rgb_path=str(raw_path),
            sector_clearances=sec_clr,
        )
        world.region_memory.record_keyframe_depth(kf_id, med_depth)
        if vox_q is not None and (
            admit_texture or (not world.texture_selector.records and len(vox_q) >= 8)
        ):
            world.texture_selector.commit_candidate(
                kf_id,
                vox_q,
                pose_xyz=robot_mem,
                region_hint=region_hint,
            )

        if embed_image and world.vision_client is not None and world.vision_has_embed:
            emb = vision_at_pose(world.vision_client, robot_mem, yaw_rad).embed_image(rgb)
            if emb is not None:
                world.memory.annotate_keyframe(kf_id, embedding=emb, wall_s=float(seq))
                world.causal_ledger.attach_appearance_embedding(
                    kf_id,
                    obs_rec.frame_id,
                    world.feature_model_ver,
                    emb,
                    produced_ns=world.next_event_ns(seq),
                )
        world.keyframe_depth_paths[kf_id] = depth_path
        if update_current_front:
            if world.current_kf_id != kf_id:
                world.current_detections = []
                world.current_vis_rgb_path = None
                world.clear_disambiguation()
            world.current_kf_id = kf_id
            world.current_raw_rgb_path = raw_path
            world.current_depth_path = depth_path
            self._last_kf_xyz = np.asarray(robot_mem, dtype=np.float64).copy()
            self._last_kf_yaw = float(yaw_rad)
        world.memory_views.mark_mutation(geometry_changed=True)
        return kf_id, depth_path

    @staticmethod
    def _build_camera_K(depth_arr: np.ndarray, *, has_sensor_pose: bool) -> np.ndarray:
        """构造与像素工具、栅格及账本完全一致的针孔相机内参矩阵 K。"""
        h_px, w_px = int(depth_arr.shape[0]), int(depth_arr.shape[1])
        fx_px = 0.5 * float(w_px)
        cx_px = 0.5 * float(w_px - 1) if has_sensor_pose else 0.5 * float(w_px)
        cy_px = 0.5 * float(h_px - 1) if has_sensor_pose else 0.5 * float(h_px)
        return np.array(
            [[fx_px, 0.0, cx_px], [0.0, fx_px, cy_px], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def _capture_view(self, spec, rgb, depth, fallback_k, world_cam, calibrated, body_pose, episode):
        calibration = getattr(getattr(episode, 'odometry', None), 'calibration', None)
        matrix = fallback_k
        if calibration is not None:
            raw = episode.observation
            rgb = self._extract_rgb_uint8(raw.get(spec.color_uuid))
            depth = self._validate_depth_array(raw.get(spec.depth_uuid))
            if rgb is None or depth is None or rgb.shape[:2] != depth.shape[:2]:
                raise ValueError("invalid_calibrated_rgbd_pair")
            world_cam = episode.optical_pose(spec)
            body_pose = episode.odometry.T_episode_body
            calibrated = True
            cam = calibration.camera(depth.shape)
            matrix = np.array(((cam.fx, 0., cam.cx), (0., cam.fy, cam.cy), (0., 0., 1.)))
        elif spec.depth_uuid in self.world.depth_hfov:
            h, w = depth.shape[:2]
            f = 0.5 * w / math.tan(math.radians(self.world.depth_hfov[spec.depth_uuid]) / 2)
            matrix = np.array(((f, 0., (w-1)/2), (0., f, (h-1)/2), (0., 0., 1.)))
        else:
            calibrated = False
        return CapturedRGBDView(spec.name, rgb, depth, matrix, world_cam, calibrated,
                                invert(body_pose) @ world_cam)

    def ingest_sensor_frame(
        self,
        *,
        force_keyframe: bool = False,
        run_baseline_vision: bool = False,
        active_target: str = "",
        capture_id: str | None = None,
    ) -> dict[str, Any]:
        """同步更新占据栅格、表面可见性关键帧、真实净空拓扑与区域摘要。"""
        world = self.world
        robot_mem, yaw_rad, _ = world.agent_pose()
        obs = world.read_observation()
        acquired_ns = monotonic_ns()
        episode = getattr(world, "episode", None)
        capture_id = capture_id or self._sensor_capture_id(obs, episode, robot_mem, yaw_rad)
        # 无论 front 还是 surround4 均采集传感器外参，保证占据栅格、体素、账本与像素工具口径一致
        sensor_poses = world.sensor_poses()
        front_spec = SURROUND_VIEW_SPECS[0]
        front_xyz, front_yaw, front_cam_h, T_world_body, front_T_bc, front_has_sp = (
            self._resolve_view_pose_mem(front_spec, robot_mem, yaw_rad, sensor_poses)
        )
        rgb = self._extract_rgb_uint8(obs.get(front_spec.color_uuid))
        if rgb is None:
            rgb = self._extract_rgb_uint8(obs.get("color_sensor"))
        depth = self._validate_depth_array(obs.get(front_spec.depth_uuid))
        if depth is None:
            depth = self._validate_depth_array(obs.get("depth_sensor"))
        front_valid = bool(rgb is not None and depth is not None and rgb.shape[:2] == depth.shape[:2])

        # 先完成前视与全部侧视 RGB-D 的非空/形状/尺寸配对校验，聚合全部缺失视角并在改写任何状态前中止
        aux_views: list[
            tuple[
                SurroundViewSpec,
                np.ndarray,
                np.ndarray,
                tuple[float, float, float],
                float,
                float,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                bool,
            ]
        ] = []
        missing_views: list[str] = []
        if not front_valid:
            missing_views.append(front_spec.name)
        if world.ingest_views == "surround4":
            for vspec in SURROUND_VIEW_SPECS[1:]:
                v_rgb = self._extract_rgb_uint8(obs.get(vspec.color_uuid))
                v_depth = self._validate_depth_array(obs.get(vspec.depth_uuid))
                if v_rgb is not None and v_depth is not None and v_rgb.shape[:2] == v_depth.shape[:2]:
                    v_xyz, v_yaw, v_cam_h, T_world_view, v_T_bc, v_has_sp = (
                        self._resolve_view_pose_mem(vspec, robot_mem, yaw_rad, sensor_poses)
                    )
                    v_K = self._build_camera_K(v_depth, has_sensor_pose=v_has_sp)
                    aux_views.append(
                        (vspec, v_rgb, v_depth, v_xyz, v_yaw, v_cam_h, T_world_view, v_K, v_T_bc, v_has_sp)
                    )
                else:
                    missing_views.append(vspec.name)

        if not front_valid:
            world.missing_ingest_view_names.update(missing_views)
            world.incomplete_surround_frames += 1
            if world.strict_ingest_parity:
                raise StrictIngestParityError(
                    f"strict ingest missing or malformed front RGB-D observation: {missing_views}",
                    missing_views=tuple(sorted(world.missing_ingest_view_names)),
                    observed_views=tuple(sorted(world.observed_ingest_view_names)),
                    incomplete_frames=world.incomplete_surround_frames,
                )
            raise ValueError("invalid front RGB-D observation")

        if missing_views:
            world.missing_ingest_view_names.update(missing_views)
            world.incomplete_surround_frames += 1
            if world.strict_ingest_parity:
                raise StrictIngestParityError(
                    f"strict surround4 ingest missing side camera observations: {missing_views}",
                    missing_views=tuple(sorted(world.missing_ingest_view_names)),
                    observed_views=tuple(sorted(world.observed_ingest_view_names)),
                    incomplete_frames=world.incomplete_surround_frames,
                )
        assert rgb is not None and depth is not None

        if active_target:
            world.set_active_target(active_target)
        front_K = self._build_camera_K(depth, has_sensor_pose=front_has_sp)

        world.occ_grid.update(
            depth,
            front_xyz,
            front_yaw,
            camera_height_m=front_cam_h,
            K=front_K,
            T_body_cam_optical=front_T_bc,
        )
        for vspec, v_rgb, v_depth, v_xyz, v_yaw, v_cam_h, T_world_view, v_K, v_T_bc, v_has_sp in aux_views:
            world.occ_grid.update(
                v_depth,
                v_xyz,
                v_yaw,
                camera_height_m=v_cam_h,
                K=v_K,
                T_body_cam_optical=v_T_bc,
            )

        pos_arr = np.asarray(robot_mem, dtype=np.float64)
        med_depth = self._median_valid_depth(depth)
        seq = world.memory.allocate_step_seq()
        prev_zone = world.current_zone_id
        fallback_zone_id = world.memory.record_zone_observation(
            robot_mem, median_depth_m=med_depth, step_seq=seq
        )
        world.ensure_capture_clock()
        if world.capture_consumer is not None or world.rgbd_capture is not None:
            raw = getattr(episode, "observation", None)
            raw_ns = getattr(raw, "observed_ns", None)
            capture_ns = int(raw_ns if raw_ns is not None else obs.get("observed_ns", acquired_ns))
            clock = getattr(raw, "clock_id", None)
            learned_ns = capture_ns if clock and clock != "monotonic" else int(obs.get("learned_ns", monotonic_ns()))
            rig_pose = _pose_matrix_zup(robot_mem, yaw_rad)
            views = [self._capture_view(front_spec, rgb, depth, front_K, T_world_body @ front_T_bc,
                                        front_has_sp, rig_pose, episode)]
            views.extend(self._capture_view(spec, rgb_v, depth_v, K, T_wv @ T_bc, has_pose, rig_pose, episode)
                         for spec, rgb_v, depth_v, _, _, _, T_wv, K, T_bc, has_pose in aux_views)
            pose_source = ("rgbd_odometry" if getattr(episode, "odometry", None) is not None
                           else "habitat_sim_agent_state")
            if world.capture_consumer is not None:
                world.capture_consumer(
                    capture_id=capture_id, views=tuple(views), pose_revision=world.pose_revision,
                    observed_ns=capture_ns, learned_ns=learned_ns, pose_source=pose_source,
                )
            if world.rgbd_capture is not None:
                submap_id = str(prev_zone or fallback_zone_id or "submap_0")
                record = world.causal_ledger.memory_log.slice().pose(submap_id)
                anchor_pose = np.asarray(record.T_world_submap) if record is not None else np.eye(4)
                world.rgbd_capture.capture(
                    capture_id=capture_id, views=views, anchor_id=submap_id, anchor_pose=anchor_pose,
                    body_xyz=robot_mem, observed_ns=capture_ns, learned_ns=learned_ns, action_epoch=world.action_epoch,
                    pose_source=pose_source,
                )

        # 基于表面可见性与纹理覆盖率的关键帧准入（共用同一帧内参 K 与 6-DoF 外参）
        vox_q = extract_rgbd_surface_voxels(
            depth,
            T_world_body,
            voxel_m=world.texture_selector.voxel_m,
            hfov_deg=90.0,
            camera_height_m=front_cam_h,
            stride=8,
            K=front_K,
            T_body_cam_optical=front_T_bc,
        )
        tex_dec = world.texture_selector.evaluate_voxels(vox_q, force=False)
        promote = bool(force_keyframe or tex_dec.admit_texture)

        clr_m, sec_clr = world.occ_grid.estimate_clearance_profile(
            robot_mem, num_sectors=16, max_range_m=4.5
        )
        need_vision_anchor = bool(run_baseline_vision and world.vision_has_seg)
        promoted_kf_id: str | None = None
        recorded_obs_id: str | None = None
        recorded_depth_path: Path | None = None
        recorded_aux_views: list[
            tuple[str, np.ndarray, np.ndarray, Sequence[float], float, float, np.ndarray, np.ndarray]
        ] = []
        if promote or need_vision_anchor:
            submap_id = str(prev_zone or fallback_zone_id or "submap_0")
            kf_id, depth_path = self._record_observation_and_keyframe(
                seq=seq,
                capture_id=capture_id,
                rgb=rgb,
                depth=depth,
                robot_mem=front_xyz,
                yaw_rad=front_yaw,
                T_world_body=T_world_body,
                clr_m=clr_m,
                sec_clr=sec_clr,
                med_depth=med_depth,
                submap_id=submap_id,
                vox_q=vox_q,
                admit_texture=bool(tex_dec.admit_texture),
                region_hint=(prev_zone or ""),
                embed_image=True,
                view_name=front_spec.name,
                yaw_offset_deg=front_spec.yaw_offset_deg,
                cam_height_m=front_cam_h,
                T_body_cam_optical=front_T_bc,
                has_sensor_pose=front_has_sp,
            )
            recorded_obs_id = kf_id
            recorded_depth_path = depth_path
            if promote:
                promoted_kf_id = kf_id
            for vspec, v_rgb, v_depth, v_xyz, v_yaw, v_cam_h, T_world_view, v_K, v_T_bc, v_has_sp in aux_views:
                v_vox_q = extract_rgbd_surface_voxels(
                    v_depth,
                    T_world_view,
                    voxel_m=world.texture_selector.voxel_m,
                    hfov_deg=90.0,
                    camera_height_m=v_cam_h,
                    stride=8,
                    K=v_K,
                    T_body_cam_optical=v_T_bc,
                )
                v_tex_dec = world.texture_selector.evaluate_voxels(v_vox_q, force=False)
                v_kf_id = f"{kf_id}__{vspec.name}"
                self._record_observation_and_keyframe(
                    seq=seq,
                    capture_id=capture_id,
                    rgb=v_rgb,
                    depth=v_depth,
                    robot_mem=v_xyz,
                    yaw_rad=v_yaw,
                    T_world_body=T_world_view,
                    clr_m=clr_m,
                    sec_clr=sec_clr,
                    med_depth=self._median_valid_depth(v_depth),
                    submap_id=submap_id,
                    vox_q=v_vox_q,
                    admit_texture=bool(v_tex_dec.admit_texture),
                    region_hint=(prev_zone or ""),
                    embed_image=True,
                    obs_id_override=v_kf_id,
                    parent_obs_id_for_chain=kf_id,
                    parent_T_world_body=T_world_body,
                    chain_segment_id=f"surround:{kf_id}:{vspec.name}",
                    update_current_front=False,
                    view_name=vspec.name,
                    yaw_offset_deg=vspec.yaw_offset_deg,
                    cam_height_m=v_cam_h,
                    T_body_cam_optical=v_T_bc,
                    has_sensor_pose=v_has_sp,
                )
                recorded_aux_views.append((v_kf_id, v_rgb, v_depth, v_xyz, v_yaw, v_cam_h, v_K, v_T_bc))

        # 刷新近期关键帧的占据净空，使新建图墙体能够清晰暴露门洞通道
        if promoted_kf_id is not None or run_baseline_vision:
            self._refresh_recent_keyframe_clearances(max_recent=8)

        # 为纹理关键帧之间的中间帧记录轻量级运动索引
        motion_dist = (
            float("inf")
            if self._last_motion_xyz is None
            else float(np.linalg.norm(pos_arr - self._last_motion_xyz))
        )
        motion_yaw = (
            float("inf")
            if self._last_motion_xyz is None
            else abs(float(wrap_angle(yaw_rad - self._last_motion_yaw)))
        )
        if promoted_kf_id is not None or motion_dist >= 0.65 or motion_yaw >= math.radians(30.0):
            world.motion_index.append(
                MotionFrameIndex(
                    step_seq=seq,
                    xyz_mem=(round(robot_mem[0], 3), round(robot_mem[1], 3), round(robot_mem[2], 3)),
                    yaw_rad=round(yaw_rad, 3),
                    median_depth_m=round(med_depth, 2),
                    zone_id=world.current_zone_id or fallback_zone_id,
                    promoted_kf_id=promoted_kf_id,
                )
            )
            self._last_motion_xyz = pos_arr.copy()
            self._last_motion_yaw = float(yaw_rad)

        if run_baseline_vision:
            world.clear_disambiguation()
            grounded_vdets: list[GroundedDetection] = []
            vis_path: Path | None = world.current_raw_rgb_path
            if (
                world.vision_client is not None
                and world.vision_has_seg
                and recorded_obs_id is not None
            ):
                prompts = build_vision_prompts(
                    active_target or "chair", max_prompts=world.vision_max_prompts
                )
                raw_dets = vision_at_pose(world.vision_client, front_xyz, front_yaw).segment_text(
                    rgb,
                    prompts,
                    score_threshold=world.vision_score_threshold,
                    max_detections=10,
                    include_masks=True,
                    include_crop_embeddings=world.vision_has_embed,
                )
                grounded_vdets = ground_detections_with_depth(
                    raw_dets,
                    depth,
                    camera_height_m=front_cam_h,
                    K=front_K,
                    T_body_cam_optical=front_T_bc,
                )
                world.total_vision_dets += len(grounded_vdets)
                self._fuse_detections(
                    grounded_vdets,
                    recorded_obs_id,
                    seq,
                    min_score=world.vision_fuse_threshold, depth=depth,
                )
                if world.vision_enhance_overlay and grounded_vdets:
                    self._vis_seq += 1
                    vis_path = render_visual_enhancement_overlay(
                        rgb,
                        grounded_vdets,
                        world.frames_dir / f"vis_{self._vis_seq:04d}.png",
                        target_label=active_target,
                    )
                # 仅在四向入库模式时对右/后/左相机执行感知检测并按各自外参融合入记忆与因果账本，
                # 不覆盖 current_detections / current_kf_id，确保停前门控始终与前视传感器对齐。
                for v_kf_id, v_rgb, v_depth, v_xyz, v_yaw, v_cam_h, v_K, v_T_bc in recorded_aux_views:
                    v_raw_dets = vision_at_pose(world.vision_client, v_xyz, v_yaw).segment_text(
                        v_rgb,
                        prompts,
                        score_threshold=world.vision_score_threshold,
                        max_detections=10,
                        include_masks=True,
                        include_crop_embeddings=world.vision_has_embed,
                    )
                    v_grounded = ground_detections_with_depth(
                        v_raw_dets,
                        v_depth,
                        camera_height_m=v_cam_h,
                        K=v_K,
                        T_body_cam_optical=v_T_bc,
                    )
                    world.total_vision_dets += len(v_grounded)
                    self._fuse_detections(
                        v_grounded,
                        v_kf_id,
                        seq,
                        min_score=world.vision_fuse_threshold, depth=v_depth,
                    )
            world.current_detections = grounded_vdets
            world.current_vis_rgb_path = vis_path

        # 同步几何与语义区域档案、延迟 Set-Cover 裁剪以及事件驱动的 VLM 摘要
        frontiers = world.occ_grid.extract_frontiers(robot_mem, max_candidates=6)
        reg_sync = world.region_memory.sync_from_scene_graph(
            robot_mem,
            active_frontiers=frontiers,
            summarizer_fn=(world.region_summarizer_fn if run_baseline_vision else None),
        )
        world.total_vlm_region_summaries += len(reg_sync.get("summarized_regions") or ())
        active_rid = reg_sync.get("current_region_id") or fallback_zone_id
        world.current_zone_id = active_rid
        cur_reg = world.region_memory.regions.get(str(active_rid))
        cur_reg_label = cur_reg.primary_label if cur_reg is not None else "open_area"
        anchor_obs = world.causal_ledger.get_observation(self._last_ledger_kf_id) if self._last_ledger_kf_id else None
        if (
            cur_reg is not None
            and cur_reg_label not in ("", "open_area", "unknown")
            and anchor_obs is not None
        ):
            prior_sig = (str(active_rid), cur_reg_label, int(cur_reg.summary_revision))
            if prior_sig not in self._recorded_region_prior_sigs:
                prior_learned_ns = world.next_event_ns(seq)
                submap_pose_rec = world.causal_ledger.resolve_submap_pose(
                    anchor_obs.submap_id, as_of_ns=prior_learned_ns
                )
                prior_pose_rev = (
                    int(submap_pose_rec.pose_revision)
                    if submap_pose_rec is not None
                    else int(world.pose_revision)
                )
                world.causal_ledger.record_reasoning_prior(
                    ReasoningPrior(
                        prior_id=f"reg_{active_rid}_{cur_reg_label}_{cur_reg.summary_revision}",
                        timestamp_ns=anchor_obs.timestamp_ns,
                        learned_ns=prior_learned_ns,
                        observation_id=anchor_obs.observation_id,
                        submap_id=anchor_obs.submap_id,
                        prior_kind="room_hypothesis",
                        label=cur_reg_label,
                        score=float(cur_reg.label_confidence),
                        rationale=str(cur_reg.detailed_description or "")[:200],
                        map_revision=0,
                        pose_revision=prior_pose_rev,
                        action_epoch=world.action_epoch,
                    )
                )
                self._recorded_region_prior_sigs.add(prior_sig)
                world.memory_views.mark_mutation()

        ingested_names = [front_spec.name, *(item[0].name for item in aux_views)]
        world.observed_ingest_view_names.update(ingested_names)

        return {
            "seq": seq,
            "robot_mem": [round(v, 3) for v in robot_mem],
            "yaw_deg": round(math.degrees(yaw_rad), 1),
            "zone_id": active_rid,
            "region_label": cur_reg_label,
            "zone_changed": bool(reg_sync.get("region_changed") or (prev_zone != active_rid)),
            "clearance_m": clr_m,
            "texture_admitted": tex_dec.admit_texture,
            "texture_reason": tex_dec.reason,
            "keyframe_id": world.current_kf_id,
            "promoted_keyframe": promoted_kf_id,
            "observation_id": recorded_obs_id,
            "depth_path": (str(recorded_depth_path) if recorded_depth_path is not None else None),
            "depth_scale_m_per_unit": world.depth_scale_m_per_unit,
            "capture_id": capture_id,
            "ingested_views": ingested_names,
            "missing_views": missing_views,
        }

    def _target_text_embedding(self, target_label: str) -> list[float] | None:
        """按归一化目标标签缓存视觉服务的文本向量，避免每步候选生成重复请求嵌入服务。"""
        world = self.world
        key = " ".join(str(target_label or "").strip().lower().split())
        if not key:
            return None
        if key in self._target_text_emb_cache:
            return self._target_text_emb_cache[key]
        vec: list[float] | None = None
        if world.vision_client is not None and world.vision_ok:
            embed_fn = getattr(world.vision_client, "embed_text", None)
            if embed_fn is not None:
                raw = embed_fn(key)
                if raw is not None:
                    vec = [float(v) for v in raw]
        self._target_text_emb_cache[key] = vec
        return vec

    def _precise_approach_xy(self):
        """精停 profile 返回实测站位投影回调；standard 返回 None（沿用解析退让）。"""
        world = self.world
        if world.approach_profile not in ("strict_viewpoint", "stretch_viewpoint"):
            return None

        def _project(center_xyz, robot_xyz):
            dist_m = math.hypot(center_xyz[0] - robot_xyz[0], center_xyz[1] - robot_xyz[1])
            standoff = viewpoint_standoff_m(world.approach_profile, dist_m)
            # 远距跨房间目标（>2.2 m）超出局部 1000 格 BFS 半径，保留精停退让量的解析投影供全局寻路；
            # 进入 2.2 m 精停区后再切换为实测自由足印贴靠点，避免把跨室目标截断在当前房间或误丢弃。
            if dist_m > 2.2:
                return original_standoff_projection(center_xyz, robot_xyz, standoff)
            return world.occ_grid.nearest_approach_xy(
                robot_xyz, (center_xyz[0], center_xyz[1]),
                (robot_xyz[0] - center_xyz[0], robot_xyz[1] - center_xyz[1]),
                standoff)

        return _project

    def _tree_graph_goal_candidates(
        self, target_label: str, robot_mem: Sequence[float], target_description: str | None = None
    ) -> list[dict[str, Any]]:
        """把树图的物体命中投影为航点。类别仍用于核对已反驳的观测。"""
        world = self.world
        embedding_text = (target_description or '').strip() or target_label
        res = world.query_world_memory(
            target_label,
            target_description=target_description,
            robot_xyz=robot_mem,
            query_embedding=self._target_text_embedding(embedding_text),
            top_k_objects=5,
            top_k_keyframes=3,
            max_l3_images=0,
        )
        world.total_tree_candidate_queries += 1
        pos = np.asarray(robot_mem, dtype=np.float64).reshape(3)
        standoff_m = min(1.0, world.stop_radius_m * 0.5)
        approach_xy = self._precise_approach_xy()
        precise = approach_xy is not None
        max_candidates = 3
        out: list[dict[str, Any]] = []
        for row in res.get("top_objects", ()):
            if len(out) >= max_candidates:
                break
            if row.get("semantic_matched", True) is not True:
                continue
            oid = str(row.get("object_id") or "").strip()
            if not oid or oid.startswith("kf:"):
                continue
            node = world.memory.graph.objects.get(oid)
            meta = world.memory.object_metadata(oid)
            if meta is not None and (
                meta.stale
                or (node is not None and world.memory.is_object_refuted_for_query(node, meta, target_label))
            ):
                continue
            world_xyz = row.get("world_xyz")
            if world_xyz is None and node is not None:
                world_xyz = list(node.world_center_xyz)
            if world_xyz is None or len(world_xyz) < 3:
                continue
            label = str(node.label if node is not None else row.get("label") or "").strip()
            if precise:
                has_label_hit = bool(label) and label_match_score(target_label, label) > 0.0
                desc_text = str(
                    meta.description if meta is not None else row.get("description") or ""
                ).strip()
                has_desc_hit = bool(target_description) and (
                    label_match_score(target_description, f"{label} {desc_text}".strip()) > 0.0
                )
                has_retriever_sem = row.get("semantic_matched") is True and (
                    float(row.get("visual_score", 0.0) or 0.0) >= 0.05
                    or float(row.get("description_score", 0.0) or 0.0) >= 0.05
                )
                if not (has_label_hit or has_desc_hit or has_retriever_sem):
                    continue
            projection = self.project_waypoint(
                world_xyz, pos, standoff_m=standoff_m, approach_xy=approach_xy
            )
            if projection is None:
                continue
            (goal_x, goal_y), dist_to_obj = projection
            obj_xyz = np.asarray(world_xyz[:3], dtype=np.float64)
            goal_z = (world.memory.support_z_for_object(node) if node is not None
                      else float(obj_xyz[2]))
            out.append(
                {
                    "kind": "memory_target",
                    "object_id": oid,
                    "label": label,
                    "description": str(meta.description if meta is not None else "")[:80],
                    "spatial_context": str(meta.spatial_context if meta is not None else "")[:60],
                    "observation_count": int(meta.observation_count if meta is not None else 1),
                    "room_id": (node.room_id if node is not None else None),
                    "keyframe_id": (
                        node.anchor_keyframe_id
                        if node is not None
                        else row.get("keyframe_id")
                    ),
                    "xy": [round(goal_x, 2), round(goal_y, 2)],
                    "z": round(goal_z, 3),
                    "object_xyz": [round(float(v), 3) for v in obj_xyz],
                    "dist_m": round(dist_to_obj, 2),
                    "clearance_m": None,
                    "clearance_known": False,
                    "turn_safe": None,
                }
            )
        if not precise and len(out) < max_candidates:
            seen_kf = {str(c.get("keyframe_id") or "") for c in out}
            for kf in res.get("top_keyframes", ()):
                if len(out) >= max_candidates:
                    break
                kf_id = str(kf.get("keyframe_id") or "").strip()
                if not kf_id or kf_id in seen_kf:
                    continue
                if float(kf.get("coarse_score", 0.0) or 0.0) <= 0.0:
                    continue
                kf_pose = world.memory.graph.keyframe_poses.get(kf_id)
                if kf_pose is None:
                    continue
                pose_xyz = np.asarray(kf_pose[:3, 3], dtype=np.float64)
                if not np.all(np.isfinite(pose_xyz)):
                    continue
                seen_kf.add(kf_id)
                out.append(
                    {
                        "kind": "memory_target",
                        "object_id": f"kf:{kf_id}",
                        "label": target_label,
                        "description": "",
                        "spatial_context": "",
                        "observation_count": 1,
                        "room_id": None,
                        "keyframe_id": kf_id,
                        "xy": [round(float(pose_xyz[0]), 2), round(float(pose_xyz[1]), 2)],
                        "z": round(float(pose_xyz[2]), 3),
                        "object_xyz": [round(float(v), 3) for v in pose_xyz],
                        "dist_m": round(float(np.linalg.norm(pose_xyz - pos)), 2),
                        "clearance_m": None,
                        "clearance_known": False,
                        "turn_safe": None,
                    }
                )
        for idx, cand in enumerate(out, start=1):
            cand["id"] = f"M{idx}"
        return out

    def capture_landmark_frame(self) -> LandmarkFrame | MissingLandmarkFrame:
        """核对实时外参与冻结图像，为地标测距提供同帧深度与锚点。"""
        world = self.world
        obs = world.read_observation()
        depth_arr = self._validate_depth_array(obs.get("depth_sensor"))
        if depth_arr is None:
            return MissingLandmarkFrame("no_valid_depth_at_bearing")
        T_anchor_body = None
        robot_mem, yaw_rad, _ = world.agent_pose()
        sensor_poses = world.sensor_poses()
        front_xyz, front_yaw, front_cam_h, live_T_wb, live_T_bc, has_sp = self._resolve_view_pose_mem(
            SURROUND_VIEW_SPECS[0], robot_mem, yaw_rad, sensor_poses
        )
        live_K = self._build_camera_K(depth_arr, has_sensor_pose=has_sp)
        # 若当前位姿或标定已相对 current_kf_id 移动/切换，必须以成对有效的实时 RGB-D 新建来源帧，否则直接拒绝落盘
        kf_pose = world.memory.graph.keyframe_poses.get(world.current_kf_id)
        cur_obs = (
            world.causal_ledger.get_observation(world.current_kf_id)
            if world.causal_ledger is not None
            else None
        )
        cur_meta = cur_obs.metadata if cur_obs is not None else {}
        pose_aligned = bool(
            kf_pose is not None
            and np.allclose(live_T_wb, kf_pose, rtol=0.0, atol=1e-4)
            and "K" in cur_meta
            and "T_body_cam_optical" in cur_meta
            and "height" in cur_meta
            and "width" in cur_meta
            and int(cur_meta["height"]) == int(depth_arr.shape[0])
            and int(cur_meta["width"]) == int(depth_arr.shape[1])
            and np.allclose(live_K, np.asarray(cur_meta["K"], dtype=np.float64), rtol=0.0, atol=1e-4)
            and np.allclose(live_T_bc, np.asarray(cur_meta["T_body_cam_optical"], dtype=np.float64), rtol=0.0, atol=1e-4)
        )
        rgb_live = self._extract_rgb_uint8(obs.get("color_sensor"))
        live_rgbd_paired = bool(rgb_live is not None and rgb_live.shape[:2] == depth_arr.shape[:2])
        reuse_frozen_depth: np.ndarray | None = None
        need_new_frame = not pose_aligned
        if pose_aligned and cur_obs is not None:
            frozen_ok = False
            if cur_obs.depth_16bit_png_ref and Path(cur_obs.depth_16bit_png_ref).is_file():
                try:
                    cand_frozen = load_depth_16bit_png(
                        Path(cur_obs.depth_16bit_png_ref),
                        scale_m_per_unit=float(cur_obs.depth_scale_m_per_unit),
                    )
                    if cand_frozen.shape[:2] == (int(cur_meta["height"]), int(cur_meta["width"])):
                        reuse_frozen_depth = cand_frozen
                        frozen_ok = True
                except (OSError, ValueError):
                    frozen_ok = False
            frozen_rgb: np.ndarray | None = None
            if cur_obs.rgb_ref and Path(cur_obs.rgb_ref).is_file():
                try:
                    from PIL import Image

                    with Image.open(cur_obs.rgb_ref) as im:
                        cand_rgb = self._extract_rgb_uint8(np.asarray(im.convert("RGB"), dtype=np.uint8))
                    if cand_rgb is not None and cand_rgb.shape[:2] == (
                        int(cur_meta["height"]),
                        int(cur_meta["width"]),
                    ):
                        frozen_rgb = cand_rgb
                except (OSError, ValueError):
                    frozen_rgb = None
            if live_rgbd_paired:
                assert rgb_live is not None
                # 实时 RGB-D 配对且 RGB 或深度相对当前帧变化时必须写入新来源帧，防止新语义覆写旧图像帧
                depth_same = bool(
                    frozen_ok
                    and reuse_frozen_depth is not None
                    and np.allclose(
                        np.where(np.isfinite(reuse_frozen_depth), reuse_frozen_depth, 0.0),
                        np.where(
                            np.isfinite(depth_arr[:, :, 0] if depth_arr.ndim == 3 else depth_arr),
                            depth_arr[:, :, 0] if depth_arr.ndim == 3 else depth_arr,
                            0.0,
                        ),
                        rtol=0.0,
                        atol=5e-3,
                    )
                )
                rgb_same = bool(
                    frozen_rgb is not None
                    and frozen_rgb.shape == rgb_live.shape
                    and np.array_equal(frozen_rgb, rgb_live)
                )
                if not depth_same or not rgb_same:
                    need_new_frame = True
            elif not frozen_ok:
                return MissingLandmarkFrame("stale_keyframe_missing_matching_live_rgbd")

        if need_new_frame:
            if not live_rgbd_paired:
                return MissingLandmarkFrame("stale_keyframe_missing_matching_live_rgbd")
            assert rgb_live is not None
            seq_obs = world.memory.allocate_step_seq()
            clr_m, sec_clr = world.occ_grid.estimate_clearance_profile(
                robot_mem, num_sectors=16, max_range_m=4.5
            )
            self._record_observation_and_keyframe(
                seq=seq_obs,
                capture_id=obs.get("capture_id") or uuid4().hex,
                rgb=rgb_live,
                depth=depth_arr,
                robot_mem=front_xyz,
                yaw_rad=front_yaw,
                T_world_body=live_T_wb,
                clr_m=clr_m,
                sec_clr=sec_clr,
                med_depth=self._median_valid_depth(depth_arr),
                submap_id=str(world.current_zone_id or "submap_0"),
                embed_image=False,
                view_name=SURROUND_VIEW_SPECS[0].name,
                yaw_offset_deg=SURROUND_VIEW_SPECS[0].yaw_offset_deg,
                cam_height_m=front_cam_h,
                T_body_cam_optical=live_T_bc,
                has_sensor_pose=has_sp,
            )
            kf_pose = world.memory.graph.keyframe_poses.get(world.current_kf_id)
        elif reuse_frozen_depth is not None:
            # 复用旧关键帧时严格使用该帧自身冻结深度与内参，绝不把未配对新实时深度写入旧帧 ID
            depth_arr = reuse_frozen_depth
            live_K = np.asarray(cur_meta["K"], dtype=np.float64)
            live_T_bc = np.asarray(cur_meta["T_body_cam_optical"], dtype=np.float64)
        if kf_pose is not None and not np.allclose(live_T_wb, kf_pose, rtol=0.0, atol=1e-4):
            T_anchor_body = invert(kf_pose) @ live_T_wb
        return LandmarkFrame(
            world.current_kf_id, depth_arr, "habitat_depth_raycast", "habitat_world",
            live_K, live_T_bc, T_anchor_body,
        )

    def run_contrastive_vision(
        self,
        prompts: Sequence[str],
        *,
        active_target: str = "",
        mode: str = "disambiguate",
    ) -> tuple[list[GroundedDetection], Path | None]:
        """使用 Agent 指定的开放词汇提示词执行多标签聚类与拒答门控检测。"""
        world = self.world
        if (
            world.vision_client is None
            or not world.vision_has_seg
            or world.current_kf_id is None
        ):
            return [], world.current_vis_rgb_path

        clean_prompts = [
            " ".join(str(p).strip().lower().split())
            for p in prompts
            if str(p or "").strip()
        ][:12]
        if not clean_prompts:
            return [], world.current_vis_rgb_path

        obs = world.read_observation()
        live_depth = self._validate_depth_array(obs.get("depth_sensor"))
        live_rgb = self._extract_rgb_uint8(obs.get("color_sensor"))
        if live_depth is None:
            return [], world.current_vis_rgb_path

        robot_mem, yaw_rad, _ = world.agent_pose()
        sensor_poses = world.sensor_poses()
        front_spec = SURROUND_VIEW_SPECS[0]
        front_xyz, front_yaw, front_cam_h, T_world_body, front_T_bc, front_has_sp = (
            self._resolve_view_pose_mem(front_spec, robot_mem, yaw_rad, sensor_poses)
        )
        live_h, live_w = int(live_depth.shape[0]), int(live_depth.shape[1])
        expected_K = self._build_camera_K(live_depth, has_sensor_pose=front_has_sp)
        cur_obs = (
            world.causal_ledger.get_observation(world.current_kf_id)
            if world.current_kf_id is not None
            else None
        )
        cur_obs_meta = cur_obs.metadata if cur_obs is not None else {}
        cur_K_ok = False
        if (
            "K" in cur_obs_meta
            and "T_body_cam_optical" in cur_obs_meta
            and int(cur_obs_meta.get("height", -1)) == live_h
            and int(cur_obs_meta.get("width", -1)) == live_w
        ):
            cur_K_ok = bool(
                np.allclose(front_T_bc, np.asarray(cur_obs_meta["T_body_cam_optical"], dtype=np.float64), rtol=0.0, atol=1e-4)
                and np.allclose(expected_K, np.asarray(cur_obs_meta["K"], dtype=np.float64), rtol=0.0, atol=1e-4)
            )
        cur_pose_matches = (
            world.current_kf_id in world.memory.graph.keyframe_poses
            and np.allclose(
                T_world_body,
                world.memory.graph.keyframe_poses[world.current_kf_id],
                rtol=0.0,
                atol=1e-4,
            )
            and cur_K_ok
        )
        use_frozen_current = bool(
            cur_pose_matches
            and world.current_raw_rgb_path is not None
            and world.current_raw_rgb_path.is_file()
            and world.current_depth_path is not None
            and world.current_depth_path.is_file()
        )
        frozen_rgb: np.ndarray | None = None
        frozen_depth: np.ndarray | None = None
        if use_frozen_current:
            from PIL import Image

            assert world.current_raw_rgb_path is not None and world.current_depth_path is not None
            try:
                with Image.open(world.current_raw_rgb_path) as im:
                    cand_rgb = self._extract_rgb_uint8(np.asarray(im.convert("RGB"), dtype=np.uint8))
                cand_depth = load_depth_16bit_png(
                    world.current_depth_path, scale_m_per_unit=world.depth_scale_m_per_unit
                )
                if (
                    cand_rgb is None
                    or cand_depth is None
                    or cand_rgb.shape[:2] != (live_h, live_w)
                    or cand_depth.shape[:2] != (live_h, live_w)
                ):
                    use_frozen_current = False
                else:
                    frozen_rgb = cand_rgb
                    frozen_depth = cand_depth
            except (OSError, ValueError):
                use_frozen_current = False

        if not use_frozen_current and (live_rgb is None or live_rgb.shape[:2] != live_depth.shape[:2]):
            return [], world.current_vis_rgb_path

        live_clr_m: float | None = None
        live_sec_clr: np.ndarray | None = None
        live_med_depth = 3.0
        if not use_frozen_current:
            live_med_depth = self._median_valid_depth(live_depth)
            live_clr_m, live_sec_clr = world.occ_grid.estimate_clearance_profile(
                robot_mem, num_sectors=16, max_range_m=4.5
            )

        # 全部前置输入（含冻结 PNG/RGB 解码、实数深度与尺寸/清晰度预检）通过后再变更目标、清理消歧并分配步序列号
        world.set_active_target(active_target)
        world.clear_disambiguation()
        seq = world.memory.allocate_step_seq()
        if use_frozen_current:
            assert frozen_rgb is not None and frozen_depth is not None
            rgb = frozen_rgb
            depth = frozen_depth
            front_K = np.asarray(cur_obs_meta["K"], dtype=np.float64)
            front_T_bc = np.asarray(cur_obs_meta["T_body_cam_optical"], dtype=np.float64)
            front_cam_h = float(front_T_bc[2, 3])
        else:
            assert live_rgb is not None
            rgb = live_rgb
            depth = live_depth
            front_K = expected_K
            self._record_observation_and_keyframe(
                seq=seq,
                capture_id=self._sensor_capture_id(obs, getattr(world, "episode", None), robot_mem, yaw_rad),
                rgb=rgb,
                depth=depth,
                robot_mem=front_xyz,
                yaw_rad=front_yaw,
                T_world_body=T_world_body,
                clr_m=live_clr_m,
                sec_clr=live_sec_clr,
                med_depth=live_med_depth,
                submap_id=str(world.current_zone_id or "submap_0"),
                embed_image=False,
                view_name=front_spec.name,
                yaw_offset_deg=front_spec.yaw_offset_deg,
                cam_height_m=front_cam_h,
                T_body_cam_optical=front_T_bc,
                has_sensor_pose=front_has_sp,
            )

        request = world.vision_request
        source_id = world.current_kf_id
        low_thr = 0.15 if mode == "disambiguate" else world.vision_score_threshold
        raw_dets = vision_at_pose(world.vision_client, front_xyz, front_yaw).segment_text(
            rgb,
            clean_prompts,
            score_threshold=low_thr,
            max_detections=16,
            include_masks=True,
            include_crop_embeddings=world.vision_has_embed,
        )
        grounded = ground_detections_with_depth(
            raw_dets,
            depth,
            camera_height_m=front_cam_h,
            multilabel_cluster=(mode == "disambiguate"),
            abstain_threshold=world.vision_score_threshold,
            K=front_K,
            T_body_cam_optical=front_T_bc,
        )
        if world.vision_request != request or world.current_kf_id != source_id:
            return grounded, None
        world.total_vision_dets += len(grounded)
        self._fuse_detections(
            grounded,
            source_id,
            seq,
            min_score=world.vision_score_threshold, depth=depth,
        )
        vis_path = world.current_raw_rgb_path
        if world.vision_enhance_overlay and grounded:
            self._vis_seq += 1
            vis_path = render_visual_enhancement_overlay(
                rgb,
                grounded,
                world.frames_dir / f"vis_{self._vis_seq:04d}.png",
                target_label=active_target,
            )
        world.current_detections = grounded
        world.current_vis_rgb_path = vis_path
        if active_target:
            matched_dets = [
                g
                for g in grounded
                if not g.abstain
                and (
                    _label_strict_match(active_target, g.label)
                    or any(
                        _label_strict_match(active_target, clbl)
                        and sc >= world.vision_score_threshold
                        for clbl, sc in g.candidate_scores.items()
                    )
                )
            ]
            if matched_dets and mode == "disambiguate":
                world.latest_disambiguated_ok = True
                world.latest_disambiguated_kf = source_id
                world.latest_disambiguated_target = world.active_target
                world.latest_disambiguated_object_id = None
                world.latest_disambiguated_det_id = None
                # 仅当本帧唯一命中 1 条非 abstain 目标检测且唯一归属单实例时，写入完整消歧三元组
                if len(matched_dets) == 1:
                    only_det = matched_dets[0]
                    det_id_val = str(getattr(only_det, "det_id", "") or "").strip() or None
                    bound_oid = str(getattr(only_det, "object_id", "") or "").strip() or None
                    if bound_oid is None and source_id is not None:
                        pose_mat = world.memory.graph.keyframe_poses.get(source_id)
                        loc = getattr(only_det, "local_xyz", None)
                        if pose_mat is not None and loc is not None and len(loc) >= 3:
                            w_pt = pose_mat[:3, :3] @ np.asarray(loc[:3], dtype=np.float64) + pose_mat[:3, 3]
                            scored_objs: list[tuple[float, str]] = []
                            for oid_k, obj_k in world.memory.graph.objects.items():
                                if not _label_strict_match(active_target, obj_k.label):
                                    continue
                                meta_k = world.memory.object_metadata(oid_k)
                                if meta_k is not None and (
                                    meta_k.stale
                                    or world.memory.is_object_refuted_for_query(obj_k, meta_k, active_target)
                                ):
                                    continue
                                dist_k = float(np.linalg.norm(np.asarray(obj_k.world_center_xyz, dtype=np.float64) - w_pt))
                                if dist_k <= 0.75:
                                    scored_objs.append((dist_k, oid_k))
                            scored_objs.sort(key=lambda pair: pair[0])
                            if len(scored_objs) == 1 or (
                                len(scored_objs) >= 2 and (scored_objs[1][0] - scored_objs[0][0]) >= 0.25
                            ):
                                bound_oid = scored_objs[0][1]
                    if bound_oid is not None and det_id_val is not None:
                        world.latest_disambiguated_object_id = bound_oid
                        world.latest_disambiguated_det_id = det_id_val
        return grounded, vis_path
