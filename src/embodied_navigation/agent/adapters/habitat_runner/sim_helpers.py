"""Habitat-Sim 初始化、接近度评估与参考视角渲染辅助函数。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.agent.adapters.habitat_unprivileged import SensorEpisode, sensor_action_port, habitat_camera_mount
from embodied_navigation.localization_mapping.rgbd_odometry import DepthCalibration
from embodied_navigation.agent.tools import (
    SURROUND_VIEW_SPECS,
    is_official_viewpoint_reached,
)
from embodied_navigation.agent.tools.habitat_scorer import DEFAULT_PARITY_COLUMNS, executor_identity
from embodied_navigation.common.geometry import quaternion_matrix
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
    is_confusable_label,
    label_morphology_match,
)
from embodied_navigation.planning.exploration.habitat import (
    HabitatObjectGT,
    hab_to_mem,
    is_geodesic_target_reached,
)


EXECUTOR_MODE = "privileged_navmesh_follower"
EXECUTOR_MODE_NOTE = "Habitat NavMesh simulation proxy for future real LiDAR SLAM + 3D PCT/SCAN execution"


class ReferenceStateRestoreError(RuntimeError):
    """参考相机采集结束后无法恢复共享仿真状态。"""


def empty_radius_flags() -> dict[str, bool]:
    """返回初始化后的多半径评估标志字典。"""
    return {name: False for name, _, _ in DEFAULT_PARITY_COLUMNS}


def eval_radius_flags(euc_m: float, geo_m: float) -> dict[str, bool]:
    """评估指定位姿下单个实例在各半径阈值下的到达标志。"""
    return {
        name: (is_official_viewpoint_reached(geo_m, radius)
               if criterion == "viewpoint_geodesic"
               else is_geodesic_target_reached(geo_m, euc_m, radius))
        for name, criterion, radius in DEFAULT_PARITY_COLUMNS
    }


def create_habitat_sim(
    *,
    scene_dataset_config: str,
    scene_id: str,
    surround_mode: str,
    turn_angle_deg: float,
    gpu_device_id: int,
    ingest_views: str = "front",
    executor_kind: str = EXECUTOR_MODE,
    sensor_calibration: DepthCalibration = DepthCalibration(),
) -> Any:
    """创建配置好 RGB-D（及可选语义与环视传感器）的 Habitat-Sim 仿真器。"""
    import habitat_sim

    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_dataset_config_file = scene_dataset_config
    sim_cfg.scene_id = scene_id
    sim_cfg.enable_physics = True
    sim_cfg.gpu_device_id = gpu_device_id

    specs = []
    surround = surround_mode != "none" or ingest_views == "surround4"
    views = SURROUND_VIEW_SPECS if surround else SURROUND_VIEW_SPECS[:1]
    for view in views:
        position, rotation = habitat_camera_mount(sensor_calibration, view.yaw_offset_deg)
        # Habitat-Sim 的传感器安装欧拉角为固定轴 xyz 外旋。
        if sensor_calibration == DepthCalibration():
            angles = [0., math.radians(view.yaw_offset_deg), 0.]
        else:
            angles = Rotation.from_matrix(rotation).as_euler("xyz").tolist()
        channels = [(view.color_uuid, habitat_sim.SensorType.COLOR),
                    (view.depth_uuid, habitat_sim.SensorType.DEPTH)]
        if view.name == "front" and executor_kind == EXECUTOR_MODE:
            channels.append(("semantic_sensor", habitat_sim.SensorType.SEMANTIC))
        for uuid_name, stype in channels:
            sp = habitat_sim.CameraSensorSpec()
            sp.uuid = uuid_name
            sp.sensor_type = stype
            sp.resolution = [512, 512]
            sp.position = position.tolist()
            sp.orientation = angles
            sp.hfov = float(sensor_calibration.hfov_deg)
            specs.append(sp)

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = specs
    agent_cfg.action_space = {
        "move_forward": habitat_sim.agent.ActionSpec(
            "move_forward", habitat_sim.agent.ActuationSpec(amount=0.25)
        ),
        "turn_left": habitat_sim.agent.ActionSpec(
            "turn_left", habitat_sim.agent.ActuationSpec(amount=float(turn_angle_deg))
        ),
        "turn_right": habitat_sim.agent.ActionSpec(
            "turn_right", habitat_sim.agent.ActuationSpec(amount=float(turn_angle_deg))
        ),
    }
    return habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))


def run_on_sim(sim_obj: Any, fn: Callable[[Any], Any]) -> Any:
    """直接执行 ``fn(raw_sim)``，或通过 ``SharedHabitatSceneHost`` 代理原子执行。"""
    if hasattr(sim_obj, "run_atomic"):
        return sim_obj.run_atomic(fn)
    return fn(sim_obj)


def make_sensor_episode(
    sim,
    calibration,
    ingest_views,
    surround_mode,
    private_positions,
    sensor_port=None,
    *,
    step_duration_s: float = 0.25,
):
    """在宿主锁内筛选并复制图像，私有评分轨迹只追加到计分端。"""
    surround = ingest_views == "surround4" or surround_mode != "none"
    options = dict(surround=surround, surround_depth=ingest_views == "surround4")
    if sensor_port is not None:
        port = sensor_action_port(sensor_port.observe, sensor_port.perform, **options)
        return SensorEpisode(port, calibration=calibration)

    step_s = float(step_duration_s)
    if not math.isfinite(step_s) or step_s < 0.0:
        raise ValueError(f"step_duration_s must be finite and >= 0, got {step_duration_s!r}")
    step_ns = round(step_s * 1e9)
    # 同一会话内保持时钟标识恒定，避免触发宿主时钟变更校验失败。
    clock_state: dict[str, Any] = {
        "last_ns": None,
        "clock_id": "habitat_discrete_step" if step_ns > 0 else None,
    }

    def _raw_world_ns(raw: Any) -> int | None:
        world_time = getattr(raw, "get_world_time", None)
        return round(float(world_time()) * 1e9) if world_time is not None else None

    def observe_raw(raw: Any) -> Any:
        raw_ns = _raw_world_ns(raw)
        if step_ns > 0:
            base_ns = 0 if raw_ns is None else raw_ns
            prev_ns = clock_state["last_ns"]
            clock_state["last_ns"] = base_ns if prev_ns is None else max(int(prev_ns), base_ns)
        elif raw_ns is not None:
            clock_state["last_ns"] = raw_ns
            clock_state["clock_id"] = "habitat_sim"
        return raw.get_sensor_observations()

    def advance(raw, action):
        obs = raw.step(action)
        private_positions.append(np.array(raw.agents[0].get_state().position, copy=True))
        raw_ns = _raw_world_ns(raw)
        if step_ns > 0:
            prev_ns = 0 if clock_state["last_ns"] is None else int(clock_state["last_ns"])
            candidate_ns = prev_ns + step_ns
            clock_state["last_ns"] = candidate_ns if raw_ns is None else max(raw_ns, candidate_ns)
        elif raw_ns is not None:
            clock_state["last_ns"] = raw_ns
            clock_state["clock_id"] = "habitat_sim"
        return obs

    radius = run_on_sim(sim, lambda raw: float(getattr(
        getattr(raw.agents[0], "agent_config", None), "radius", 0.2)))

    def stamp(_raw):
        return clock_state["last_ns"], clock_state["clock_id"]

    port = sensor_action_port(observe_raw, advance, stamp=stamp,
                              atomic=lambda read: run_on_sim(sim, read), **options)
    return SensorEpisode(port, calibration=calibration, radius_m=radius)


def compute_geodesic_dist(sim: Any, start_hab: Sequence[float], end_hab: Sequence[float]) -> float:
    """计算 Habitat NavMesh 最短测地线距离；若不连通则返回 inf。"""
    import habitat_sim

    sp = habitat_sim.ShortestPath()
    sp.requested_start = np.asarray(start_hab, dtype=np.float32)
    sp.requested_end = np.asarray(end_hab, dtype=np.float32)
    if sim.pathfinder.find_path(sp) and math.isfinite(float(sp.geodesic_distance)):
        return float(sp.geodesic_distance)
    return float("inf")


def record_accepted_viewpoint_stop(
    state: dict[str, Any], geodesic_m: float, stop_radius_m: float, *, is_first: bool,
) -> None:
    """按该子任务的合法视点半径登记已执行的 STOP。"""
    if is_official_viewpoint_reached(geodesic_m, stop_radius_m):
        state["stop_verified_gt"] = True
        state["oracle_reached"] = True
        if is_first:
            state["first_stop_success"] = True
    else:
        state["false_stops"] += 1


def eval_gt_proximity(
    sim: Any,
    robot_hab: Sequence[float],
    gt_list: Sequence[HabitatObjectGT],
    stop_radius_m: float,
    *,
    on_sim_fn: Callable[[Any, Callable[[Any], Any]], Any] = run_on_sim,
    geodesic_dist_fn: Callable[[Any, Sequence[float], Sequence[float]], float] = compute_geodesic_dist,
) -> tuple[float, float, bool, HabitatObjectGT | None, dict[str, bool]]:
    """计算最佳欧氏表面距离、最佳视点测地线距离及到达标志。"""

    def _eval(raw_sim: Any) -> tuple[float, float, bool, HabitatObjectGT | None, dict[str, bool]]:
        best_euc = float("inf")
        best_geo = float("inf")
        best_gt: HabitatObjectGT | None = None
        reached = False
        flags = empty_radius_flags()
        start = np.asarray(robot_hab, dtype=np.float32)
        snap = getattr(getattr(raw_sim, "pathfinder", None), "snap_point", None)
        start_snap_error = None
        r_mem = np.asarray(hab_to_mem(robot_hab), dtype=np.float64)
        for gt in gt_list:
            if gt.surface_points_mem:
                surf_arr = np.asarray(gt.surface_points_mem, dtype=np.float64)
                d_euc = float(np.min(np.linalg.norm(surf_arr - r_mem[None, :], axis=1)))
            else:
                d_euc = float(np.linalg.norm(r_mem - np.asarray(gt.center_mem, dtype=np.float64)))
            obj_best_geo = float("inf")
            # Habitat 接受 float32 端点；按直线下界剪枝前需预留
            # pathfinder 舍入误差余量。
            bounds = [(math.dist(start, np.asarray(vp, dtype=np.float32)), vp)
                      for vp in gt.viewpoints_hab]
            for lower_bound, vp in sorted(bounds, key=lambda item: item[0]):
                limit = obj_best_geo + 1e-5 * max(1.0, obj_best_geo)
                if lower_bound > limit:
                    # find_path 可能会把请求端点吸附到 NavMesh 上；
                    # 丢弃查询前需先减去两端点的吸附位移。
                    if snap is None:
                        break
                    if start_snap_error is None:
                        start_snap_error = math.dist(start, snap(start))
                    end = np.asarray(vp, dtype=np.float32)
                    if lower_bound - start_snap_error - math.dist(end, snap(end)) > limit:
                        continue
                d_geo = geodesic_dist_fn(raw_sim, robot_hab, vp)
                if d_geo < obj_best_geo:
                    obj_best_geo = d_geo
            for key, hit in eval_radius_flags(d_euc, obj_best_geo).items():
                flags[key] |= hit
            if obj_best_geo < best_geo:
                best_geo = obj_best_geo
                best_gt = gt
            if d_euc < best_euc:
                best_euc = d_euc
            if is_geodesic_target_reached(obj_best_geo, d_euc, stop_radius_m):
                reached = True
        return best_euc, best_geo, reached, best_gt, flags

    return on_sim_fn(sim, _eval)


def render_reference_goal_image(
    sim: Any,
    *,
    cam_pos_hab: Sequence[float],
    cam_rot_xyzw: Sequence[float],
    hfov_deg: float | None = None,
    out_path: Path,
    image_jpeg_quality: int = 85,
    sensor_calibration: DepthCalibration = DepthCalibration(),
    on_sim_fn: Callable[[Any, Callable[[Any], Any]], Any] = run_on_sim,
) -> Path | None:
    """渲染私有 GOAT 参考图像位姿，且不改变机器人状态或地图。"""
    if len(cam_pos_hab) != 3 or len(cam_rot_xyzw) != 4:
        return None
    quat = np.asarray(cam_rot_xyzw, dtype=np.float64)
    quat_norm = np.linalg.norm(quat)
    if not (np.isfinite(cam_pos_hab).all() and np.isfinite(quat_norm) and quat_norm > 0):
        return None
    if hfov_deg is not None and not 0.0 < float(hfov_deg) < 180.0:
        return None
    rx, ry, rz, rw = quat / quat_norm
    rot_mat = quaternion_matrix(rw, rx, ry, rz)[:3, :3]
    mount_pos, mount_rot = habitat_camera_mount(sensor_calibration)
    base_rotation = rot_mat @ mount_rot.T
    rx, ry, rz, rw = Rotation.from_matrix(base_rotation).as_quat()
    sensor_offset_world = base_rotation @ mount_pos
    if hfov_deg is None and sensor_calibration.hfov_deg != 90.:
        hfov_deg = 90.
    base_pos = np.asarray(cam_pos_hab[:3], dtype=np.float64) - sensor_offset_world

    def _capture_ref(raw_sim: Any) -> np.ndarray | None:
        agent = raw_sim.agents[0]
        st_orig = agent.get_state()
        sensors_map = getattr(agent, "_sensors", None) or getattr(raw_sim, "_sensors", None)
        color_sensor = (
            sensors_map.get("color_sensor") if isinstance(sensors_map, Mapping) else None
        )
        color_sensor = getattr(color_sensor, "_sensor_object", color_sensor)
        orig_fov: Any = None
        fov_mode: str | None = None
        try:
            if hfov_deg is not None:
                if hasattr(color_sensor, "fov"):
                    orig_fov = color_sensor.fov
                    fov_mode = "fov"
                    color_sensor.fov = float(hfov_deg)
                elif hasattr(color_sensor, "specification") and hasattr(
                    color_sensor, "set_projection_params"
                ):
                    orig_fov = float(color_sensor.specification().hfov)
                    tmp_spec = color_sensor.specification()
                    fov_mode = "spec"
                    tmp_spec.hfov = float(hfov_deg)
                    color_sensor.set_projection_params(tmp_spec)
                else:
                    return None

            st_tmp = agent.get_state()
            st_tmp.position = base_pos.astype(np.float32)
            try:
                import quaternion as _quat  # type: ignore[import-not-found]

                st_tmp.rotation = _quat.quaternion(rw, rx, ry, rz)
            except ImportError:
                st_tmp.rotation = np.array([rw, rx, ry, rz], dtype=np.float32)
            agent.set_state(st_tmp)
            obs = raw_sim.get_sensor_observations()
            rgb = obs.get("color_sensor") if isinstance(obs, dict) else None
            if isinstance(rgb, np.ndarray) and rgb.ndim == 3 and rgb.shape[2] >= 3:
                return np.array(rgb[:, :, :3], dtype=np.uint8, copy=True)
            return None
        finally:
            try:
                try:
                    if orig_fov is not None and color_sensor is not None:
                        if fov_mode == "fov":
                            color_sensor.fov = orig_fov
                        elif fov_mode == "spec":
                            rest_spec = color_sensor.specification()
                            rest_spec.hfov = orig_fov
                            color_sensor.set_projection_params(rest_spec)
                finally:
                    if hasattr(st_orig, "sensor_states"):
                        try:
                            agent.set_state(
                                st_orig,
                                reset_sensors=False,
                                infer_sensor_states=False,
                            )
                        except TypeError:
                            agent.set_state(st_orig)
                    else:
                        agent.set_state(st_orig)
            except Exception as exc:
                raise ReferenceStateRestoreError("reference sensor or pose restoration failed") from exc

    rgb_arr = on_sim_fn(sim, _capture_ref)
    if rgb_arr is None:
        return None
    from PIL import Image

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_arr).save(
        out_path,
        format="JPEG",
        quality=image_jpeg_quality,
        optimize=True,
    )
    return out_path


def load_rgb_array(img_path: Path | str | None) -> np.ndarray | None:
    """安全加载 RGB 图像为 HxWx3 uint8 数组，文件缺失或解码失败返回 None。"""
    if img_path is None:
        return None
    try:
        p = Path(img_path)
        if not p.is_file():
            return None
        from PIL import Image

        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 3 and arr.shape[0] > 0 and arr.shape[1] > 0:
            return arr
    except Exception:
        return None
    return None


def resolve_localized_reference_crop(
    ref_rgb: np.ndarray,
    *,
    reference_image_mask: Any = None,
    daemon: Any = None,
    target_category: str = "",
) -> tuple[np.ndarray, np.ndarray] | None:
    """严格唯一定位参考图中的目标前景区域；多实例同类歧义或无明确前景来源时一律保守返回 None。"""
    rh, rw = int(ref_rgb.shape[0]), int(ref_rgb.shape[1])
    if rh <= 0 or rw <= 0:
        return None
    # 1) 优先使用显式参考目标前景掩码
    if reference_image_mask is not None:
        rm = np.asarray(reference_image_mask, dtype=bool)
        if rm.ndim > 2:
            rm = np.any(rm, axis=-1)
        if rm.shape[:2] == (rh, rw) and bool(np.any(rm)):
            return ref_rgb[rm].astype(np.float64), rm
        return None

    # 2) 无显式掩码时，仅当视觉分割在参考图中唯一命中 1 个目标类别前景掩码时才采信（多实例同类歧义一律返回 None）
    vclient = getattr(daemon, "vision_client", None) if daemon is not None else None
    if (
        vclient is not None
        and target_category
        and callable(getattr(vclient, "segment_text", None))
    ):
        try:
            ref_dets = vclient.segment_text(
                ref_rgb,
                [target_category],
                score_threshold=0.25,
                max_detections=8,
                include_masks=True,
            )
            plausible_count = 0
            valid_masks: list[np.ndarray] = []
            for rd in ref_dets or ():
                rlbl = str(getattr(rd, "label", "") or "").strip()
                if not rlbl or not label_morphology_match(target_category, rlbl):
                    continue
                if is_confusable_label(target_category, rlbl):
                    continue
                if bool(getattr(rd, "abstain", False)):
                    continue
                rsc = getattr(rd, "score", None)
                rbox = getattr(rd, "box_xyxy", None)
                has_valid_box = (
                    isinstance(rbox, (list, tuple))
                    and len(rbox) >= 4
                    and float(rbox[2]) > float(rbox[0])
                    and float(rbox[3]) > float(rbox[1])
                )
                rmask = getattr(rd, "mask", None)
                has_valid_mask = False
                rm_arr: np.ndarray | None = None
                if rmask is not None:
                    rm_arr = np.asarray(rmask, dtype=bool)
                    if rm_arr.ndim > 2:
                        rm_arr = np.any(rm_arr, axis=-1)
                    has_valid_mask = bool(rm_arr.shape[:2] == (rh, rw) and bool(np.any(rm_arr)))
                # 先统计全部有依据的同类候选实例（含仅有有效框而缺掩码的候选），避免因另一实例缺掩码而丢失歧义
                if has_valid_mask or has_valid_box or (rsc is not None and float(rsc) >= 0.25):
                    plausible_count += 1
                if has_valid_mask and rm_arr is not None:
                    valid_masks.append(rm_arr)
            if plausible_count == 1 and len(valid_masks) == 1:
                return ref_rgb[valid_masks[0]].astype(np.float64), valid_masks[0]
        except Exception:
            pass

    # 无显式参考前景掩码且无法唯一分割定位参考目标时，严禁拿整图或最高分干扰实例冒充目标前景，保守返回 None
    return None


def _extract_reference_foreground_pixels(
    ref_rgb: np.ndarray,
    *,
    reference_image_mask: Any = None,
    daemon: Any = None,
    target_category: str = "",
) -> np.ndarray | None:
    """提取参考图中唯一精确定位的目标前景像素；归属不明或背景主导时返回 None。"""
    loc = resolve_localized_reference_crop(
        ref_rgb,
        reference_image_mask=reference_image_mask,
        daemon=daemon,
        target_category=target_category,
    )
    return loc[0] if loc is not None else None


def save_localized_reference_crop(
    ref_rgb: np.ndarray,
    fg_mask: np.ndarray,
    ref_path: Path | str,
) -> Path | None:
    """按唯一前景掩码裁切并屏蔽背景后落盘，供 Agent 对照目标外观。"""
    ys, xs = np.where(fg_mask)
    if ys.size == 0 or xs.size == 0:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = ref_rgb[y0:y1, x0:x1].copy()
    sub_mask = fg_mask[y0:y1, x0:x1]
    crop[~sub_mask] = 0
    src_p = Path(ref_path)
    crop_p = src_p.with_name(f"{src_p.stem}_localized_crop.png")
    try:
        from PIL import Image

        Image.fromarray(crop.astype(np.uint8), mode="RGB").save(crop_p)
        return crop_p
    except Exception:
        return None
