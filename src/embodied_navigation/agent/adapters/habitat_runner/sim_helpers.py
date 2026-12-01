"""Habitat-Sim initialization, proximity evaluation, and reference-view rendering helpers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from embodied_navigation.agent.tools import (
    SURROUND_VIEW_SPECS,
    is_official_viewpoint_reached,
)
from embodied_navigation.agent.tools.habitat_scorer import DEFAULT_PARITY_COLUMNS
from embodied_navigation.common.geometry import quaternion_matrix
from embodied_navigation.planning.exploration.habitat_memory_runner import (
    HabitatObjectGT,
    hab_to_mem,
    is_geodesic_target_reached,
)


EXECUTOR_MODE = "privileged_navmesh_follower"
EXECUTOR_MODE_NOTE = "Habitat NavMesh simulation proxy for future real LiDAR SLAM + 3D PCT/SCAN execution"


def empty_radius_flags() -> dict[str, bool]:
    """Return initialized multi-radius evaluation flags."""
    return {name: False for name, _, _ in DEFAULT_PARITY_COLUMNS}


def eval_radius_flags(euc_m: float, geo_m: float) -> dict[str, bool]:
    """Evaluate each radius for one instance at one pose."""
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
) -> Any:
    """Create a Habitat-Sim simulator configured for RGB-D(+semantic) and optional surround sensors."""
    import habitat_sim

    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_dataset_config_file = scene_dataset_config
    sim_cfg.scene_id = scene_id
    sim_cfg.enable_physics = True
    sim_cfg.gpu_device_id = gpu_device_id

    specs = []
    for uuid_name, stype in (
        ("color_sensor", habitat_sim.SensorType.COLOR),
        ("depth_sensor", habitat_sim.SensorType.DEPTH),
        ("semantic_sensor", habitat_sim.SensorType.SEMANTIC),
    ):
        sp = habitat_sim.CameraSensorSpec()
        sp.uuid = uuid_name
        sp.sensor_type = stype
        sp.resolution = [512, 512]
        sp.position = [0.0, 0.88, 0.0]
        specs.append(sp)

    if surround_mode != "none":
        for vspec in SURROUND_VIEW_SPECS[1:]:
            for uuid_name, stype in (
                (vspec.color_uuid, habitat_sim.SensorType.COLOR),
                (vspec.depth_uuid, habitat_sim.SensorType.DEPTH),
            ):
                sp = habitat_sim.CameraSensorSpec()
                sp.uuid = uuid_name
                sp.sensor_type = stype
                sp.resolution = [512, 512]
                sp.position = [0.0, 0.88, 0.0]
                sp.orientation = [0.0, math.radians(vspec.yaw_offset_deg), 0.0]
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
    """Execute ``fn(raw_sim)`` directly or atomically via ``SharedHabitatSceneHost`` proxy."""
    if hasattr(sim_obj, "run_atomic"):
        return sim_obj.run_atomic(fn)
    return fn(sim_obj)


def compute_geodesic_dist(sim: Any, start_hab: Sequence[float], end_hab: Sequence[float]) -> float:
    """Compute Habitat NavMesh shortest geodesic distance, or inf if disconnected."""
    import habitat_sim

    sp = habitat_sim.ShortestPath()
    sp.requested_start = np.asarray(start_hab, dtype=np.float32)
    sp.requested_end = np.asarray(end_hab, dtype=np.float32)
    if sim.pathfinder.find_path(sp) and math.isfinite(float(sp.geodesic_distance)):
        return float(sp.geodesic_distance)
    return float("inf")


def eval_gt_proximity(
    sim: Any,
    robot_hab: Sequence[float],
    gt_list: Sequence[HabitatObjectGT],
    stop_radius_m: float,
    *,
    on_sim_fn: Callable[[Any, Callable[[Any], Any]], Any] = run_on_sim,
    geodesic_dist_fn: Callable[[Any, Sequence[float], Sequence[float]], float] = compute_geodesic_dist,
) -> tuple[float, float, bool, HabitatObjectGT | None, dict[str, bool]]:
    """Compute best Euclidean surface distance, best viewpoint geodesic distance, and reach flag."""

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
            # Habitat accepts float32 endpoints. Allow for pathfinder rounding
            # before pruning by the straight-line lower bound.
            bounds = [(math.dist(start, np.asarray(vp, dtype=np.float32)), vp)
                      for vp in gt.viewpoints_hab]
            for lower_bound, vp in sorted(bounds, key=lambda item: item[0]):
                limit = obj_best_geo + 1e-5 * max(1.0, obj_best_geo)
                if lower_bound > limit:
                    # find_path can clamp requested endpoints onto the NavMesh.
                    # Subtract both endpoint displacements before dropping a query.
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
    on_sim_fn: Callable[[Any, Callable[[Any], Any]], Any] = run_on_sim,
) -> Path | None:
    """Render a private GOAT reference image pose without altering robot state or maps."""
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
    sensor_offset_world = rot_mat @ np.array([0.0, 0.88, 0.0], dtype=np.float64)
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
                from embodied_navigation.agent.adapters.habitat_scene_pool import ReferenceStateRestoreError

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
