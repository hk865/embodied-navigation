"""只读验收封存的机器人输入，证据写入私有区，不向 ROS、动作邮箱或感知端口发送数据。"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
from uuid import UUID

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.project import data_root
from embodied_navigation.simulation.dynanav.capture.lidar import (
    COMPLETE_SCAN_CONFIG_ID, COMPLETE_SCAN_COORD_FRAME_START_PHASE_NS, COMPLETE_SCAN_PERIOD_NS, COMPLETE_SCAN_SENSOR_ID,
)
from embodied_navigation.simulation.dynanav.rtx_deskewed_perception import message_stamp_ns
from ..launch import check_volume, git
from ..rtx_audit import CLOCK, DEPTH, IMU, INFO, LIDAR, LIO_CLOUD, LIO_ODOMETRY, POST_VIO, RGB, SCAN, source_rows, mcap_inventory
from .evidence import unique_fields


TOPICS = {
    CLOCK: "rosgraph_msgs/msg/Clock", IMU: "sensor_msgs/msg/Imu",
    RGB: "sensor_msgs/msg/Image", INFO: "sensor_msgs/msg/CameraInfo", DEPTH: "sensor_msgs/msg/Image",
    LIDAR: "sensor_msgs/msg/PointCloud2", SCAN: "dynanav_sensor_msgs/msg/CompleteLidarScan",
}
# 核验规则独立于打包器。即使上游新增物体编号，审计也不能跟着自动放行。
FIELDS = (("x", 0, 7), ("y", 4, 7), ("z", 8, 7), ("intensity", 12, 7), ("t", 16, 6),
          ("reflectivity", 20, 4), ("ring", 22, 2), ("ambient", 24, 4), ("range", 28, 6))
PUBLIC = ("interactive", "interactive_frames", "interactive_ring")
POSE_SOURCES = {"livo_post_vio": ("dynanav_lio_map", POST_VIO),
                "backend_corrected": ("map", "/dynanav/backend/corrected_odometry")}
MAIL = {"observation.json", "request.json", "receipts.jsonl", "operator-state.json", "heartbeat.json",
        "planner_provenance.jsonl",
        "planner_worker_parameters.json", "pause_request.json", "pause_status.json", "planner_yaw_query.json",
        "planner_request.json", "planner_global_route.json", "planner_yaw_space.json", "planner_path.json"}
MEASURED = {"points_xyz_m", "point_source_stamp_ns", "trajectory_body_xyz_m", "lio_pose_stamp_ns",
            "lio_pose_xyz_xyzw", "provenance_json"}
IMAGE_FIELDS = {"cadence", "frame", "ground_truth_included", "image", "image_frame_is_a_timestamp",
                "interval_s", "path", "pose_included", "source_time_s", "stamp_s"}
SENSITIVE = {
    "actor", "actors", "actor_id", "actor_name", "actor_pose", "bbox", "bbox3d", "boxes", "citizen",
    "director", "entities", "entity_id", "ground_truth", "ground_truth_category", "gt", "gt_pose", "npc",
    "npc_id", "npc_state", "object_id", "percept", "personality", "physical_onset_s", "private",
    "residents", "roles", "agent_pose", "observer_pose", "stimulus_bus", "event_id", "role", "sim_truth", "stimulus", "stimuli", "traits", "truth", "witness",
    "box_down", "shockwave", "victim", "stimulus_id", "actor_index", "body_paths", "saw_dog", "witness_key",
    "bodies", "joints_t", "joints_q", "labels", "appearance", "subject_description", "prop_index", "prop_name",
    "actor_trajectory_ref", "prop_trajectory_ref", "first_target_visible_s", "first_diagnostic_visible_s",
    "target_visible_evidence_ref", "physical_effect_s", "witness_id", "movability",
    "first_unoccluded_visible_s", "altruism", "compliance", "curiosity", "distraction", "stamina", "caution",
    "answer", "answers", "scorable", "evidence_refs", "global_incidents", "prone_evidence",
    "visible_source_stamp_ns", "target_source_stamp_ns", "outcome_first_visible_s", "outcome_observed",
    "props", "root", "events", "clips", "links", "link_paths", "prop_surfaces", "ghost_kind", "optical_trust",
    "observed_routine_counts", "signs", "global_counts", "pickup_associations", "unresolved_pickups",
    "routine_evidence", "routine_evidence_recorded", "qa_scoring", "memory_items", "wayfinding", "guideposts",
    "first_joint_ns", "first_unattended", "watched_person", "watched_bag", "bag_seen", "startle_count",
    "social_startle_penalty", "diagnostic_evidence_ref", "patient_fall_event_id", "physical_onset_ns",
}


def verify_cloud(cloud):
    """字段、偏移和长度均一致时，额外检查无有效量测的列与结构空隙。"""
    fields = tuple((f.name, f.offset, f.datatype) for f in cloud.fields)
    if (fields != FIELDS or any(f.count != 1 for f in cloud.fields) or cloud.point_step != 32
            or cloud.height != 1 or cloud.width <= 0 or cloud.row_step != cloud.width * 32
            or len(cloud.data) != cloud.row_step or cloud.is_bigendian):
        raise ValueError("激光消息超出已核对的九字段布局")
    buf = np.frombuffer(cloud.data, dtype=np.uint8).reshape(-1, 32)
    if buf[:, 20:22].any() or buf[:, 23:28].any():
        raise ValueError("未启用的反射率、环境列或结构填充字节包含额外数据")


def inspect_message(topic, message):
    """拒绝附带角色名的参考系、任意字符串标识、额外图像通道及逐点标签。"""
    if topic not in TOPICS:
        raise ValueError("出现未授权话题")
    if topic == CLOCK:
        return
    payload = message
    if topic == SCAN:
        session = UUID(message.session_id)
        if (str(session) != message.session_id or session.version != 4 or message.sensor_id != COMPLETE_SCAN_SENSOR_ID
                or message.config_id != COMPLETE_SCAN_CONFIG_ID):
            raise ValueError("完整扫描标识不是原生传感器配置")
        payload = message.cloud
    frame = "go2_camera_optical" if topic in (RGB, INFO, DEPTH) else "go2_imu"
    if payload.header.frame_id != frame:
        raise ValueError("传感器参考系含未知标识")
    if topic in (LIDAR, SCAN):
        verify_cloud(payload)
    elif topic in (RGB, DEPTH):
        name, width = ("rgb8", 3) if topic == RGB else ("32FC1", 4)
        if (payload.encoding != name or payload.step != payload.width * width
                or len(payload.data) != payload.step * payload.height or payload.is_bigendian):
            raise ValueError("相机消息含额外通道或未注册编码")
    elif topic == INFO:
        if payload.distortion_model != "plumb_bob" or list(payload.d) != [0.] * 5:
            raise ValueError("相机标定含未注册畸变数据")
    elif topic == IMU:
        q = payload.orientation
        if ((q.x, q.y, q.z, q.w) != (0., 0., 0., 1.) or list(payload.orientation_covariance) != [-1.] + [0.] * 8
                or any(payload.angular_velocity_covariance) or any(payload.linear_acceleration_covariance)):
            raise ValueError("惯导消息附带不可用的姿态或额外协方差内容")


def verify_scan_session(message, previous):
    """录包必须来自同一次完整扫描会话，逐帧对照原生扫描序号、区间与嵌套点云头。"""
    stamp = message_stamp_ns(message.cloud)
    end = stamp + COMPLETE_SCAN_PERIOD_NS
    if (message.contract_version != 1 or not message.scan_complete or not message.accumulate_outputs
            or message.source_start_ns != stamp or message.source_end_ns != end
            or message.coordinate_frame_start_ns != stamp + COMPLETE_SCAN_COORD_FRAME_START_PHASE_NS
            or message.coordinate_frame_end_ns != end):
        raise ValueError("完整扫描证书与点云曝光区间不符")
    if previous is None:
        if message.sequence != 1:
            raise ValueError("完整扫描会话缺少首帧")
    elif (previous["session_id"] != message.session_id or previous["sequence"]+1 != message.sequence
          or previous["source_end_ns"] != stamp or previous["native_frame_id"] >= message.native_frame_id):
        raise ValueError("完整扫描会话、序号或时间不连续")
    return dict(session_id=message.session_id, sequence=message.sequence,
                native_frame_id=message.native_frame_id, source_end_ns=end)


def _wire(run, audit):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    from .observer_audit import ObserverAudit

    bag = run / "sensors"
    expected = audit["stamps"]
    if (not audit["complete"] or set(expected) != set(TOPICS) or not all(v["exact"] for v in expected.values())
            or audit["unexpected_topics"] or audit["payload_errors"]):
        raise ValueError("本场次没有通过七路源时戳和内容核对")
    files = mcap_inventory(bag)
    if not files or files != audit["files"]:
        raise ValueError("本次读取的 MCAP 与采集封存清单不符")
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    channels = reader.get_all_topics_and_types()
    if len(channels) != len(TOPICS) or {t.name: t.type for t in channels} != TOPICS:
        raise ValueError("话题清单或消息类型不符")
    types = {name: get_message(kind) for name, kind in TOPICS.items()}
    counts, photos = Counter(), {}
    observer = ObserverAudit(run, _rgb)
    point_count = 0
    session = None
    while reader.has_next():
        name, data, _ = reader.read_next()
        msg = deserialize_message(data, types[name])
        inspect_message(name, msg)
        if name == RGB:
            stamp = message_stamp_ns(msg)
            photos[stamp] = sha256(msg.data).hexdigest()
            observer.check_rgb(stamp, msg)
        elif name == LIDAR:
            point_count += msg.width
        elif name == SCAN:
            session = verify_scan_session(msg, session)
        counts[name] += 1
    if any(counts[k] != v["received"] for k, v in expected.items()) or len(photos) != counts[RGB]:
        raise ValueError("消息数量与封存记录不符，或出现重复相机时戳")
    return dict(topics=counts, point_fields=[f[0] for f in FIELDS], points=point_count,
                files=files, scan_session=session, egoview=observer.finish()), photos


def keywords(director):
    """从本次实际绑定的模型与角色取词，兼查路径、类别标签和剧本标识。"""
    tokens = {"social_startle_penalty", "person_fall", "third_party_pickup", "box_drop", "person_down",
              "blind_cut_in", "blind_route_crossing", "taking_bag",
              "/residents/", "/livebodies/", "/private/", "/dynanav/truth/", "critical_medical",
              "actionable_removal", "actionable_hazard", "hard_negative_benign", "social_interaction",
              "living_patrol_full_loop", "gauntlet_crowd_reactivity", "calm_bustling_negative_control"}
    for actor in director["actors"]:
        tokens.update([actor["model"].lower(), actor["role"].lower(), actor["description"].lower()])
    return tuple(sorted(tokens))


def check_public(value, forbidden, pose_source="livo_post_vio"):
    if isinstance(value, dict):
        # 日常事件的 kind 可能只是 chat 或 greet，角色编号也只是整数。按导演行的结构识别。
        names = {k.lower() for k in value}
        if {"kind", "sim_time_s"} <= names and names & {"index", "xyz_m"}:
            raise ValueError("交互记录包含导演事件")
        for key, child in value.items():
            name = key.lower()
            if (name in SENSITIVE or name.startswith(("npc_", "actor_", "stimulus_", "truth_"))
                    or any(token in name for token in forbidden)):
                raise ValueError("交互记录出现私有字段")
            if name in ("pose_included", "ground_truth_included", "ground_truth_used") and child is not False:
                raise ValueError("图像索引或规划器宣布包含特权状态")
            if name == "no_gt_pose_used" and child is not True:
                raise ValueError("原生邮箱使用了真值位姿")
            if name == "pose_source" and (child != pose_source or pose_source not in POSE_SOURCES):
                raise ValueError("运动邮箱位姿来自未授权来源")
            check_public(child, forbidden, pose_source)
    elif isinstance(value, list):
        for item in value:
            check_public(item, forbidden, pose_source)
    elif isinstance(value, str):
        text = value.lower().replace("\\", "/")
        if (any(token in text for token in forbidden) or text in {"simulation_truth", "world_gt", "oracle"}
                or re.search(r"""(?:^|[\s="'/])private(?:/|$)""", text)
                or re.search(r"(?<![A-Za-z0-9])A[0-9]{3}(?![A-Za-z0-9])", value)):
            raise ValueError("公开记录含私有场景、角色或事件标识")
        # 规划器有以字符串承载的结构化来源，嵌套的完整对象也要接受同样的字段核对。
        if value.lstrip().startswith(("{", "[")):
            try:
                nested = json.loads(value, object_pairs_hook=unique_fields)
            except json.JSONDecodeError:
                return
            check_public(nested, forbidden, pose_source)


def _mail_rows(path):
    """同名字段可能被后一项覆盖，所有实际交付的字节都应接受审计。"""
    if path.suffix == ".jsonl":
        yield from source_rows(path, object_pairs_hook=unique_fields)
    else:
        yield json.loads(path.read_bytes(), object_pairs_hook=unique_fields)


def _map(file, forbidden, pose_source="livo_post_vio", *, capture=None):
    with np.load(file, allow_pickle=False) as log:
        if len(log.files) != len(MEASURED) or set(log.files) != MEASURED:
            raise ValueError("规划器地图存在未授权数组")
        origin = json.loads(str(log["provenance_json"]), object_pairs_hook=unique_fields)
        check_public(origin, forbidden, pose_source)
        if (origin.get("pose_source") != pose_source or origin.get("cloud_topic") != LIO_CLOUD
                or origin.get("pose_topic") != LIO_ODOMETRY):
            raise ValueError("规划器地图不是原生测量来源")
        expected = dict(map_frame=POSE_SOURCES[pose_source][0], child_frame="go2_imu",
                        pairing="exact_integer_nanoseconds",
                        transform="backend_rigid_correction" if pose_source == "backend_corrected" else "none_already_world")
        if capture is not None:
            expected["run_id"] = capture.name
        if any(origin.get(k) != v for k, v in expected.items() if capture is not None or k in origin):
            raise ValueError("实测地图坐标系、配对方式或会话不一致")
        for k, columns, stamps in (("points_xyz_m", 3, "point_source_stamp_ns"),
                                  ("trajectory_body_xyz_m", 3, None), ("lio_pose_xyz_xyzw", 7, "lio_pose_stamp_ns")):
            array = log[k]
            if array.ndim != 2 or array.shape[1] != columns or array.dtype.kind != "f" or not np.isfinite(array).all():
                raise ValueError("规划器地图存在额外列或非测量字段")
            if stamps and (log[stamps].shape != (len(array),) or log[stamps].dtype != np.int64):
                raise ValueError("规划器地图时间轴与观测行不一致")
        stamps = log["lio_pose_stamp_ns"]
        if (not len(stamps) or stamps[0] < 0 or np.any(np.diff(stamps) <= 0)
                or not np.isin(log["point_source_stamp_ns"], stamps).all()):
            raise ValueError("实测点没有对应的同戳雷惯估计或位姿时序异常")
        if capture is not None and origin.get("source_interval_ns") != [int(stamps[0]), int(stamps[-1])]:
            raise ValueError("实测地图时间范围与封存来源不符")


def _rgb(file, digest):
    blob = file.read_bytes()
    if not blob.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("静帧不属于 PNG")
    offset = 8
    while offset + 12 <= len(blob):
        length, tag = struct.unpack_from(">I4s", blob, offset)
        if tag not in (b"IHDR", b"IDAT", b"IEND"):
            raise ValueError("静帧含额外的文本或元数据块")
        offset += 12 + length
        if tag == b"IEND":
            break
    if offset != len(blob):
        raise ValueError("静帧附带尾部数据或分块不完整")
    from PIL import Image
    with Image.open(file) as image:
        if image.mode != "RGB" or sha256(image.tobytes()).hexdigest() != digest:
            raise ValueError("交互图像与同戳 MCAP 原始像素不一致")


def _frames(directory, photos, forbidden):
    verified = set()
    for row in _mail_rows(directory / "index.jsonl"):
        check_public(row, forbidden)
        if (set(row) != IMAGE_FIELDS or row["stamp_s"] != row["source_time_s"]
                or row["image"] != "rgb_from_this_simulation" or row["image_frame_is_a_timestamp"] is not True):
            raise ValueError("静帧索引夹带附加字段或时间不一致")
        stamp = round(row["source_time_s"] * 10**9)
        name = f"rgb_{row['frame']:06d}.png"
        path = directory / name
        if stamp not in photos or name in verified or Path(row["path"]).resolve() != path:
            raise ValueError("静帧索引跨场次、重复或没有相同曝光")
        _rgb(path, photos[stamp])
        verified.add(name)
    if not verified or verified | {"index.jsonl"} != {p.name for p in directory.iterdir()}:
        raise ValueError("存在未索引的交互图像或额外文件")
    return len(verified)


def _scan_evidence(path, name, forbidden, pose_source="livo_post_vio"):
    """按原生规划器的序号和固定文件名核查诊断。禁止放行整个目录或任意日志。"""
    if re.fullmatch(r"scan_voxel_[0-9]+/(summary|first_[0-7]|last_rejection)\.json", name):
        check_public(next(_mail_rows(path)), forbidden, pose_source)
    elif re.fullmatch(r"scan_parameters_[0-9]+\.yaml", name):
        import yaml

        class MailLoader(yaml.SafeLoader):
            def construct_mapping(self, node, deep=False):
                return unique_fields(self.construct_pairs(node, deep=deep))

        config = yaml.load(path.read_text(encoding="utf-8"), Loader=MailLoader)
        check_public(config, forbidden, pose_source)
        params = config["/**"]["ros__parameters"]
        seq = int(path.stem.rsplit("_", 1)[1])
        if (params["fsm.reference_epoch"] != seq or params.get("fsm.reference_run_id") != path.parent.parent.name
                or params["grid_map.frame_id"] != POSE_SOURCES[pose_source][0]
                or Path(params["diagnostics.voxel_trace_path"]) != path.with_name(f"scan_voxel_{seq}")):
            raise ValueError("局部规划器诊断目录或观测参考系与本次请求不符")
    elif re.fullmatch(r"scan_[0-9]+\.log", name):
        contents = path.read_text(encoding="utf-8")
        check_public(contents, forbidden, pose_source)
        if re.search(r"(?i)\b(?:npc|actor|truth|stimulus|ground_truth|bbox)(?:_\w+)?\b", contents):
            raise ValueError("规划器日志出现未授权字段")
    else:
        raise ValueError("未知的交互文件，需先核对契约 " + name)


# 观测、动作和回执由原生邮箱生成。额外的纯数字根姿态也能泄漏场景，不能只靠敏感词。
_CONTROL_FIELDS = {
    "observation": """protocol_version run_id pose_source no_gt_pose_used source_ns pose frame_id child_frame_id
        distinct_measurement written_wall_s sim_s current_sim_s now_wall_s odom_stamp_s status phase stage
        terminal_reason reason failure controller active_waypoint waypoints speed command yaw_action maneuver_action
        sim_age_s raw_sim_age_s wall_age_s odometry_future_tolerance_s aligned_position_xyz_m aligned_yaw_rad
        pose_window_speed_mps rotation_space target_yaw_rad planner_reference local_path_progress_m""",
    "pose": """source map_frame sensor_frame stamp_s stamp_ns position_xyz_m yaw_rad fresh sim_age_s wall_age_s alignment""",
    "active_waypoint": "seq goal_xyz_m action_epoch reverse",
    "waypoints": """active_seq active_action active_goal_xyz_m queued phase completed_goals failed_goals
        last_failure failure terminal_reason last_result current_epoch active_action_epoch action_epoch distance_to_goal_m""",
    "speed": "pose_window_mps command_ceiling_mps",
    "command": "last_request bounds source",
    "bounds": "forward_mps lateral_mps yaw_rate_rps maneuver_yaw_rate_rps route_yaw_rate_rps",
    "yaw_action": "seq target_yaw_rad parameters expires_wall_s completion action_epoch",
    "maneuver_action": "seq command duration_s start_sim_s expires_wall_s action_epoch",
    "parameters": "target_yaw_rad delta_yaw_rad frame_id yaw_rate_rps",
    "completion": """yaw_completion_mode yaw_control_tolerance_rad yaw_completion_tolerance_rad yaw_tolerance_rad
        yaw_settle_rate_radps yaw_dwell_sim_s yaw_rate_rps yaw_kp yaw_kd yaw_ki yaw_integral_band_rad
        yaw_max_accel_rps2 yaw_eval_max_gap_sim_s imu_max_sim_age_s imu_max_wall_age_s imu_future_tolerance_s
        max_sim_age_s max_wall_age_s""",
    "request": """version run_id action seq action_epoch preempt reverse pose_source created_wall_s ttl_s
        map_frame_note goal_xyz_m delta_yaw_rad target_yaw_rad frame_id yaw_rate_rps body_forward_mps
        body_lateral_mps duration_s delivery""",
    "receipt": """protocol_version run_id event seq action_epoch action goal_xyz_m reverse pose_source frame_id
        child_frame_id reason command run_continues position_xyz_m current_sim_s odom_stamp_s ttl_s failed_seq
        cancelled_by_seq cancelled_by_epoch preempted_by_seq preempted_by_epoch preempted_action_epoch
        body_forward_mps body_lateral_mps yaw_rate_rps requested_command duration_s elapsed_sim_s start_position_xyz_m
        parameters completion rotation_space actual_yaw_rad achieved_yaw_rad target_yaw_rad yaw_error_rad
        completion_mode tolerance_rad completion_tolerance_rad control_tolerance_rad control_band_met completion_band_met
        start_sim_s last_sim_s valid_sim_s distinct_since_start first_distinct_stamp_s last_distinct_stamp_s
        first_gyro_stamp_s last_gyro_stamp_s yaw_rad measured_yaw_rate_rps yaw_rate_frame imu_source_stamp_s
        imu_source_age_s imu_wall_age_s imu_frame pose_source_stamp_s pose_sim_age_s pose_wall_age_s pre_release_wz
        settle_rate_radps dwell_target_sim_s eval_max_gap_sim_s completion_sim_s completion_wall_s
        last_correction_wz released_wz""",
    "planner_reference": "revision source_stamp_s samples provenance provenance_record",
    "provenance_record": "file offset_bytes length_bytes sha256",
    "provenance": "local_planner global_planner",
    # 依据 SCAN 的实际转身查询回执，包含首次阻挡及其来自实测地图的来源链。
    "rotation_space": """version run_id seq query_id target_yaw_rad frame_id child_frame_id status reason sample_id
        received_wall_s native_identity body_stamp_ns position_xyz_m yaw_rad occupancy checked_arc
        first_blocking_yaw_rad blocking_part source query""",
    "native_identity": "pid startup_nonce",
    "checked_arc": "start_yaw_rad target_yaw_rad delta_yaw_rad queries",
    "rotation_source": """body_stamp_ns body_frame_id body_child_frame_id body_quaternion_xyzw cloud_stamp_ns
        cloud_frame_id sensor_pose_stamp_ns sensor_frame_id sensor_child_frame_id sensor_pose_xyz_m
        sensor_quaternion_xyzw fusion_ray_position_xyz_m fusion_ray_quaternion_xyzw fusion_sim_s map_revision""",
    "query": """position_xyz_m global_index front_result rear_evaluated rear_result buffer_accessed
        map_min map_max resolution address raw_logodds inflate_count""",
}
_CONTROL_KEYS = {k: frozenset(fields.split()) for k, fields in _CONTROL_FIELDS.items()}
_TRIPLES = {"goal_xyz_m", "active_goal_xyz_m", "position_xyz_m", "aligned_position_xyz_m", "last_request",
            "requested_command", "start_position_xyz_m", "global_index", "map_min", "map_max",
            "sensor_pose_xyz_m", "fusion_ray_position_xyz_m"}
_QUATERNIONS = {"body_quaternion_xyzw", "sensor_quaternion_xyzw", "fusion_ray_quaternion_xyzw"}


def _control_shape(row, schema):
    """核对实际出现的字段。兼容停车空位姿、无动作帧和既有精简观测。"""
    if not isinstance(row, dict) or row.keys() - _CONTROL_KEYS[schema]:
        raise ValueError("公开观测、动作或回执出现未授权字段")
    for key, value in row.items():
        if value is None:
            continue
        if key in _TRIPLES or key in _QUATERNIONS or key == "command" and schema != "observation":
            if (not isinstance(value, list) or len(value) != (4 if key in _QUATERNIONS else 3)
                    or any(type(x) not in (int, float) or not np.isfinite(x) for x in value)):
                raise ValueError("原生运动向量长度不符或出现非有限值")
        elif key in ("last_result", "last_failure"):
            _control_shape(value, "receipt")
        elif key == "source" and schema == "rotation_space":
            _control_shape(value, "rotation_source")
        elif key in _CONTROL_KEYS:
            _control_shape(value, key)
        elif isinstance(value, (dict, list)) or isinstance(value, str) and value.lstrip().startswith(("{", "[")):
            raise ValueError("原生标量字段不能附带额外结构")


def verify_mail_source(name, row, capture, pose_source):
    """核对保存下来的最终消息。原生停车帧可没有位姿，但不得把无时戳的坐标标成新鲜。"""
    frame, topic = POSE_SOURCES[pose_source]
    if not isinstance(row, dict):
        raise ValueError("交互记录没有结构化来源")
    if name == "observation.json":
        _control_shape(row, "observation")
    elif name == "receipts.jsonl":
        _control_shape(row, "receipt")
    elif name == "planner_yaw_space.json":
        _control_shape(row, "rotation_space")
    elif name == "request.json" or name.startswith("waypoint-inbox/"):
        _control_shape(row, "request")
    if name == "heartbeat.json":
        if (set(row) != {"wall_s", "run_id", "client"} or row["run_id"] != capture.name
                or row["client"] != "dsh-explore-waypoint-client" or type(row["wall_s"]) not in (float, int)
                or not np.isfinite(row["wall_s"])):
            raise ValueError("心跳包含额外内容或场次不符")
    if name == "operator-state.json":
        if (set(row) != {"last_sequence", "last_action", "submitted_wall_s"} or type(row["last_sequence"]) is not int
                or row["last_action"] not in ("goto", "waypoint", "cancel", "stop", "yaw", "maneuver")
                or type(row["submitted_wall_s"]) not in (float, int) or not np.isfinite(row["submitted_wall_s"])):
            raise ValueError("操作序号记录包含未授权内容")
    if name == "observation.json":
        pose = row.get("pose")
        if (not isinstance(pose, dict) or row.get("no_gt_pose_used") is not True or row.get("pose_source") != pose_source
                or pose.get("source") != pose_source or pose.get("map_frame") != frame
                or pose.get("sensor_frame") != "go2_imu"):
            raise ValueError("原生观测与冻结估计来源、坐标系或隔离声明不符")
        stamp = pose.get("stamp_ns")
        if stamp is None:
            if (pose.get("fresh") is not False or pose.get("position_xyz_m") is not None or pose.get("yaw_rad") is not None
                    or row.get("source_ns") is not None or row.get("odom_stamp_s") is not None or pose.get("stamp_s") is not None):
                raise ValueError("未取得估计的终止帧夹带位姿或来源时戳")
        else:
            if type(stamp) is not int or stamp < 0 or type(row.get("source_ns")) is not int or row["source_ns"] != stamp:
                raise ValueError("位姿时戳与原始观测不符")
            for seconds in (row.get("odom_stamp_s"), pose.get("stamp_s")):
                if type(seconds) not in (int, float) or not np.isfinite(seconds) or round(seconds*1e9) != stamp:
                    raise ValueError("原生观测的秒数与纳秒时戳不符")
    if name == "planner_worker_parameters.json":
        speed = row.get("body_velocity", {})
        if (not isinstance(speed, dict) or row.get("pose_source") != pose_source or row.get("vio_topic") != topic
                or row.get("raw_vio_topic") != (POST_VIO if pose_source == "backend_corrected" else None)
                or row.get("cloud_topic") != LIO_CLOUD or row.get("lio_topic") != LIO_ODOMETRY
                or speed.get("input_topic") != topic or speed.get("raw_odometry_twist_used") is not False):
            raise ValueError("规划器速度、控制或点云测量来源不匹配")
    measured = ("planner_request.json", "planner_yaw_query.json", "planner_path.json", "planner_provenance.jsonl")
    framed = (*measured, "observation.json", "planner_global_route.json", "planner_yaw_space.json")
    if name in measured and row.get("pose_source") != pose_source:
        raise ValueError("规划请求未声明本场估计来源")
    if name in framed and (row.get("frame_id") != frame or row.get("child_frame_id") != "go2_imu"):
        raise ValueError("规划请求与估计坐标系不符")
    if name in (*framed, "request.json", "receipts.jsonl") or name.startswith("waypoint-inbox/"):
        if row.get("run_id") != capture.name:
            raise ValueError("交互记录的场次标识不符")
    if name == "planner_global_route.json":
        from embodied_navigation.planning.exploration.waypoint_candidates import run_binding

        _, binding = run_binding(capture)
        if any(row.get(k) != value for k, value in binding.items()):
            raise ValueError("路线不属于当前采集目录")


def mail_inventory(capture):
    """封包和验收分别盘点所有公开文件，发现补写、删改、换包或整条通道替换。"""
    if capture.resolve() != capture:
        raise ValueError("公开输入根目录被重定向")
    mail, absent = {}, []
    for channel in PUBLIC:
        directory = capture / channel
        if directory.is_symlink():
            raise ValueError("公开目录重定向到未知位置")
        if not directory.exists():
            absent.append(channel)
            continue
        if not directory.is_dir():
            raise ValueError("公开通道不是目录")
        for path in sorted(directory.rglob("*")):
            rel = path.relative_to(capture)
            if path.is_symlink():
                raise ValueError("公开目录含链接 " + str(rel))
            if path.is_dir() and re.fullmatch(r"interactive/(?:waypoint-inbox|scan_voxel_[0-9]+)", str(rel)):
                continue
            if not path.is_file():
                raise ValueError("公开目录含未登记的子目录或设备 " + str(rel))
            mail[str(rel)] = sha256_file(path)
    return mail, absent


def require_channels(mail, absent):
    if "interactive/observation.json" not in mail or "interactive_frames" in absent:
        raise ValueError("缺少原生观测或交互静帧")


def inspect_mail(capture, photos, director, pose_source="livo_post_vio"):
    """只读当前封存场次的公开目录。没有生成的通道必须在结果中单列。"""
    forbidden = keywords(director)
    if pose_source not in POSE_SOURCES:
        raise ValueError("未登记的估计位姿来源")
    mail, absent = mail_inventory(capture)
    for rel in mail:
        channel, name = rel.split("/", 1)
        if channel != "interactive":
            continue
        path = capture / rel
        if name == "planner_measured_map.npz":
            _map(path, forbidden, pose_source, capture=capture)
        elif name == ".operator-state.lock" and path.stat().st_size == 0:
            continue
        elif name in MAIL or re.fullmatch(r"waypoint-inbox/[0-9]+\.json", name):
            for row in _mail_rows(path):
                check_public(row, forbidden, pose_source)
                verify_mail_source(name, row, capture, pose_source)
        else:
            _scan_evidence(path, name, forbidden, pose_source)
    images = {channel: _frames(capture / channel, photos, forbidden) for channel in PUBLIC
              if channel != "interactive" and channel not in absent}
    require_channels(mail, absent)
    if (mail, absent) != mail_inventory(capture):
        raise ValueError("核验期间公开输入发生变化")
    return dict(mail_files=mail, absent=absent, verified_images=images)


def audit_boundary(run: Path):
    """只处理启动器封存的本地采集。检查可见文件和记录消息，不能证实未录制的其它网络流。"""
    root = data_root()
    check_volume(root, 16 * 1024**2)
    run = run.resolve()
    run.relative_to(root / "runs/street-game-simulation")
    private = run / "private"
    capture = run / "native/capture"
    if private.resolve() != private or capture.resolve() != capture:
        raise ValueError("运行目录发生重定向")
    meta = load_json(run / "manifest.json")
    if meta["status"] != "recorded" or meta.get("director") != "private/plan.json":
        raise ValueError("仅核对已封存的在线居民场次")
    experiment = load_json(capture / "experiment.json")
    pose_source = meta.get("pose_source", "livo_post_vio")
    if (pose_source not in POSE_SOURCES or experiment.get("slam_pose_source") != pose_source
            or experiment.get("odometry_topic") != POSE_SOURCES[pose_source][1]
            or experiment.get("navigation_pose_source") != "measured_" + pose_source
            or experiment.get("interactive_mailbox") != str(capture / "interactive")
            or experiment.get("record_simulation_truth") or experiment.get("point_cloud_source") != "rtx_lidar"
            or experiment.get("rtx_camera_depth") is not True):
        raise ValueError("本场次不是隔离真值的原生传感器运行")
    result = load_json(capture / "result.json")
    if (result["ground_truth_navigation"] is not False or experiment.get("imu_orientation_available") is not False
            or set(result["published"]) != {"imu", "rgb", "cloud", "rtx_lidar", "rtx_complete_scan"}):
        raise ValueError("原生导航或发布收据出现未授权数据源")
    out = private / datetime.now(timezone.utc).strftime("boundary-%Y%m%dT%H%M%S.%fZ")
    out.mkdir(mode=0o700)
    receipt = dict(status="incomplete", source_commit=meta["commit"], branch=git("branch", "--show-current"),
                   commit=git("rev-parse", "HEAD"), changes=git("status", "--porcelain", "-uall"),
                   scope="仅覆盖七路封存消息及最终保留的公开文件，未记录的瞬时数据不在核验范围",
                   source_bag=run.name + "/sensors", calibration=meta["calibration"], backup=None,
                   ground_truth="private/director.json 仅用于比对隔离词典",
                   frames="点云和惯导为 go2_imu，彩深为 go2_camera_optical",
                   clock="原始消息头时戳，交互静帧与同帧彩色流逐像素比较",
                   report="experiments/street-game-simulation/LIVING.md",
                   reproduce=["python3", "-B", "scripts/audit_living_boundary.py", str(run)],
                   inputs={k: sha256_file(run / k) for k in ("manifest.json", "audit.json", "private/director.json",
                           "private/plan.json", "native/capture/experiment.json", "native/capture/result.json")})
    path = out / "manifest.json"
    atomic_write_json(path, receipt, ensure_ascii=False)
    try:
        wire, photos = _wire(run, load_json(run / "audit.json"))
        evidence = inspect_mail(capture, photos, load_json(private / "director.json"), pose_source)
        receipt["pose_source"] = pose_source
        receipt.update(status="verified", **wire, **evidence)
    except Exception as error:
        receipt.update(status="failed", error=str(error))
        raise
    finally:
        atomic_write_json(path, receipt, ensure_ascii=False, indent=2, allow_nan=False)
    return path, receipt
