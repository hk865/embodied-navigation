"""原生前端的启动前检查、隔离命名空间收据和相机参数服务核验。"""

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def preflight(argv, select_transport):
    """只核查依赖、标定、话题和可用特性，不启动节点。"""
    import yaml

    runner, core, parameters, camera, dependencies = map(Path, argv[1:6])
    override = Path(argv[6]) if argv[6] else None
    mode = argv[7]
    capture_result = Path(argv[8]) if argv[8] else None
    blackboard = Path(argv[9])
    observer_namespace = argv[10]
    lidar_input_topic = argv[11]
    transport = select_transport(mode, argv[13], os.environ, Path(argv[12]).parent, Path.cwd(), lidar_topic=lidar_input_topic)
    transport["policy_source"] = argv[14]
    sensor_parameters = Path(argv[15]) if argv[15] else None
    sensor_values = (
        yaml.safe_load(sensor_parameters.read_text())["/**"]["ros__parameters"]
        if sensor_parameters is not None else {}
    )
    base_parameters = yaml.safe_load(parameters.read_text())["/**"]["ros__parameters"]
    post_vio_enabled = base_parameters.get("publish", {}).get("post_vio_odometry_en", False)
    if type(post_vio_enabled) is not bool or post_vio_enabled != (mode == "livo"):
        raise SystemExit("Observer mode and explicit post-VIO output configuration disagree")
    calibration = None
    calibration_parameters = {}
    if mode == "livo":
        installation = json.loads(capture_result.read_text())["sensor_installation"]
        rotation = installation["camera_optical_R_from_IMU"]
        translation = installation["camera_optical_translation_from_IMU"]
        intrinsics = installation["camera_intrinsics"]
        camera_mount = installation["camera_translation_in_base"]
        imu_mount = installation["imu_translation_in_base"]
        def finite_vector(value, length):
            return (isinstance(value, list) and len(value) == length
                    and all(type(x) in (int, float) and math.isfinite(x) for x in value))
        if (not isinstance(rotation, list) or len(rotation) != 3
                or not all(finite_vector(row, 3) for row in rotation)
                or not finite_vector(translation, 3) or not finite_vector(intrinsics, 4)
                or not finite_vector(camera_mount, 3) or not finite_vector(imu_mount, 3)
                or min(intrinsics[:2]) <= 0):
            raise SystemExit("Invalid capture sensor_installation camera calibration")
        import numpy as np
        R = np.array(rotation, dtype=float)
        if (not np.allclose(R.T @ R, np.eye(3), atol=1e-7, rtol=0)
                or not np.isclose(np.linalg.det(R), 1, atol=1e-7, rtol=0)
                or not np.allclose(translation, R @ (np.array(imu_mount) - camera_mount), atol=1e-7, rtol=0)):
            raise SystemExit("Capture camera transform is not rigid or disagrees with recorded mounts")
        camera_parameters = yaml.safe_load(camera.read_text())["/**"]["ros__parameters"]
        calibration_parameters = dict(camera_parameters)
        calibration_parameters.update(cam_fx=float(intrinsics[0]), cam_fy=float(intrinsics[1]), cam_cx=float(intrinsics[2]), cam_cy=float(intrinsics[3]))
        calibration_parameters["extrin_calib"] = {"Rcl": R.reshape(-1).tolist(), "Pcl": [float(x) for x in translation]}
        calibration = {"source": str(capture_result),
                       "source_sha256": hashlib.sha256(capture_result.read_bytes()).hexdigest(),
                       "selected_fields": {key: installation[key] for key in ("camera_optical_R_from_IMU", "camera_optical_translation_from_IMU", "camera_intrinsics", "camera_translation_in_base", "imu_translation_in_base")},
                       "convention": "p_camera_optical = Rcl * p_go2_imu + Pcl; cloud is already go2_imu",
                       "parameters": calibration_parameters}
    override_conflicts = []
    watermark_requested = False
    handoff_requested = sensor_values.get("common", {}).get("same_pair_vio_handoff", False)
    if override is not None:
        document = yaml.safe_load(override.read_text())
        fixed = {"common.img_en": int(mode == "livo"), "common.allow_lio_only": mode == "lio",
                 "common.lidar_en": 1, "common.use_gps": False,
                 "common.lid_topic": "/dynanav/lidar_static",
                 "common.imu_topic": "/dynanav/imu", "use_sim_time": True,
                 "publish.post_vio_odometry_en": post_vio_enabled}
        if mode == "livo":
            fixed["common.img_topic"] = "/dynanav/camera"
            fixed.update({key: value for key, value in calibration_parameters.items() if key != "extrin_calib"})
            fixed.update({"extrin_calib." + key: value for key, value in calibration_parameters["extrin_calib"].items()})

        def flatten(values, prefix=""):
            for name, value in values.items():
                key = prefix + str(name)
                if isinstance(value, dict):
                    yield from flatten(value, key + ".")
                else:
                    yield key, value

        def parameter_blocks(values):
            if isinstance(values, dict):
                for name, value in values.items():
                    if name == "ros__parameters" and isinstance(value, dict):
                        yield value
                    else:
                        yield from parameter_blocks(value)

        # 估计参数允许覆盖，物理传感器输入和外参不能切回深度派生云或重复变换。
        fixed.update(dict(flatten(sensor_values)))
        # 调度方式可单独对照，不能连带更改时钟、惯导覆盖或队列容量。
        fixed.pop("common.same_pair_vio_handoff", None)
        blocks = list(parameter_blocks(document))
        if not blocks:
            raise SystemExit("Override requires a ROS ros__parameters mapping")
        for block in blocks:
            for name, value in flatten(block):
                if name == "common.complete_scan_watermark":
                    if type(value) is not bool:
                        raise SystemExit("common.complete_scan_watermark must be a boolean")
                    watermark_requested = value
                if name == "common.same_pair_vio_handoff":
                    if type(value) is not bool:
                        raise SystemExit("common.same_pair_vio_handoff must be a boolean")
                    handoff_requested = value
            override_conflicts.extend(name for name, value in flatten(block)
                                      if name in fixed and value != fixed[name])
    missing = [str(path) for path in (runner, core, parameters, camera) if not path.is_file()]
    if mode == "livo" and (not blackboard.is_file() or not os.access(blackboard, os.X_OK)):
        missing.append(str(blackboard) + " (camera parameter server missing/not executable)")
    if runner.is_file() and not os.access(runner, os.X_OK):
        missing.append(str(runner) + " (not executable)")
    unresolved = {}
    for path in (runner, core):
        if path.is_file():
            result = subprocess.run(["ldd", str(path)], text=True, capture_output=True)
            failures = [line.strip() for line in result.stdout.splitlines() if "not found" in line]
            if result.returncode:
                failures.append(result.stderr.strip() or "ldd failed")
            if failures:
                unresolved[str(path)] = failures
    core_bytes = core.read_bytes() if core.is_file() else b""
    capability_marker = b"common.allow_lio_only" in core_bytes
    post_vio_capability = b"publish.post_vio_odometry_en" in core_bytes
    ouster_capability = b"common.allow_ouster_lidar" in core_bytes
    capability_errors = []
    if sensor_parameters is not None and not ouster_capability:
        capability_errors.append(
            "Selected native core does not support common.allow_ouster_lidar required "
            "for /dynanav/lidar_rtx. Pass --binary-prefix BUILD_ROOT for an Ouster-capable "
            "build (the directory containing install/ros, not install/ros itself). "
            "The selected prefix has not been changed."
        )
    if watermark_requested and (sensor_parameters is None or mode != "livo" or not handoff_requested):
        capability_errors.append("Complete scan watermark requires explicit RTX LIVO with same-pair handoff")
    requested_rtx_features = ["common.complete_scan_watermark"] if watermark_requested else []
    if sensor_parameters is not None:
        if handoff_requested:
            requested_rtx_features.append("common.same_pair_vio_handoff")
        requested_rtx_features.extend(
            "common." + name for name in
            ("max_buffered_images", "max_buffered_imu", "max_buffered_prop_imu")
            if sensor_values.get("common", {}).get(name, 0) > 0
        )
    missing_rtx_features = [name for name in requested_rtx_features
                            if name.encode() not in core_bytes]
    if sensor_parameters is not None and ouster_capability and missing_rtx_features:
        capability_errors.append(
            "Selected Ouster core lacks requested RTX handoff/buffer parameters: "
            + ", ".join(missing_rtx_features)
            + ". Pass --binary-prefix BUILD_ROOT for the matching updated build; "
              "a YAML setting alone does not enable missing native code."
        )
    post_vio_contract = ({"pose_source": "livo_post_vio", "state_stage": "post_vio",
                          "twist_available": False, "pose_covariance_available": False,
                          "unavailable_covariance_diagonal": 1e12,
                          "visual_update_on_every_image": False,
                          "publication_scope": "one final pose after an actually processed image; per-image status records whether a visual update was retained"}
                         if post_vio_enabled else None)
    # 按实际订阅名称标明数据来源，区分旋转雷达、原始深度、学习过滤和真值。
    lidar_input_scope = {
        "/lidar_static": "oracle-static input (ground-truth geometry; diagnostics only)",
        "/lidar_perception_filtered": "learned-person filtered temporary LIO candidates; background is not certified static",
        "/lidar_filtered": "raw depth-derived static-scene cloud from the capture; no ground-truth geometry, no learned-person filtering; background is not certified static",
        "/lidar_rtx": "official Ouster OS1 Rev6 32-channel 10 Hz RTX range returns; rotating scan with per-return time, no RGB-D backprojection or ground-truth deskew",
    }.get("/" + lidar_input_topic.rsplit("/", 1)[-1], "unrecognised lidar input topic")
    receipt = {
        "scope": "File/hash/dependency inspection only; no ROS node or estimator executed",
        "mode": mode,
        "observer_transport": transport,
        "observer_namespace": observer_namespace,
        "lidar_input_topic": lidar_input_topic,
        "lidar_input_scope": lidar_input_scope,
        "measurement_source": "RTX LiDAR range sensor; not RGB-D" if sensor_parameters else "RGB-D cloud; not an independent LiDAR sensor",
        "lidar_sensor_parameters": ({"path": str(sensor_parameters),
                                     "sha256": hashlib.sha256(sensor_parameters.read_bytes()).hexdigest(),
                                     "parameters": sensor_values}
                                    if sensor_parameters is not None else None),
        "lidar_point_contract": ({"model": "OS1_REV6_32ch10hz1024res", "lidar_type": 3,
                                  "frame_id": "go2_imu", "scan_line": 32, "scan_hz": 10.0,
                                  "t": "uint32 nanoseconds relative to scan-start header", "ring": "uint8",
                                  "sort": "native non-feature preprocessor sorts by t before scan-end calculation",
                                  "ground_truth_deskew": False,
                                  "capture_render_backend_required": "fabric",
                                  "capture_physics_fabric_required": True,
                                  "mount_updates_verified": False,
                                  "runtime_data_verified": False}
                                 if sensor_parameters is not None else None),
        "tf_output_topic": "/tf" if observer_namespace == "/dynanav/lio_observer" else observer_namespace + "/tf",
        "post_vio_odometry_enabled": post_vio_enabled,
        "post_vio_output_capability_present": post_vio_capability,
        "navigation_pose_topic": observer_namespace + ("/post_vio_odometry" if post_vio_enabled else "/aft_mapped_to_init"),
        "navigation_pose_source": "livo_post_vio" if post_vio_enabled else "lio_estimate",
        "post_vio_status_topic": observer_namespace + "/post_vio_odometry_status" if post_vio_enabled else None,
        "post_vio_output_contract": post_vio_contract,
        "parameter_file": str(parameters),
        "camera_calibration": calibration,
        "camera_blackboard": str(blackboard) if mode == "livo" else None,
        "camera_parameter_service": observer_namespace + "/parameter_blackboard/get_parameters" if mode == "livo" else None,
        "ready": not missing and not unresolved and capability_marker and not override_conflicts
                 and (not post_vio_enabled or post_vio_capability) and not capability_errors,
        "ouster_opt_in_parameter_present": ouster_capability,
        "capability_errors": capability_errors,
        "observer_contract_conflicts": override_conflicts,
        "rtx_handoff_requested": handoff_requested,
        "complete_scan_watermark_requested": watermark_requested,
        "subscribed_lidar_topic": lidar_input_topic + "/complete_scan" if watermark_requested else lidar_input_topic,
        "requested_rtx_features": requested_rtx_features,
        "missing_rtx_features": missing_rtx_features,
        "parameter_override": ({"path": str(override),
                                 "sha256": hashlib.sha256(override.read_bytes()).hexdigest()}
                                if override is not None else None),
        "missing": missing, "unresolved": unresolved,
        "lio_opt_in_parameter_present": capability_marker,
        "runner": str(runner), "core": str(core), "dependency_prefix": str(dependencies),
        "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (runner, core) if p.is_file()},
    }
    print(json.dumps(receipt, indent=2))
    if not receipt["ready"]:
        for error in capability_errors:
            print(error, file=sys.stderr)
        raise SystemExit(2)


def record_launch(argv):
    """保留实际传给启动器的参数序列，包括可选的逻辑核限制。"""
    output, runner, core, parameters, dependencies = map(Path, argv[1:6])
    override = Path(argv[6]) if argv[6] else None
    mode = argv[7]
    preflight = json.loads(argv[8])
    camera = Path(argv[9])
    calibration_file = Path(argv[10]) if argv[10] else None
    receipt = {
        "schema": "dynanav_lio_observer_launch/v1",
        "observer_transport": preflight["observer_transport"],
        "command": argv[11:], "ros_domain_id": os.environ["ROS_DOMAIN_ID"],
        "runner": str(runner), "core": str(core), "dependency_prefix": str(dependencies),
        "runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
        "core_sha256": hashlib.sha256(core.read_bytes()).hexdigest(),
        "parameter_sha256": hashlib.sha256(parameters.read_bytes()).hexdigest(),
        "parameter_override": ({"path": str(override),
                                 "sha256": hashlib.sha256(override.read_bytes()).hexdigest()}
                                if override is not None else None),
        "lidar_input_topic": preflight["lidar_input_topic"],
        "lidar_input_scope": preflight["lidar_input_scope"],
        "complete_scan_watermark_requested": preflight["complete_scan_watermark_requested"],
        "subscribed_lidar_topic": preflight["subscribed_lidar_topic"],
        "sensor_inputs": [preflight["subscribed_lidar_topic"], "/dynanav/imu"] + (["/dynanav/camera"] if mode == "livo" else []),
        "clock_input": "/clock", "ground_truth_input": False,
        "navigation_command_output": False,
        "mode": "explicit_opt_in_ONLY_LIO" if mode == "lio" else "explicit_RGB_assisted_LIVO",
        "camera_used": mode == "livo", "VIO_dynamic_mask_implemented": False,
        "camera_usage_scope": "RGB subscription enabled; actual retained visual EKF updates require diagnostics/snapshot evidence" if mode == "livo" else "Image subscription disabled",
        "visual_update_verified": False,
        "camera_calibration": preflight["camera_calibration"],
        "camera_parameter_service": preflight["camera_parameter_service"],
        "observer_namespace": preflight["observer_namespace"],
        "tf_output_topic": preflight["tf_output_topic"],
        "post_vio_odometry_enabled": preflight["post_vio_odometry_enabled"],
        "post_vio_output_capability_present": preflight["post_vio_output_capability_present"],
        "navigation_pose_topic": preflight["navigation_pose_topic"],
        "navigation_pose_source": preflight["navigation_pose_source"],
        "post_vio_status_topic": preflight["post_vio_status_topic"],
        "post_vio_output_contract": preflight["post_vio_output_contract"],
        "camera_config_sha256": hashlib.sha256(camera.read_bytes()).hexdigest() if mode == "livo" else None,
        "capture_calibration_sha256": hashlib.sha256(calibration_file.read_bytes()).hexdigest() if calibration_file else None,
        "visual_parameters_source": "native defaults explicitly selected as experiment settings; no accuracy acceptance claim" if mode == "livo" else None,
        "measurement_source": preflight["measurement_source"],
        "lidar_sensor_parameters": preflight["lidar_sensor_parameters"],
        "lidar_point_contract": preflight["lidar_point_contract"],
        "ouster_opt_in_parameter_present": preflight["ouster_opt_in_parameter_present"],
        "scope": "Launch receipt, not evidence of estimator initialization or route completion",
    }
    (output / "launch.json").write_text(json.dumps(receipt, indent=2) + "\n")


def verify_camera(argv):
    """实查独占命名空间中服务端已加载的相机参数。"""
    import rclpy
    from rcl_interfaces.srv import GetParameters

    preflight = json.loads(argv[2])
    expected = preflight["camera_calibration"]["parameters"]
    service = preflight["camera_parameter_service"]
    names = ["cam_model", "cam_width", "cam_height", "scale", "cam_fx", "cam_fy", "cam_cx", "cam_cy"]
    rclpy.init(args=[])
    node = rclpy.create_node("dynanav_owned_camera_parameter_check")
    try:
        client = node.create_client(GetParameters, service)
        if not client.wait_for_service(timeout_sec=8.0):
            raise RuntimeError("camera parameter service not ready within 8s: " + service)
        request = GetParameters.Request()
        request.names = names
        future = client.call_async(request)
        rclpy.spin_until_future_complete(node, future, timeout_sec=2.0)
        if not future.done() or future.exception() is not None:
            raise RuntimeError("camera parameter request failed/timed out")
        values = future.result().values
        actual = {}
        for name, value in zip(names, values, strict=True):
            fields = {2: "integer_value", 3: "double_value", 4: "string_value"}
            if value.type not in fields:
                raise RuntimeError("camera parameter has unexpected type: " + name)
            actual[name] = getattr(value, fields[value.type])
            if actual[name] != expected[name]:
                raise RuntimeError("camera parameter value mismatch: " + name)
        Path(argv[1]).write_text(json.dumps({"service": service, "verified_parameters": actual}, indent=2) + "\n")
    finally:
        node.destroy_node()
        rclpy.shutdown()
