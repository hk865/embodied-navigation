"""以显式入口运行 DynaNav 在 Isaac Sim 中的彩色与深度采集。

导入时不启动仿真。experiment.py 通过 runpy 调用本模块，argv 的前两个参数分别是输出目录与场景，
优先读取输出目录的冻结配置。旧探针仍可通过 DYNANAV_EXPERIMENT 提供路径。

采集包中的 receipts 管理日志和失败收据，scene 准备场景与机体，sensors 安装传感器，
ros_interface 管理消息，policy 与 control 负责策略和 50 Hz 控制，physics 执行 5 ms 步进，
frames 和 video 记录 10 Hz 图像、点云与视频。"""

from itertools import count
import json
import os
import pathlib
import signal
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np

from embodied_navigation.simulation.dynanav.capture.control import (
    ControlLoop,
    annotate_policy_receipt,
    create_route_controller,
    resolve_limits,
)
from embodied_navigation.simulation.dynanav.capture.frames import FrameStream
from embodied_navigation.simulation.dynanav.capture.imu_noise import (
    ImuNoiseConfig,
    ImuNoiseInjector,
)
from embodied_navigation.simulation.dynanav.capture.physics import PhysicsStepper
from embodied_navigation.simulation.dynanav.capture.policy import (
    compute_torque,
    load_policy,
)
from embodied_navigation.simulation.dynanav.capture.receipts import (
    CaptureContext,
    Receipts,
    record_failure,
)
from embodied_navigation.simulation.dynanav.capture.ros_interface import (
    create_ros_interface,
)
from embodied_navigation.simulation.dynanav.capture.scene import (
    ContactMonitor,
    initialize_articulation,
    install_headless_display_delegates,
    open_stage,
    play,
    resolve_spawn,
    run_preflights,
    setup_physics,
    spawn_articulation_asset,
    start_simulation_app,
    stop,
)
from embodied_navigation.simulation.dynanav.capture.sensors import (
    create_camera_rig,
    create_imu_sensor,
    create_overview,
    create_rgbd_annotators,
    sensor_installation_receipt,
)
from embodied_navigation.simulation.dynanav.capture.startup_gate import (
    StartupWarmupConfig,
    StartupWarmupController,
)
from embodied_navigation.simulation.dynanav.capture.publishing import publishing_options
from embodied_navigation.simulation.dynanav.capture.video import OverviewVideo


@dataclass(frozen=True)
class CaptureConfig:
    """记录输出目录、场景、实验配置及本次采集的派生选项。"""

    output: pathlib.Path
    scene: str
    experiment: dict
    gt_diagnostic: bool
    interactive_control: bool
    robogauge: bool
    use_fabric: bool


def load_experiment(profile=None):
    """读取配置路径指定的实验，未指定时返回空字典。"""
    experiment_path = profile if profile is not None else os.environ.get("DYNANAV_EXPERIMENT")
    return json.loads(pathlib.Path(experiment_path).read_text()) if experiment_path else {}


def capture_steps(experiment):
    """按已冻结的物理时长计步，仅保留无时长字段的旧采集入口的步数约定。"""
    if "duration_s" not in experiment:
        return range(int(os.environ.get("PROBE_STEPS", "4400")))
    duration = experiment["duration_s"]
    return count() if duration is None else range(round(duration / 0.005))


def parse_config(argv=None):
    """读取输出目录、场景文件和实验选项，调用时创建本次输出目录。"""
    argv = sys.argv if argv is None else list(argv)
    out = pathlib.Path(argv[1])
    out.mkdir(exist_ok=True)
    profile = out / "experiment.json"
    experiment = load_experiment(profile if profile.is_file() else None)
    experiment.update(publishing_options(experiment))
    mode = experiment.get("control_mode")
    if mode == "slam_pose_diagnostic":
        raise ValueError("Retired control_mode 'slam_pose_diagnostic' is no longer supported")
    if experiment.get("pedestrian") or experiment.get("dynamic_hold"):
        raise ValueError("Retired pedestrian/dynamic_hold experiment flags are no longer supported")
    if experiment.get("semantic_provider") not in (None, "none"):
        raise ValueError(
            f"Retired semantic_provider {experiment.get('semantic_provider')!r} is no longer supported"
        )
    gt_diagnostic = mode == "native_pose_diagnostic"
    interactive_control = mode == "interactive_waypoint_exploration"
    explicit_policy = experiment.get("policy")
    if (gt_diagnostic or interactive_control) and explicit_policy != "robogauge":
        raise ValueError(
            "Native-pose diagnostic and interactive exploration require explicit policy='robogauge'"
        )
    if explicit_policy not in (None, "robogauge"):
        raise ValueError(
            f"Retired policy {explicit_policy!r} is no longer supported; only 'robogauge' is supported"
        )
    robogauge = True
    use_fabric = experiment.get("render_backend", "fabric") == "fabric"
    if experiment.get("point_cloud_source", "rgbd") == "rtx_lidar" and not use_fabric:
        raise ValueError("RTX LiDAR requires Fabric physics updates so attached sensors follow the body")
    if interactive_control and gt_diagnostic:
        raise ValueError(
            "Interactive waypoint exploration cannot be a ground-truth navigation mode"
        )
    # 提前校验热身门禁与 IMU 噪声配置，确保错误在 configuration 阶段显式失败
    StartupWarmupConfig.from_dict(experiment.get("startup_warmup"))
    ImuNoiseConfig.from_dict(experiment.get("imu_noise"))
    return CaptureConfig(
        output=out,
        scene=argv[2],
        experiment=experiment,
        gt_diagnostic=gt_diagnostic,
        interactive_control=interactive_control,
        robogauge=robogauge,
        use_fabric=use_fabric,
    )


def run(argv=None):
    """解析参数并执行一次采集，出错时保留配置或运行失败收据。"""
    argv = sys.argv if argv is None else list(argv)
    try:
        config = parse_config(argv)
    except BaseException as error:
        # 输出目录创建后仍可能因配置无效或场景缺失而解析失败。
        # 即使错误收据无法写入，也要保留原配置错误。
        # 此时尚未创建仿真资源。
        try:
            receipts = Receipts(pathlib.Path(argv[1]), {}, False, False)
            receipts.result["stage"] = "configuration"
            record_failure(receipts, error, CaptureContext(receipts))
        except BaseException:
            pass
        raise
    return run_capture(config)


def main(argv=None):
    """供启动器通过 runpy 调用的采集入口。"""
    run(argv)


class CaptureCancellation(SystemExit):
    """仅在编排代码的安全边界抛出的取消异常。"""

    def __init__(self, signum):
        super().__init__(128 + signum)
        self.signum = signum


@dataclass
class CancellationState:
    """锁存取消信号，避免在仿真回调或异步事件循环中直接抛出异常。"""

    signum: int | None = None

    def request(self, signum, frame):
        """记录终止请求，由下一次编排检查处理。"""
        if self.signum is None:
            self.signum = signum

    def check(self):
        """检查已锁存的信号，并在安全边界中止采集。"""
        if self.signum is not None:
            raise CaptureCancellation(self.signum)


def _restore_signal_handlers(handlers):
    """在返回调用方前恢复原信号处理器，避免掩盖已有异常。"""
    for signum, handler in handlers.items():
        try:
            signal.signal(signum, handler)
        except (ValueError, OSError):
            # 非主线程不能接管进程信号处理器。
            pass

def run_capture(config):
    """按配置建立会话与消息接口，执行物理和控制循环，最后写入收据。"""
    receipts = Receipts(
        config.output,
        config.experiment,
        config.gt_diagnostic,
        config.interactive_control,
    )
    context = CaptureContext(receipts)
    original_signal_handlers = {}
    closing_app = False
    cancellation = CancellationState()
    try:
        receipts.save()

        original_signal_handlers = {
            signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)
        }
        rtx_lidar_enabled = config.experiment.get("point_cloud_source", "rgbd") == "rtx_lidar"
        app_options = {"rtx_lidar": True} if rtx_lidar_enabled else {}
        if config.experiment.get("capture_log_config") is not None:
            app_options["log_to_stdout"] = True
        app = start_simulation_app(config.use_fabric, **app_options)
        context.app = app
        # 仿真应用会接管中断信号并在关闭后以零退出。
        # 在采集前重新注册两个信号，以便保留取消状态。
        for signum in original_signal_handlers:
            signal.signal(signum, cancellation.request)
        previous_delegates, headless_delegates = install_headless_display_delegates()
        receipts.result["headless_fixed_display_delegate_count"] = len(
            headless_delegates
        )
        receipts.result["rendering_dependencies_unloaded"] = False
        receipts.save()
        # 内嵌解释器的回溯定时器遍历仿真线程时可能出错。
        # 保留标量收据和日志，原生故障由外部调试器捕获。
        receipts.result["periodic_python_stack_dump"] = False

        lidar_asset = None
        if rtx_lidar_enabled:
            from embodied_navigation.simulation.dynanav.capture.lidar import prepare_lidar_asset
            lidar_asset, conversion = prepare_lidar_asset(config.output)
            receipts.result["rtx_lidar_asset"] = conversion
            receipts.result["truth_usage"] = (
                "simulation_truth mode: policy proprioception, physical guards, go2_imu world pose and 200 Hz truth-deskewed RTX cloud for PCT+SCAN; never labelled SLAM"
                if config.experiment.get("slam_pose_source") == "simulation_truth"
                else "policy proprioception, physical guards, native truth route control and isolated offline scoring; never SLAM sensor inputs"
                if config.gt_diagnostic
                else "policy proprioception, physical guards and isolated offline scoring; never SLAM points, estimator pose or waypoint input"
            )

        cancellation.check()
        spawn, spawn_yaw, sim_rtf = resolve_spawn(config.experiment)
        cancellation.check()
        stage = open_stage(
            config.scene, config.experiment, receipts.result, receipts.save
        )
        cancellation.check()
        roots = spawn_articulation_asset(
            stage, spawn, config.experiment, receipts.result, receipts.save
        )
        contact_monitor = ContactMonitor()
        receipts.result["contact_pair_summary"] = contact_monitor.install(stage)
        context.dynamic_contact_events = contact_monitor.dynamic_contact_events

        cancellation.check()
        camera_rig = create_camera_rig(stage, config.experiment)
        imu_sensor = create_imu_sensor(camera_rig)
        if rtx_lidar_enabled:
            from embodied_navigation.simulation.dynanav.capture.lidar import RtxLidar
            rtx_lidar = RtxLidar(camera_rig, lidar_asset, complete_scan=config.experiment["rtx_complete_scan"])
            rgbd_annotators = create_rgbd_annotators(
                camera_rig, include_depth=False,
                recover_invalid_native_frames=(config.experiment.get("interactive_controller") in ("native_route", "pct_scan")),
            )
            depth_budget = config.experiment.get("reference_depth_frames", 0)
            if depth_budget:
                from embodied_navigation.simulation.dynanav.capture.reference_depth import ReferenceDepth

                rgbd_annotators.bound_frame_observer = ReferenceDepth(
                    rgbd_annotators, config.output / "reference_depth", depth_budget, receipts.result
                )
        else:
            rtx_lidar = None
            rgbd_annotators = create_rgbd_annotators(camera_rig)
        cancellation.check()
        overview_view = {
            argument: config.experiment[key]
            for argument, key in (
                ("eye_base", "overview_eye_base"),
                ("focus_base", "overview_focus_base"),
            ) if key in config.experiment
        }
        overview = create_overview(camera_rig, stage, rgbd_annotators.rep, **overview_view)
        video = OverviewVideo(config.output)
        context.video = video
        receipts.result["sensor_installation"] = sensor_installation_receipt(
            camera_rig, receipts.result["truth_usage"], sim_rtf
        )
        if rtx_lidar is not None:
            receipts.result["sensor_installation"].update(
                modality="RGB plus physical IMU plus RTX rotating LiDAR; depth point cloud disabled",
                lidar=rtx_lidar.installation(),
            )
        receipts.save()

        cancellation.check()
        ros = create_ros_interface(
            config.experiment, None, None,
            journal=lambda name, payload: receipts.journal(name, payload, flush=True),
            shutdown_receipt=receipts.result.setdefault("sensor_shutdown_acknowledgments", {}),
            recording_receipt=receipts.result.setdefault("sensor_recording_qos", {}),
        )
        context.ros = ros
        context.published = ros.published
        context.latest_odom = ros.latest_odom

        cancellation.check()
        physics_options = {"rtx_lidar": True} if rtx_lidar is not None else {}
        art = setup_physics(
            roots, config.use_fabric, app, receipts.result, receipts.save, **physics_options
        )
        # 失败收据与控制循环应使用同一个执行器句柄。
        # 若遗漏该绑定，首步出错时记录状态还会触发属性异常，
        # 从而掩盖真正的故障。
        context.art = art
        cancellation.check()
        contract, canonical, indices, target, qdefault = initialize_articulation(
            art,
            stage,
            spawn,
            spawn_yaw,
            config.output,
            camera_rig.imu_mount,
            receipts.result,
            receipts.save,
        )
        cancellation.check()
        policy = load_policy(
            config.experiment,
            canonical=canonical,
            contract=contract,
            robogauge=config.robogauge,
            result=receipts.result,
        )
        target_speed, physical_speed_guard = resolve_limits(config.experiment)
        tracker = create_route_controller(
            config.experiment,
            gt_diagnostic=config.gt_diagnostic,
            interactive_control=config.interactive_control,
            target_speed=target_speed,
            spawn=spawn,
        )
        annotate_policy_receipt(
            receipts.result,
            config.experiment,
            config.gt_diagnostic,
            config.robogauge,
            target_speed,
            physical_speed_guard,
            interactive_control=config.interactive_control,
        )
        cancellation.check()
        run_preflights(config.experiment, receipts.result, receipts.save)
        previous_completed_tau = np.zeros(12)
        receipts.save()

        rows = []
        sensor_rows = []
        camera_rows = []
        policy_frames = []
        context.rows = rows
        context.sensor_rows = sensor_rows
        context.camera_rows = camera_rows
        context.policy_frames = policy_frames
        context.target = target
        loop_start = time.perf_counter()
        executed_steps = 0
        receipts.result["freshness_hold_events"] = []
        receipts.result["stage"] = "physics_running"
        receipts.save()
        cancellation.check()
        startup_warmup_cfg = StartupWarmupConfig.from_dict(
            config.experiment.get("startup_warmup")
        )
        imu_noise_cfg = ImuNoiseConfig.from_dict(config.experiment.get("imu_noise"))
        startup_warmup = (
            StartupWarmupController(startup_warmup_cfg)
            if startup_warmup_cfg.enabled
            else None
        )
        if startup_warmup is not None:
            if startup_warmup_cfg.walk_vx_mps > target_speed + 1e-6:
                raise ValueError(
                    f"startup_warmup.walk_vx_mps ({startup_warmup_cfg.walk_vx_mps}) "
                    f"exceeds target_speed ({target_speed})"
                )
            receipts.result["startup_warmup"] = startup_warmup.summary()
        imu_noise_injector = (
            ImuNoiseInjector(imu_noise_cfg) if imu_noise_cfg.enabled else None
        )
        if imu_noise_injector is not None:
            receipts.result["imu_noise"] = asdict(imu_noise_cfg)
        prev_slam_sensors_enabled = (
            True if startup_warmup is None else startup_warmup.slam_sensors_enabled
        )

        play()
        rgb_minimum_stamp_ns = [0]
        if rtx_lidar is not None:
            from isaacsim.core.simulation_manager import SimulationManager
            play_start_ns = round(float(SimulationManager.get_simulation_time()) * 1e9)
            rtx_lidar.minimum_scan_start_ns = (
                play_start_ns if prev_slam_sensors_enabled else 10**18
            )
            rtx_lidar.pending.clear()
            rtx_lidar.scans = 0
            rtx_lidar.last_key = None
            rgb_minimum_stamp_ns[0] = play_start_ns
            rgbd_annotators.minimum_stamp_ns = play_start_ns
            rgbd_annotators.rtx_cache.clear()
            rgbd_annotators.rtx_last_native_ns = None
            receipts.result["rtx_minimum_scan_start_ns"] = rtx_lidar.minimum_scan_start_ns

        stop_path = config.output / "stop_request.json"
        control_kwargs = dict(
            experiment=config.experiment,
            stop_path=stop_path,
            gt_diagnostic=config.gt_diagnostic,
            interactive_control=config.interactive_control,
            robogauge=config.robogauge,
            target_speed=target_speed,
            indices=indices,
            target=target,
            tracker=tracker,
            policy=policy,
            receipts=receipts,
            latest_nav=ros.latest_nav,
            latest_odom=ros.latest_odom,
        )
        if startup_warmup is not None:
            control_kwargs["startup_warmup"] = startup_warmup
        control = ControlLoop(**control_kwargs)
        def capture_render_outputs():
            rtx_lidar.capture()
            rgbd_annotators.capture_rtx_frame(rgb_minimum_stamp_ns[0])

        stepper = PhysicsStepper(
            art=art,
            experiment=config.experiment,
            indices=indices,
            use_fabric=config.use_fabric,
            imu_sensor=imu_sensor,
            receipts=receipts,
            spawn=spawn,
            physical_speed_guard=physical_speed_guard,
            imu_mount=camera_rig.imu_mount,
            mount=camera_rig.mount,
            sync_usd_for_camera=rtx_lidar is not None,
            capture_render_outputs=capture_render_outputs if rtx_lidar is not None else None,
        )
        truth_pose_buffer = None
        if config.experiment.get("slam_pose_source") == "simulation_truth":
            from embodied_navigation.simulation.dynanav.truth_deskew import TruthPoseBuffer
            truth_pose_buffer = TruthPoseBuffer(camera_rig.imu_mount)
        stream = FrameStream(
            experiment=config.experiment,
            out=config.output,
            stage=stage,
            gt_diagnostic=config.gt_diagnostic,
            ros=ros,
            video=video,
            rgb_annotators=rgbd_annotators,
            overview=overview,
            camera_rig=camera_rig,
            target_speed=target_speed,
            receipts=receipts,
            rtx_lidar=rtx_lidar,
            truth_pose_buffer=truth_pose_buffer,
        )
        context.stream = stream
        imu_stride = config.experiment.get("imu_publish_stride", 2)
        imu_orientation_available = config.experiment.get(
            "imu_orientation_available", True
        )
        from isaacsim.core.simulation_manager import SimulationManager
        from embodied_navigation.simulation.dynanav.capture.pause import FilePause
        from embodied_navigation.common.runtime_telemetry import RuntimeTelemetry
        if truth_pose_buffer is not None:
            init_p, init_r = art.get_world_poses()
            truth_pose_buffer.record(
                round(float(SimulationManager.get_simulation_time()) * 1e9),
                init_p.numpy()[0],
                init_r.numpy()[0],
            )
        last_truth_vio_stamp_ns = None

        def pause_counters():
            return {
                "simulation_s": float(SimulationManager.get_simulation_time()),
                "physics_steps": int(SimulationManager.get_num_physics_steps()),
                "published": dict(ros.published),
                "video_frames": stream.video_frames,
            }

        # PCT 仅在显式交互实验中复用原生暂停邮箱，避免等人读图时继续采集和积分。
        controller = getattr(tracker, "controller_name", None)
        mailbox_enabled = controller == "native_route" or (
            controller == "pct_global_scan_local" and config.experiment.get("interactive_pause") is True
        )
        pause_gate = (FilePause(
            tracker.mailbox,
            journal=lambda row: receipts.journal("simulation_pause.jsonl", row),
            snapshot=pause_counters,
            status_write=RuntimeTelemetry().atomic,
        ) if mailbox_enabled else None)

        iterations = capture_steps(config.experiment)
        for i in iterations:
            cancellation.check()
            if pause_gate is not None and i % 4 == 0:
                pause_evidence = pause_gate.wait(
                    tracker=tracker,
                    cancelled=cancellation.check,
                    stop_requested=lambda: bool(
                        control.source_terminal_reason is not None
                        or stop_path.exists()
                    ),
                    idle=lambda timeout: ros.spin_once(timeout),
                )
                # 这里只设置调度起点，保留源时间戳和到达次序。
                loop_start += pause_evidence["paused_wall_s"]
                if pause_evidence["status"] == "stop_requested":
                    control.source_terminal_reason = (
                        control.source_terminal_reason or tracker.terminal_reason
                        or "invalid_pause_request"
                    )
            q = art.get_dof_positions().numpy()[0]
            qd = art.get_dof_velocities().numpy()[0]
            context.q, context.qd = q, qd
            cancellation.check()
            if i % 4 == 0:
                control.tick(
                    iteration=i,
                    q=q,
                    qd=qd,
                    art=art,
                    rows=rows,
                    contact_state=contact_monitor.contact_state,
                    previous_completed_tau=previous_completed_tau,
                    ros=ros,
                    policy_frames=policy_frames,
                )
            cancellation.check()
            contact_monitor.begin_step()
            tau = compute_torque(
                art=art,
                target=target,
                q=q,
                qd=qd,
                experiment=config.experiment,
                robogauge=config.robogauge,
                result=receipts.result,
                read_physics_time_s=SimulationManager.get_simulation_time,
            )
            measurement = stepper.step(
                iteration=i,
                tau=tau,
                q=q,
                qd=qd,
                contact_state=contact_monitor.contact_state,
                sensor_rows=sensor_rows,
            )
            if truth_pose_buffer is not None:
                actual_ns = round(measurement.actual_time * 1e9)
                truth_pos_wi, truth_quat_wi_wxyz = truth_pose_buffer.record(
                    actual_ns, measurement.pos, measurement.quat
                )
            cancellation.check()
            if rtx_lidar is not None and (i + 1) % 10 == 0:
                rtx_lidar.capture()
            control.observe_imu(measurement.reading)
            previous_completed_tau = measurement.previous_completed_tau
            slam_sensors_enabled = (
                True if startup_warmup is None else startup_warmup.slam_sensors_enabled
            )
            if not prev_slam_sensors_enabled and slam_sensors_enabled:
                gate_ns = round(measurement.actual_time * 1e9)
                receipts.result["slam_sensors_gate_released_ns"] = gate_ns
                if rtx_lidar is not None:
                    rtx_lidar.minimum_scan_start_ns = gate_ns
                    rtx_lidar.pending.clear()
                    rtx_lidar.scans = 0
                    rtx_lidar.last_key = None
                    receipts.result["rtx_minimum_scan_start_ns"] = gate_ns
                if rgbd_annotators is not None and hasattr(rgbd_annotators, "rtx_cache"):
                    rgb_minimum_stamp_ns[0] = gate_ns
                    rgbd_annotators.minimum_stamp_ns = gate_ns
                    rgbd_annotators.rtx_cache.clear()
                    rgbd_annotators.rtx_last_native_ns = None
                    if hasattr(rgbd_annotators, "reset_native_binding"):
                        rgbd_annotators.reset_native_binding()
                receipts.save()
            prev_slam_sensors_enabled = slam_sensors_enabled
            if (i + 1) % imu_stride == 0:
                imu_reading = measurement.reading
                if imu_noise_injector is not None and imu_noise_injector.config.enabled:
                    imu_reading, bias_row = imu_noise_injector.apply(
                        measurement.reading, dt_s=0.005 * imu_stride
                    )
                    receipts.journal("imu_bias_truth.jsonl", bias_row)
                if slam_sensors_enabled:
                    ros.publish_imu_and_clock(
                        measurement.it, imu_reading, imu_orientation_available
                    )
                else:
                    ros.publish_imu_and_clock(
                        measurement.it,
                        imu_reading,
                        imu_orientation_available,
                        publish_imu=False,
                    )
                if config.experiment.get("record_simulation_truth", False):
                    ros.publish_truth(
                        measurement.actual_time,
                        measurement.pos,
                        measurement.quat,
                        measurement.v.numpy()[0],
                        measurement.w.numpy()[0],
                        receipts.result["link_coms_local"][0][0][0],
                    )
            if truth_pose_buffer is not None and (i + 1) % 4 == 0 and slam_sensors_enabled:
                clock_ref = getattr(ros, "last_clock_ns", None)
                clock_ns = (
                    clock_ref[0]
                    if isinstance(clock_ref, list) and clock_ref
                    else None
                )
                if clock_ns is not None and clock_ns >= truth_pose_buffer.first_stamp_ns:
                    if clock_ns >= actual_ns:
                        vio_stamp_ns = actual_ns
                        vio_pos_wi, vio_quat_wi = truth_pos_wi, truth_quat_wi_wxyz
                    else:
                        vio_stamp_ns = clock_ns
                        vio_pos_wi, vio_quat_wi = truth_pose_buffer.interpolate_imu_pose(
                            vio_stamp_ns
                        )
                    if last_truth_vio_stamp_ns is None or vio_stamp_ns > last_truth_vio_stamp_ns:
                        ros.publish_truth_vio(vio_stamp_ns, vio_pos_wi, vio_quat_wi)
                        last_truth_vio_stamp_ns = vio_stamp_ns
            if rtx_lidar is not None and slam_sensors_enabled:
                stream.publish_rtx_pending(measurement.actual_time)
            if (i + 1) % 20 == 0:
                while rtx_lidar is None or rgbd_annotators.has_rtx_frame():
                    if slam_sensors_enabled:
                        stream.process(
                            iteration=i,
                            measurement=measurement,
                            camera_rows=camera_rows,
                        )
                    else:
                        stream.process(
                            iteration=i,
                            measurement=measurement,
                            camera_rows=camera_rows,
                            publish_to_slam=False,
                        )
                    if rtx_lidar is None:
                        break
            cancellation.check()
            if (i + 1) % 10 == 0:
                target_wall = loop_start + (i + 1) * 0.005 / sim_rtf
                while time.perf_counter() < target_wall:
                    cancellation.check()
                    ros.spin_once(
                        max(
                            0.0,
                            min(0.02, target_wall - time.perf_counter()),
                        )
                    )
                ros.spin_once(0)
            foot_xyz = []  # 保留运行时足端接触检查，已移除只供真值使用的刚体查询。
            rows.append(
                {
                    "foot_centers_world": foot_xyz,
                    "contacts": contact_monitor.contact_state.copy(),
                    "contact_callback_count": contact_monitor.callback_count,
                    "time_s": float(SimulationManager.get_simulation_time()),
                    "q": q.tolist(),
                    "qd": qd.tolist(),
                    "tau_cmd": measurement.tau.tolist(),
                    "root_pose_wxyz": [
                        measurement.pos.tolist(),
                        measurement.quat.tolist(),
                    ],
                    "root_velocity_world": [
                        measurement.v.numpy().tolist(),
                        measurement.w.numpy().tolist(),
                    ],
                }
            )
            receipts.journal(
                "truth_scoring_stream.jsonl",
                {
                    "time": measurement.actual_time,
                    "wall_since_loop_start": time.perf_counter() - loop_start,
                    "position": measurement.pos.tolist(),
                    "quat_wxyz": measurement.quat.tolist(),
                    "velocity": measurement.v.numpy()[0].tolist(),
                    "omega": measurement.w.numpy()[0].tolist(),
                    "contacts": contact_monitor.contact_state.copy(),
                },
            )
            receipts.journal("imu_stream.jsonl", sensor_rows[-1])
            # 完整证据逐行落盘，最终收据限制大小。
            del rows[:-500]
            del sensor_rows[:-500]
            del policy_frames[:-500]
            del camera_rows[:-500]
            executed_steps = i + 1
            if control.check_termination(
                iteration=i,
                actual_time=measurement.actual_time,
                v=measurement.v,
                w=measurement.w,
            ):
                break

        if rtx_lidar is not None:
            # 在最终冻结位姿下排空已完成的原生图像与整扫队列。
            # 渲染期间不推进物理、时钟、惯性或真值时刻。
            from isaacsim.core.rendering_manager import RenderingManager
            before_flush = dict(ros.published)
            for _ in range(3):
                RenderingManager.render()
                capture_render_outputs()
                stream.publish_rtx_pending(measurement.actual_time)
                while rgbd_annotators.has_rtx_frame():
                    stream.process(
                        iteration=i,
                        measurement=measurement,
                        camera_rows=camera_rows,
                    )
            ros.drain(20)
            receipts.result["final_sensor_flush"] = dict(
                before=before_flush, after=dict(ros.published), physics_advanced=False
            )
            receipts.result["rgb_native_capture"] = {
                "backend": "per-render-product native NEW_FRAME event",
                "callbacks": rgbd_annotators.rtx_callback_count,
                "invalid_reference_count": rgbd_annotators.rtx_invalid_reference_count,
                "invalid_frame_recovery": rgbd_annotators.recover_invalid_native_frames,
                "invalid_frame_count": rgbd_annotators.native_frame_drop_count,
                "last_invalid_frame": rgbd_annotators.last_native_frame_drop,
                "verified_rgb_frames_missing": ros.published.get("rgb", 0) == 0,
                "current_body_stamp_substituted": False,
            }
            rgbd_annotators.rtx_listener = None
        if rtx_lidar is not None and ros.published.get("rtx_lidar", 0) == 0:
            raise RuntimeError("RTX source emitted no verified complete scans; RGB-D fallback is disabled")
        if (rtx_lidar is not None and ros.published.get("rgb", 0) == 0
                and not rgbd_annotators.recover_invalid_native_frames):
            raise RuntimeError("RTX mode emitted no verified native RGB frames")
        cancellation.check()
        receipts.close_journals()
        cancellation.check()
        video.close(timeout=15)
        context.video = None
        receipts.result["executed_physics_steps"] = executed_steps
        receipts.result["video"] = {
            "path": str(config.output / "multiwaypoint05_overview_and_rgb.mp4"),
            "frames": stream.video_frames,
            "fps": 10,
            "duration_s": stream.video_frames / 10,
            "encoder_exit": video.returncode,
            "camera": "body-following third person plus actual RGB input; camera motion visualization only, never navigation input",
        }
        receipts.result.update(
            stage="articulation_contact_probe_complete",
            contact_paths=contact_monitor.contact_paths,
            contact_events=contact_monitor.contact_events,
            dynamic_contact_events=contact_monitor.dynamic_contact_events,
            policy_frames=policy_frames,
            rows=rows,
            sensor_rows=sensor_rows,
            camera_rows=camera_rows,
            published=ros.published,
            latest_odom=ros.latest_odom[0],
            loop_wall_seconds=time.perf_counter() - loop_start,
            physics_dt=0.005,
            policy_running=True,
            contact_contract_validated=False,
            com_velocity_convention_validated=False,
            # 只有跟踪器实际消费过的原生样条才能证明链路接通。
            # 配置文件或消息图只说明连接关系。
            scan_connected=any(
                event.get("event") == "native_scan_reference"
                and event.get("provenance", {}).get("local_planner") == "native_SCAN"
                for event in receipts.result.get("route_tracker", {}).get("events", [])
            ),
            navigation_running=False,
            navigation_command_source="native_pose_diagnostic"
            if config.gt_diagnostic
            else config.experiment.get(
                "navigation_command_source", "interactive_waypoint_exploration"
            )
            if config.interactive_control
            else "/dynanav/nav/approved_cmd",
        )
        receipts.save(force=True)
        cancellation.check()
        ros.destroy()
        context.ros = None
        # 原生快速关闭可能直接调用 os._exit。
        # 收据只确认采集结束，无法证明原生资源已经清理。
        receipts.result.update(
            outcome="completed", app_close_requested=True, app_close_returned=False,
        )
        receipts.save(force=True)
        cancellation.check()
        closing_app = True
        stop(app, previous_delegates)
        context.app = None
        receipts.result["app_close_returned"] = True
        receipts.save(force=True)
    except BaseException as error:
        if cancellation.signum is not None:
            receipts.result["cancellation_signal"] = cancellation.signum
            if not isinstance(error, CaptureCancellation):
                # 进程组取消可能在主循环读到请求前先终止视频编码器。
                # 记录随之发生的输入输出错误，
                # 最终状态仍保留此前收到的取消请求。
                cancelled = CaptureCancellation(cancellation.signum)
                record_failure(receipts, cancelled, context, interrupted_error=error)
                raise cancelled from error
        if closing_app and isinstance(error, SystemExit) and error.code in (None, 0):
            # 开发包成功关闭时可能直接结束解释器。
            raise
        record_failure(receipts, error, context)
        raise
    finally:
        _restore_signal_handlers(original_signal_handlers)


if __name__ == "__main__":
    main()
