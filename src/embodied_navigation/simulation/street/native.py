"""启动原生 Go2、独立传感器录包和离线核验，控制权始终归现有启动器。"""

from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import traceback

from embodied_navigation.common.runtime_io import atomic_write_json, bounded_shutdown_signals, load_json, sha256_file
from embodied_navigation.project import data_root, project_root
from .launch import check_volume, freeze, interrupt, managed_child
from .livo_affinity import record_affinity, require_cpu
from .native_review import confirmed_observation, patrol_termination, review_native_motion
from .rtx_audit import CLOCK, IMU, RGB, INFO, LIDAR, SCAN, DEPTH, LIO_ODOMETRY, POST_VIO, POST_STATUS
from .urbanverse import source_files


def recorder_environment(domain, prefix):
    """在录包子进程注册扫描消息，避免把接收缓冲和动态库路径注入原生控制器。"""
    site = f"python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    lib = prefix / "install/ros/lib"
    env = dict(os.environ, ROS_DOMAIN_ID=str(domain), RMW_IMPLEMENTATION="rmw_fastrtps_cpp",
               FASTDDS_BUILTIN_TRANSPORTS="UDPv4",
               FASTRTPS_DEFAULT_PROFILES_FILE=str(project_root() / "configs/simulation/dynanav/observer_udp_rx4m.xml"))
    for key, folder in (("LD_LIBRARY_PATH", lib), ("PYTHONPATH", lib / site), ("AMENT_PREFIX_PATH", lib.parent)):
        env[key] = os.pathsep.join([str(folder), *([env[key]] if env.get(key) else [])])
    return env


def require_free_domain(domain):
    """避免和已有实验的本地 UDP 参与者共用相同话题、时钟和动作邮箱。"""
    if not 0 <= domain <= 232:
        raise ValueError("请选择可用的 ROS 域")
    listing = subprocess.check_output(["ss", "-H", "-l", "-u", "-n"], text=True)
    first = 7400 + 250 * domain
    for line in listing.splitlines():
        port = line.split()[3].rsplit(":", 1)[-1]
        if port.isdigit() and first <= int(port) < first + 250:
            raise RuntimeError("本机该域的端口已占用，请选择空闲域")


def run_pair(folder, launch, environment, recorder_env, request_stop, *, depth, lio_cpu=None, agent_runner=None):
    request = None
    pending = lio_cpu is not None
    observer = folder / "native/observer"
    agent_thread = None
    agent_state = {}
    capture = folder / "native/capture"

    def _agent_entry():
        # 在独立后台线程内驱动智能体，避免阻塞录包与原生进程状态监测。
        try:
            agent_state["result"] = agent_runner(capture)
        except BaseException:
            agent_state["error"] = traceback.format_exc()

    recorder_cmd = [
        "ros2", "bag", "record", "--disable-keyboard-controls", "--max-cache-size", "268435456",
        "-s", "mcap", "--storage-config-file", str(folder / "config/recording.yaml"),
        "-o", str(folder / "sensors"), "--topics", CLOCK, IMU, RGB, INFO, LIDAR, SCAN,
    ]
    if depth:
        recorder_cmd.append(DEPTH)
    # 原生壳自行停车和保存地图，宽限覆盖其 20、10、90 秒三段清理及启动器收尾。
    with managed_child(recorder_cmd, folder / "recorder.log", recorder_env, signal.SIGINT) as recorder, managed_child(
            launch, folder / "launcher.log", environment, signal.SIGTERM, grace_s=180) as native:
        while native.poll() is None:
            if recorder.poll() is not None:
                raise RuntimeError("录包进程提前退出，检查 recorder.log")
            if pending and (observer / "ready.json").is_file():
                record_affinity(observer, lio_cpu)
                pending = False
            obs_ready = (capture / "interactive/observation.json").is_file()
            if request_stop and request is None and obs_ready:
                request = request_stop(capture)
            if agent_runner is not None and agent_thread is None and obs_ready:
                agent_thread = threading.Thread(
                    target=_agent_entry, name="street-embodied-agent", daemon=True
                )
                agent_thread.start()
            waiting_trigger = (request_stop and request is None) or (
                agent_runner is not None and agent_thread is None
            )
            try:
                native.wait(timeout=0.1 if waiting_trigger else 1)
            except subprocess.TimeoutExpired:
                continue
    if agent_thread is not None and agent_thread.is_alive():
        # 给予智能体有限时间完成收尾与摘要落盘，避免拖挂退出流程。
        agent_thread.join(timeout=30.0)
    if native.returncode or recorder.returncode:
        raise RuntimeError(f"原生进程退出码 {native.returncode}，录包退出码 {recorder.returncode}")
    if pending:
        raise RuntimeError("没有取得前端就绪时的逻辑核约束")
    if "error" in agent_state:
        raise RuntimeError(f"交互式智能体线程异常：\n{agent_state['error']}")
    return request


@contextmanager
def _record_estimates(folder, env, meta):
    """独立封存双阶段里程计。中断也要在子进程回收后记退出状态和已有分片。"""
    private = folder / "private"
    command = ["ros2", "bag", "record", "--node-name", "street_pose_recorder", "--disable-keyboard-controls",
               "-s", "mcap", "--storage-config-file", str(folder / "config/recording.yaml"),
               "-o", str(private / "online"), "--topics", LIO_ODOMETRY, POST_VIO, POST_STATUS]
    record = meta["online_estimates"] = dict(exit=None, files={})
    observer = None
    try:
        with managed_child(command, private / "online.log", env, signal.SIGINT) as observer:
            try:
                yield
            finally:
                record["premature_exit"] = observer.poll() is not None
    finally:
        with bounded_shutdown_signals():
            if observer is not None:
                record["exit"] = observer.returncode
            archive = private / "online"
            try:
                for p in sorted(archive.glob("*.mcap")):
                    record["files"]["online/" + p.name] = sha256_file(p)
                index = archive / "metadata.yaml"
                if index.is_file():
                    record["metadata_sha256"] = {"online": sha256_file(index)}
            except OSError as exc:
                record["seal_error"] = str(exc)


def _online_complete(folder, env, meta):
    """保持七路审计独立。停机后再用录包环境离线解码三路，单独保留旁录失败原因。"""
    record = meta["online_estimates"]
    if (record["exit"] != 0 or record["premature_exit"] or not record["files"]
            or not record.get("metadata_sha256") or record.get("seal_error")):
        return False
    command = [sys.executable, "-B", "-c",
               "import sys; from pathlib import Path; "
               "from embodied_navigation.simulation.street.livo_integrity import audit_online; "
               "audit_online(Path(sys.argv[1]))", str(folder)]
    output = subprocess.run(command, cwd=project_root(), env=env, capture_output=True, text=True)
    if output.returncode:
        record["audit_error"] = output.stderr[-1600:]
        return False
    record["proof"] = load_json(folder / "private/online.audit.json")
    return True


def select_stage(root, urbanverse):
    """防止误载原始调试层，或以别的街区出生位打开先前检查的地图。"""
    if urbanverse is None:
        return "hospital", root / "runtime_assets/street/indoor/Isaac/Environments/Hospital/hospital.usd"
    folder = urbanverse.resolve()
    folder.relative_to(root / "runs/street-game-simulation")
    meta = load_json(folder / "manifest.json")
    scene = folder / "street.usda"
    if (meta["status"] != "verified" or meta["visual_markers_active"] is not False
            or sha256_file(scene) != meta["scene_sha256"]
            or sha256_file(folder / "source/World0.usd") != meta["source_sha256"]
            or source_files(folder / "source") != meta.get("source_files")):
        raise ValueError("街区场景未通过独立支撑检查，或已与检查时不同")
    return "urbanverse", scene


def add_cast(root, folder, street, take, seconds, *, kit=None):
    """只挂接已验收的动作层，不把真值表或回放相机载入机器人舞台。"""
    take = take.resolve()
    runs = root / "runs/street-game-simulation"
    take.relative_to(runs)
    meta = load_json(take / "manifest.json")
    cast = take / "private/cast.usdc"
    summary = load_json(take / "private/summary.json")
    if (meta["status"] != "rendered" or meta["kit_exit"] != 0 or meta["fps"] != 30
            or summary.get("collision_body") != "parent_xform"
            or meta["scene"] != str(street.relative_to(root)) or meta["scene_sha256"] != sha256_file(street)
            or summary["cast_sha256"] != sha256_file(cast)
            or sha256_file(take / "private/fascia.png") != summary["sign"]["sha256"]):
        raise ValueError("动作、纹理或出生街区与先前验收的不符")
    # 先让原生惯导与定位初始化。仅平移采样时间，不伸缩片段或循环重置人物。
    delay_s = 10
    geometry = None
    if kit:
        from .native_skin import build_surface

        geometry = build_surface(kit, cast, folder / "private", mode="schedule")
        if geometry["cast_sha256"] != summary["cast_sha256"]:
            raise ValueError("提取骨骼曲线期间动作层发生变化")
    names = [os.path.relpath(path, folder) for path in (cast, street)]
    if any(set("@\r\n").intersection(name) for name in names):
        raise ValueError("无法编码舞台层路径")
    scene = folder / "actors.usda"
    # 原生启动器设置每秒 200 个时间码。层偏移量用父层单位，子层仍保留原始帧率。
    rate = 200
    end = (seconds + 6) * rate
    motion = ""
    if geometry:
        # 仅预排当前已知的固定骨骼曲线，供下一个原生渲染周期使用。保留物理排程与传感器原始时间。
        calibrated_steps = 18  # 原生十赫兹彩深与逐束回波的共同几何相位，保留两步余量。
        geometry["skin_queue_period_s"] = calibrated_steps / rate
        motion = f"@private/motion.usdc@ (offset = {delay_s * rate - calibrated_steps}),\n        "
    bodies = (["/BodyShapes/Visitor/Hip", "/BodyShapes/Visitor/Head"] if meta["episode"] == "fall"
              else ["/Parcel", "/BodyShapes/Porter/L_Hand", "/BodyShapes/Porter/R_Hand"])
    scene.write_text(f"""#usda 1.0
(
    customLayerData = {{
        string animationClock = "physics"
        string[] scoringBodies = {json.dumps(bodies)}
    }}
    defaultPrim = "World"
    endTimeCode = {end}
    framesPerSecond = {rate}
    metersPerUnit = 1
    subLayers = [
        {motion}@{names[0]}@ (offset = {delay_s * rate}),
        @{names[1]}@
    ]
    timeCodesPerSecond = {rate}
    upAxis = "Z"
)
""", encoding="utf-8")
    return scene, dict(take=str(take.relative_to(root)), episode=meta["episode"],
                       requested_offset_s=delay_s, cast_sha256=summary["cast_sha256"],
                       motion_verified=None, street=str(street.relative_to(root)), geometry=geometry)


def freeze_imu(folder, profile, *, visual_levels=None, visual_normals=None):
    """惯导差量与视觉配置分开准入，共用同一份冻结配置，不开放话题和外参覆盖。"""
    options = {} if profile is None else load_json(profile)
    if (not isinstance(options, dict) or (not options and profile is not None)
            or options.keys() - {"gyr_cov", "ba_bg_est_en"}):
        raise ValueError("仅支持陀螺噪声和偏置估计参数")
    cov = options.get("gyr_cov", 1.)
    if type(cov) not in (int, float) or not math.isfinite(cov) or cov <= 0:
        raise ValueError("陀螺方差须为有限正数")
    if type(options.get("ba_bg_est_en", False)) is not bool:
        raise ValueError("偏置估计开关须为布尔值")
    import yaml

    base = project_root() / "configs/simulation/dynanav/fastlivo_livo.yaml"
    config = yaml.safe_load(base.read_text())
    params = config["/**"]["ros__parameters"]
    params["imu"].update(options)
    record = dict(changes=options, original_sha256=sha256_file(base))
    if visual_levels is not None:
        # 沿用前端原参数拼写。限制在基线层数以内，避免最粗一级的采样范围超过标定图幅。
        key = "patch_pyrimid_level"
        if type(visual_levels) is not int or not 1 <= visual_levels <= params["vio"][key]:
            raise ValueError("视觉层数须为正整数且不超过基线")
        params["vio"][key] = visual_levels
        record["visual_changes"] = {key: visual_levels}
    if visual_normals is not None:
        if visual_normals not in ("on", "off"):
            raise ValueError("视觉法向配置须为 on 或 off")
        params["vio"]["normal_en"] = visual_normals == "on"
        record.setdefault("visual_changes", {})["normal_en"] = params["vio"]["normal_en"]
    path = folder / "config/estimator.yaml"
    path.write_text(yaml.safe_dump(config))
    record["frozen_sha256"] = sha256_file(path)
    return path, record


def run_go2(*, domain: int, seconds: int, speed: float, scan_prefix: Path, lio_prefix: Path,
            urbanverse=None, storefront=None, request_stop=None, isaac_root=None,
            living=None, bank=None, population=None, seed=None, backend_pose=False,
            operator_resolution_m=None, imu_profile=None, lio_threads=None, patrol_until=None, lio_cpu=None,
            visual_levels=None, visual_normals=None, agent_runner=None,
            route_control: dict[str, float] | None = None):
    """每次新建独立录制目录。未收到航点时保持原生等待，不自动重放历史轨迹。"""
    if request_stop is not None and agent_runner is not None:
        raise ValueError("不能同时启用驻足观察停止回调与交互式智能体")
    signal.signal(signal.SIGTERM, interrupt)
    require_cpu(lio_cpu)
    root = data_root()
    depth = storefront is not None or living is not None
    check_volume(root, 2 * 1024**3 + seconds * (50 if depth else 40) * 1024**2)
    require_free_domain(domain)
    kind, scene = select_stage(root, urbanverse)
    if not scene.is_file():
        raise FileNotFoundError("请先准备原生 USD 及其依赖")
    launch_env = dict(os.environ, ROS_DOMAIN_ID=str(domain), SIMULATION_SCENE=str(scene),
                      DURATION_SIM_S=str(seconds), SPEED_MPS=str(speed), BUILD_PREFIX=str(lio_prefix.resolve()))
    record_env = recorder_environment(domain, lio_prefix.resolve())
    subprocess.run([sys.executable, "-B", "-c",
                    "import rosbag2_py; from dynanav_sensor_msgs.msg import CompleteLidarScan"],
                   env=record_env, check=True)
    folder = root / "runs/street-game-simulation" / datetime.now(timezone.utc).strftime(f"go2-{kind}-%Y%m%dT%H%M%SZ")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    native = folder / "native"
    meta = freeze(folder)
    manifest = folder / "manifest.json"
    source = "backend_corrected" if backend_pose else "livo_post_vio"
    meta.update(scene=str(scene.relative_to(root)), scene_sha256=sha256_file(scene), status="starting",
                stage=kind, observation_only=request_stop is not None and patrol_until is None,
                interactive_agent=agent_runner is not None,
                patrol_until_s=patrol_until, lio_cpu=lio_cpu,
                sensors="sensors/", calibration="native/capture/result.json#sensor_installation",
                ground_truth="native/capture/policy_frames.jsonl", speed_ceiling_mps=speed,
                observer="configs/simulation/dynanav/observer_udp_rx4m.xml", sim_duration_ceiling_s=seconds,
                ros_domain_id=domain, clock="传感器消息头为仿真时间，录包索引为接收墙钟",
                pose_source=source, operator_resolution_m=operator_resolution_m, lio_threads=lio_threads,
                frames=f"估计位姿使用 {source}，实测点云仅按等戳 LIO 位姿配对，真值仅供离线",
                report="experiments/street-game-simulation/DELIVERY.md")
    if living:
        from .living.evidence import TRUTH, seal

        meta.update(online_estimates_required=True, online_estimates_complete=False,
                    capture_seal_required=True, ground_truth=TRUTH)
    atomic_write_json(manifest, meta, ensure_ascii=False)
    try:
        private = folder / "private"
        private.mkdir(mode=0o700)
        if living:
            from .living.launch import prepare

            scene = prepare(root, folder, scene, kind, living, bank, seed, population, seconds)
            meta.update(scene=str(scene.relative_to(root)), scene_sha256=sha256_file(scene),
                        report="experiments/street-game-simulation/LIVING.md", director="private/plan.json")
            launch_env["SIMULATION_SCENE"] = str(scene)
        if storefront:
            isaac_root = isaac_root or Path(os.environ.get("ISAAC_SIM_ROOT", Path.home() / "isaacsim"))
            scene, meta["actors"] = add_cast(root, folder, scene, storefront, seconds, kit=isaac_root.resolve())
            meta.update(scene=str(scene.relative_to(root)), scene_sha256=sha256_file(scene),
                        report="experiments/street-game-simulation/PEOPLE.md")
            launch_env["SIMULATION_SCENE"] = str(scene)
        station = "frontage" if storefront and meta["actors"]["episode"] == "fall" else kind
        profile = meta["profile"] = "config/" + station + "_go2.json"
        atomic_write_json(manifest, meta, ensure_ascii=False)
        if urbanverse:
            spawns = load_json(urbanverse / "manifest.json").get("spawn_sha256", {})
            expected = spawns.get(Path(profile).name)
            if not spawns and station == "urbanverse":
                expected = sha256_file(urbanverse / profile)
            if sha256_file(folder / profile) != expected:
                raise ValueError("街区出生位未核准或已变更，请重新检查支撑")
        if depth or route_control:
            # 出生位配置保持原样，单独派生带光学深度或路线控制参数的冻结配置。
            experiment = load_json(folder / profile)
            profile = meta["profile"] = "config/district_go2.json" if living else "config/storefront_go2.json"
            updated = dict(experiment)
            if depth:
                updated["rtx_camera_depth"] = True
            if route_control:
                updated["route_control"] = dict(route_control)
            atomic_write_json(folder / profile, updated, ensure_ascii=False)
            atomic_write_json(manifest, meta, ensure_ascii=False)
        launch = ["bash", "scripts/run_dynanav_native_exploration.sh", str(native),
                  "--scan-prefix", str(scan_prefix.resolve()), "--experiment-config", str(folder / profile)]
        if isaac_root:
            launch.extend(["--isaac-root", str(isaac_root.resolve())])
        if backend_pose:
            launch.append("--backend-pose")
        if operator_resolution_m is not None:
            launch.extend(["--operator-resolution-m", str(operator_resolution_m)])
        if lio_threads is not None:
            launch.extend(["--lio-threads", str(lio_threads)])
        if lio_cpu is not None:
            launch.extend(["--lio-cpu", str(lio_cpu)])
        overlay = imu_profile is not None or visual_levels is not None or visual_normals is not None
        if overlay:
            path, frozen = freeze_imu(folder, imu_profile, visual_levels=visual_levels, visual_normals=visual_normals)
            meta["imu_profile" if imu_profile is not None else "estimator_profile"] = frozen
            launch.extend(["--livo-config", str(path)])
            atomic_write_json(manifest, meta, ensure_ascii=False)
        from .living.telemetry import memory_samples

        with _record_estimates(folder, record_env, meta) if living else nullcontext():
            with memory_samples(private) if living else nullcontext():
                request = run_pair(folder, launch, launch_env, record_env, request_stop,
                                    depth=depth, lio_cpu=lio_cpu, agent_runner=agent_runner)
                if lio_cpu is not None:
                    meta["mapper_affinity_sha256"] = sha256_file(native / "observer/affinity.json")
        if overlay:
            effective = sha256_file(native / "configuration/fastlivo_livo.yaml")
            if effective != frozen["frozen_sha256"]:
                raise ValueError("实际前端配置与本次冻结配置不一致")
        if (folder / "embodied_agent_summary.json").is_file():
            meta["embodied_summary"] = "embodied_agent_summary.json"
        review = review_native_motion(native)
        atomic_write_json(private / "motion.json", review, ensure_ascii=False, indent=2)
        meta.update(motion_review="private/motion.json", go2_physics=True, status="auditing",
                    parking_confirmed=review["navigation"]["stopped_and_parked_reported"] is True,
                    terminal_failure=review["navigation"]["terminal_request_failure"],
                    stop_ack=review["stop_ack"])
        if patrol_until is not None:
            meta.update(patrol_termination(native / "capture", request, review))
        elif request_stop:
            meta.update(stop_request=request, observation_confirmed=confirmed_observation(request, review))
        output = subprocess.run([sys.executable, "-B", "scripts/audit_street_native_bag.py", str(folder)],
                                cwd=project_root(), env=record_env, capture_output=True, text=True)
        if not output.stdout.strip():
            raise RuntimeError(output.stderr)
        audit = json.loads(output.stdout)
        atomic_write_json(folder / "audit.json", audit, indent=2)
        complete = audit["complete"] and output.returncode == 0 and (not depth or DEPTH in audit["stamps"])
        meta.update(status="recorded" if complete else "incomplete_bag", audit="audit.json",
                    fast_livo_complete_scan=audit["stamps"][SCAN]["exact"] and not audit["payload_errors"],
                    native_os1=True, depth_published=audit["stamps"].get(DEPTH, {}).get("exact", False),
                    imu_hz=200, rgb_hz=10, lidar_hz=10, bag_complete=complete)
        if living and complete:
            meta["capture_seal"] = seal(folder)
            meta["status"] = "auditing"
            atomic_write_json(manifest, meta, ensure_ascii=False)
            meta["online_estimates_complete"] = _online_complete(folder, record_env, meta)
            meta["status"] = "recorded" if meta["online_estimates_complete"] else "incomplete_online_estimates"
        if meta["observation_only"] and not meta["observation_confirmed"]:
            meta["status"] = "incomplete_observation"
        print(meta["status"], flush=True)
        return meta["status"] == "recorded" and meta.get("patrol_stop_confirmed", True)
    except BaseException:
        meta.update(status="incomplete", error=traceback.format_exc())
        raise
    finally:
        with bounded_shutdown_signals():
            atomic_write_json(manifest, meta, ensure_ascii=False, indent=2, allow_nan=False)
