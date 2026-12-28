"""通过原生只读观察器回放已核验的扫描包。仅发布完整扫描、惯性、图像和原始时钟。"""

from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import traceback

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.project import data_root
from .launch import check_volume, freeze, interrupt, managed_child
from .livo_affinity import record_affinity, require_cpu
from .native import require_free_domain, recorder_environment
from .livo_integrity import input_evidence, online_receipt, runtime_checks, source_receipt
from .livo_review import bag_index, review
from .rtx_audit import CLOCK, IMU, RGB, SCAN, LIDAR, NAMESPACE, LIO_CLOUD, LIO_ODOMETRY, POST_VIO, POST_STATUS

INPUTS = [CLOCK, IMU, RGB, SCAN]
OUTPUTS = [LIO_CLOUD, LIO_ODOMETRY, POST_VIO, POST_STATUS]


def _live(*children):
    if any(child.poll() is not None for child in children):
        raise RuntimeError("录包或前端提前退出，请检查进程日志")


def _playback_environments(folder, domain, prefix, lio_threads=None):
    # 本机发现模式会隐式加回默认共享内存传输。显式用冻结的本机回环配置，不改变系统或原生在线配置。
    local = dict(ROS_AUTOMATIC_DISCOVERY_RANGE="SYSTEM_DEFAULT", ROS_LOG_DIR=str(folder / "ros_logs"),
                 FASTRTPS_DEFAULT_PROFILES_FILE=str(folder / "config/replay_local.xml"))
    clock = dict(os.environ, ROS_DOMAIN_ID=str(domain), RMW_IMPLEMENTATION="rmw_fastrtps_cpp",
                 FASTDDS_BUILTIN_TRANSPORTS="UDPv4", **local)
    env = dict(recorder_environment(domain, prefix), **local)
    if lio_threads is not None:
        if type(lio_threads) is not int or lio_threads < 1:
            raise ValueError("原始前端线程上限无效")
        # 资源上限与源采集一致。不得改动播放器、记录进程、机器人策略或估计器参数。
        for name in ("OMP_THREAD_LIMIT", "OMP_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
            clock[name] = str(lio_threads)
    return clock, env


def _play(source, folder, domain, prefix, meta):
    clock, env = _playback_environments(folder, domain, prefix, meta["lio_threads"])
    # 播放器遇到未注册的自定义消息只警告并跳过。提前核对包路径，避免缺扫描时图像队列溢出。
    package = subprocess.check_output(["ros2", "pkg", "prefix", "dynanav_sensor_msgs"], env=env, text=True)
    if Path(package.strip()).resolve() != (prefix / "install/ros").resolve():
        raise RuntimeError("播放进程没有使用指定的完整扫描消息包")
    observer = folder / "observer"
    frontend = ["bash", "scripts/run_dynanav_lio.sh", "--mode", "livo", "--binary-prefix", str(prefix),
                "--config-dir", str(folder / "config"), "--capture-result", str(folder / "config/camera.json"),
                "--observer-namespace", NAMESPACE, "--output-dir", str(observer), "--lidar-topic", LIDAR,
                "--parameter-override", str(folder / "config/handoff.yaml")]
    if meta.get("lio_cpu") is not None:
        frontend.extend(["--mapper-cpu", str(meta["lio_cpu"])])
    record = ["ros2", "bag", "record", "--disable-keyboard-controls", "--max-cache-size", "134217728",
              "-s", "mcap", "--storage-config-file", str(folder / "config/recording.yaml"),
              "-o", str(folder / "estimates"), "--topics", *OUTPUTS]
    play = ["ros2", "bag", "play", str(source / "sensors"), "--disable-keyboard-controls",
            "--delay", "2", "--read-ahead-queue-size", "256", "--topics", *INPUTS]
    meta.update(commands=[frontend, record, play])
    with managed_child(frontend, folder / "observer.log", clock, signal.SIGTERM) as mapper:
        deadline = time.monotonic() + 30
        while not (observer / "ready.json").is_file():
            _live(mapper)
            if time.monotonic() > deadline:
                raise RuntimeError("原生前端未就绪")
            time.sleep(0.1)
        launch = load_json(observer / "launch.json")
        if meta.get("lio_cpu") is not None:
            record_affinity(observer, meta["lio_cpu"])
        if (launch["ground_truth_input"] or launch["navigation_command_output"]
                or {launch["clock_input"], *launch["sensor_inputs"]} != set(INPUTS)):
            raise ValueError("原生前端订阅与只读回放不符")
        old = load_json(source / "native/observer/launch.json")
        meta["same_runtime"] = runtime_checks(old, launch)
        with managed_child(record, folder / "recorder.log", env, signal.SIGINT) as writer:
            with managed_child(play, folder / "player.log", env, signal.SIGINT) as reader:
                while reader.poll() is None:
                    _live(mapper, writer)
                    time.sleep(0.1)
                if reader.returncode:
                    raise RuntimeError("回放失败，请检查 player.log")
            # 回放结束后排空接收队列，结束时戳由独立逐帧审核确认。
            time.sleep(2)
            _live(mapper, writer)
    meta.update(exit_codes=dict(observer=mapper.returncode, player=reader.returncode, recorder=writer.returncode))
    stop = load_json(observer / "shutdown.json")
    if writer.returncode or mapper.returncode != 143 or stop["state"] != "stopped":
        raise RuntimeError("录包或前端未按预期退出")


def _freeze_input(source, config):
    """仅读五项安装标定，禁止将包括真值轨迹在内的整份采集结果传给前端。"""
    native = source / "native"
    old = load_json(native / "observer/launch.json")
    for name in ("fastlivo_livo.yaml", "fastlivo_rtx_os1_32.yaml", "camera_rgbd.yaml"):
        shutil.copyfile(native / "configuration" / name, config / name)
    sensors = old["camera_calibration"]["selected_fields"]
    calibration = {k: sensors[k] for k in ("camera_optical_R_from_IMU", "camera_optical_translation_from_IMU",
                                          "camera_intrinsics", "camera_translation_in_base", "imu_translation_in_base")}
    installed = load_json(native / "capture/result.json")["sensor_installation"]
    if any(installed[k] != v for k, v in calibration.items()):
        raise ValueError("在线前端使用的标定与实际安装有差异")
    atomic_write_json(config / "camera.json", dict(sensor_installation=calibration), allow_nan=False)
    (config / "handoff.yaml").write_text(
        "/**:\n  ros__parameters:\n    common:\n      same_pair_vio_handoff: true\n      complete_scan_watermark: true\n")
    return {k: old[k] for k in ("core_sha256", "runner_sha256", "parameter_sha256", "camera_config_sha256")}


def replay_budget(camera_frames, *, indexed_views=False):
    """实录 1581 对的四路估计与索引单帧未压缩峰值 1290658 字节。索引模式按 2 MiB 估并另留 2 GiB。"""
    return 2 * 1024**3 + camera_frames * (2 if indexed_views else 4) * 1024**2


def replay(source: Path, domain: int, prefix: Path, *, indexed_views=False):
    signal.signal(signal.SIGTERM, interrupt)
    root = data_root()
    runs = root / "runs/street-game-simulation"
    source = source.resolve()
    source.relative_to(runs)
    require_free_domain(domain)
    ref = load_json(source / "manifest.json")
    require_cpu(ref.get("lio_cpu"))
    if ref.get("lio_cpu") is not None:
        if sha256_file(source / "native/observer/affinity.json") != ref["mapper_affinity_sha256"]:
            raise ValueError("在线前端亲和性收据被改动")
    audit = load_json(source / "audit.json")
    if (ref["status"] != "recorded" or not ref.get("native_os1") or not audit["complete"]
            or not all(t in audit["stamps"] for t in INPUTS)):
        raise ValueError("只接受完整封存的原生传感器包")
    online_receipt(source, ref)
    source_index = bag_index(source / "sensors")
    files = {p.name: dict(bytes=p.stat().st_size, sha256=sha256_file(p)) for p in (source / "sensors").glob("*.mcap")}
    if not files or files != audit["files"]:
        raise ValueError("原始录包已改变")
    check_volume(root, replay_budget(audit["stamps"][RGB]["received"], indexed_views=indexed_views))
    folder = runs / datetime.now(timezone.utc).strftime("replay-%Y%m%dT%H%M%S.%fZ")
    folder.mkdir()
    print(folder, flush=True)
    manifest = folder / "manifest.json"
    meta = freeze(folder)
    meta.update(source_bag=source.name + "/sensors", source_commit=ref["commit"], files=files,
                source_receipt=source_receipt(source), sensor_metadata_sha256=source_index,
                calibration="config/camera.json", ground_truth=None, ros_domain_id=domain, sensors=INPUTS,
                estimates="estimates/", lio_threads=ref.get("lio_threads"), lio_cpu=ref.get("lio_cpu"),
                clock="回放索引是原采集墙钟，消息头和时钟保留原生仿真纳秒",
                frames="原生 LIO 同戳云和位姿，后视觉位姿与状态只作独立核查")
    atomic_write_json(manifest, meta, ensure_ascii=False)
    try:
        meta["original"] = _freeze_input(source, folder / "config")
        _play(source, folder, domain, prefix.resolve(), meta)
        meta["comparison"] = review(source, folder, audit, indexed_views=indexed_views)
        evidence = input_evidence(source / "native", folder)
        meta.update(status="replayed", fast_livo_complete_scan=True, input_evidence=evidence,
                    same_input_comparable=evidence["same_input_comparable"])
    except BaseException:
        meta.update(status="incomplete", error=traceback.format_exc())
        raise
    finally:
        atomic_write_json(manifest, meta, ensure_ascii=False, indent=2)
    return folder
