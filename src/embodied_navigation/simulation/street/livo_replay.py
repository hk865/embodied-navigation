"""通过原生只读观察器回放已核验的扫描包。仅发布完整扫描、惯性、图像和原始时钟。"""

from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import traceback

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.project import data_root, project_root
from .launch import check_volume, freeze, interrupt
from .native import _available, recorder_environment
from .rtx_audit import CLOCK, IMU, RGB, SCAN, LIDAR

NAMESPACE = "/dynanav/rtx_livo"
CLOUD = NAMESPACE + "/cloud_registered_full"
ODOM = NAMESPACE + "/aft_mapped_to_init"
POSE = NAMESPACE + "/post_vio_odometry"
STATUS = POSE + "_status"
INPUTS = [CLOCK, IMU, RGB, SCAN]
OUTPUTS = [CLOUD, ODOM, POSE, STATUS]


@contextmanager
def _child(command, log, env, sig):
    """各原生工具各自管理子进程。只通知本次新启动的进程，并等待其清理收据。"""
    with log.open("x") as stream:
        process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   cwd=project_root(), start_new_session=True)
        try:
            yield process
        finally:
            if process.poll() is None:
                process.send_signal(sig)
            process.wait()


def _live(*children):
    if any(child.poll() is not None for child in children):
        raise RuntimeError("录包或前端提前退出，请检查进程日志")


def packet_order(messages):
    """保留全部 CDR、消息头、时钟与原有次序，只在接收墙钟索引上把相邻大包分开。"""
    previous = last_large = 0
    for topic, data, received in messages:
        stamp = max(previous, received)
        if topic in (SCAN, RGB):
            stamp = max(stamp, last_large + 15_000_000)
            last_large = stamp
        yield topic, data, stamp, stamp - received
        previous = stamp + 1


def _indexed(source, folder, audit):
    """原生一批可能连续吐出两次完整扫描。回放前只调整副本的调度索引，逐条复查字节与次序。"""
    import rosbag2_py as bag

    def rows(reader):
        while reader.has_next():
            yield reader.read_next()

    def open_bag(path):
        reader = bag.SequentialReader()
        reader.open(bag.StorageOptions(uri=str(path), storage_id="mcap"), bag.ConverterOptions())
        reader.set_filter(bag.StorageFilter(topics=INPUTS))
        return reader

    target = folder / "inputs"
    reader = open_bag(source / "sensors")
    writer = bag.SequentialWriter()
    writer.open(bag.StorageOptions(uri=str(target), storage_id="mcap",
                                  storage_config_uri=str(folder / "config/recording.yaml")), bag.ConverterOptions())
    counts = dict.fromkeys(INPUTS, 0)
    max_delay = 0
    checks = []
    try:
        for item in reader.get_all_topics_and_types():
            if item.name in counts:
                writer.create_topic(item)
        for name, data, stamp, delay in packet_order(rows(reader)):
            writer.write(name, data, stamp)
            max_delay = max(max_delay, delay)
            counts[name] += 1
            checks.append((name, stamp, sha256(data).digest()))
    finally:
        reader.close()
        writer.close()
    back = open_bag(target)
    try:
        if (counts != {k: audit["stamps"][k]["received"] for k in counts} or
                checks != [(key, t, sha256(data).digest()) for key, data, t in rows(back)]):
            raise RuntimeError("回放索引与源消息字节或顺序不符")
    finally:
        back.close()
    return dict(counts=counts, max_receive_delay_ns=max_delay, same_order_and_bytes=True)


def _play(folder, domain, prefix, meta):
    local = dict(ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST", ROS_LOG_DIR=str(folder / "ros_logs"))
    clock = dict(os.environ, ROS_DOMAIN_ID=str(domain), RMW_IMPLEMENTATION="rmw_fastrtps_cpp",
                 FASTDDS_BUILTIN_TRANSPORTS="UDPv4", **local)
    env = dict(recorder_environment(domain, prefix), **local)
    player = dict(env)
    player.pop("FASTRTPS_DEFAULT_PROFILES_FILE", None)
    # 播放器遇到未注册的自定义消息只警告并跳过。提前核对包路径，避免缺扫描时图像队列溢出。
    package = subprocess.check_output(["ros2", "pkg", "prefix", "dynanav_sensor_msgs"], env=player, text=True)
    if Path(package.strip()).resolve() != (prefix / "install/ros").resolve():
        raise RuntimeError("播放进程没有使用指定的完整扫描消息包")
    observer = folder / "observer"
    frontend = ["bash", "scripts/run_dynanav_lio.sh", "--mode", "livo", "--binary-prefix", str(prefix),
                "--config-dir", str(folder / "config"), "--capture-result", str(folder / "config/camera.json"),
                "--observer-namespace", NAMESPACE, "--output-dir", str(observer), "--lidar-topic", LIDAR,
                "--parameter-override", str(folder / "config/handoff.yaml")]
    record = ["ros2", "bag", "record", "--disable-keyboard-controls", "--max-cache-size", "134217728",
              "-s", "mcap", "--storage-config-file", str(folder / "config/recording.yaml"),
              "-o", str(folder / "estimates"), "--topics", *OUTPUTS]
    play = ["ros2", "bag", "play", str(folder / "inputs"), "--disable-keyboard-controls",
            "--delay", "2", "--read-ahead-queue-size", "256", "--topics", *INPUTS]
    meta.update(commands=[frontend, record, play])
    with _child(frontend, folder / "observer.log", clock, signal.SIGTERM) as mapper:
        deadline = time.monotonic() + 30
        while not (observer / "ready.json").is_file():
            _live(mapper)
            if time.monotonic() > deadline:
                raise RuntimeError("原生前端未就绪")
            time.sleep(0.1)
        launch = load_json(observer / "launch.json")
        if (launch["ground_truth_input"] or launch["navigation_command_output"]
                or {launch["clock_input"], *launch["sensor_inputs"]} != set(INPUTS)):
            raise ValueError("原生前端订阅与只读回放不符")
        with _child(record, folder / "recorder.log", env, signal.SIGINT) as writer:
            with _child(play, folder / "player.log", player, signal.SIGINT) as reader:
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
    atomic_write_json(config / "camera.json", dict(sensor_installation=calibration), allow_nan=False)
    (config / "handoff.yaml").write_text(
        "/**:\n  ros__parameters:\n    common:\n      same_pair_vio_handoff: true\n      complete_scan_watermark: true\n")
    return {k: old[k] for k in ("core_sha256", "runner_sha256", "parameter_sha256", "camera_config_sha256")}


def replay(source: Path, domain: int, prefix: Path):
    signal.signal(signal.SIGTERM, interrupt)
    root = data_root()
    runs = root / "runs/street-game-simulation"
    source = source.resolve()
    source.relative_to(runs)
    _available(domain)
    ref = load_json(source / "manifest.json")
    audit = load_json(source / "audit.json")
    if (ref["status"] != "recorded" or not ref.get("native_os1") or not audit["complete"]
            or not all(t in audit["stamps"] for t in INPUTS)):
        raise ValueError("只接受完整封存的原生传感器包")
    files = {p.name: dict(bytes=p.stat().st_size, sha256=sha256_file(p)) for p in (source / "sensors").glob("*.mcap")}
    if not files or files != audit["files"]:
        raise ValueError("原始录包已改变")
    check_volume(root, 2 * 1024**3 + audit["stamps"][RGB]["received"] * 4 * 1024**2)
    folder = runs / datetime.now(timezone.utc).strftime("replay-%Y%m%dT%H%M%S.%fZ")
    folder.mkdir()
    print(folder, flush=True)
    manifest = folder / "manifest.json"
    meta = freeze(folder)
    meta.update(source_bag=source.name + "/sensors", source_commit=ref["commit"], files=files,
                calibration="config/camera.json", ground_truth=None, ros_domain_id=domain, sensors=INPUTS,
                estimates="estimates/", clock="仅调整副本的接收墙钟间隔，消息头和时钟保留原生仿真纳秒",
                frames="原生 LIO 同戳云和位姿，后视觉位姿与状态只作独立核查")
    atomic_write_json(manifest, meta, ensure_ascii=False)
    try:
        meta["original"] = _freeze_input(source, folder / "config")
        meta["index"] = _indexed(source, folder, audit)
        _play(folder, domain, prefix.resolve(), meta)
        meta["status"] = "played"
    except BaseException:
        meta.update(status="incomplete", error=traceback.format_exc())
        raise
    finally:
        atomic_write_json(manifest, meta, ensure_ascii=False, indent=2)
    return folder
