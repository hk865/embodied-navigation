"""专用服务器生命周期、输入冻结与逐集收据。"""

from contextlib import ExitStack, contextmanager, suppress
from datetime import datetime, timezone
from importlib import import_module
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback

from embodied_navigation.common.runtime_io import atomic_write_json, bounded_shutdown_signals, load_json, sha256_file
from embodied_navigation.project import data_root, project_root


def git(*args):
    return subprocess.check_output(["git", *args], cwd=project_root(), text=True).rstrip("\n")


def check_volume(directory, required=2 * 1024**3):
    """数据卷意外卸载时，避免把录包写入同名的系统盘目录。"""
    target = subprocess.check_output(["findmnt", "-n", "-o", "TARGET", "-T", directory], text=True).strip()
    subprocess.run(["df", "-h", directory], check=True)
    if target == "/" or directory.stat().st_dev == Path.home().stat().st_dev:
        raise RuntimeError("请核对项目数据卷挂载点")
    if shutil.disk_usage(directory).free < required:
        raise RuntimeError(f"录包和调试图要求至少 {required / 1024**3:.2f} GiB 可用空间")


def _stop_child(process, sig, grace_s):
    """仅通知本次启动的子进程。正常刷盘有上限，升级信号后无论退出码都不作成功。"""
    if process.poll() is not None:
        return
    if sig is not None:
        process.send_signal(sig)
    try:
        process.wait(timeout=grace_s)
    except subprocess.TimeoutExpired as exc:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        raise RuntimeError("录包或回放子进程未在宽限期内完成收尾") from exc


@contextmanager
def managed_child(command, log, env, sig, *, grace_s=30):
    """各原生工具各自管理子进程。只通知本次新启动的进程，并等待其清理收据。"""
    with log.open("x") as stream:
        process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   cwd=project_root(), start_new_session=True)
        try:
            yield process
        except BaseException as original:
            # 首次中止必须传给调用方，第二次信号不能抢在子进程刷盘前打断清理。
            with bounded_shutdown_signals():
                try:
                    _stop_child(process, sig, grace_s)
                except Exception as cleanup:
                    raise original from cleanup
            raise
        else:
            try:
                _stop_child(process, sig, grace_s)
            except KeyboardInterrupt:
                # 已在刷盘时不再补发一次中止信号，仍须把首个中止通知上层。
                with bounded_shutdown_signals():
                    _stop_child(process, None, grace_s)
                raise


@contextmanager
def dedicated_server(root, port, logfile):
    """只管理本进程新建的进程组，端口冲突时不连接已有仿真。"""
    for number in range(port, port + 3):
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("", number))
    cmd = [
        # 客户端原生扩展若异常中止，仍由内核回收本次专用服务器。
        "setpriv", "--pdeathsig", "KILL", "./CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping",
        "CarlaUE4", "-RenderOffScreen", "-nosound", "-unattended",
        "-quality-level=Epic", f"-carla-rpc-port={port}", f"-carla-streaming-port={port + 1}",
        f"-carla-secondary-port={port + 2}",
    ]
    with logfile.open("w") as stream:
        proc = subprocess.Popen(cmd, cwd=root, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            import carla
            # UE 加载地图期间首次连接可被拒。失败的客户端可能不再重连。
            deadline = time.monotonic() + 120
            while proc.poll() is None:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=1):
                        pass
                    client = carla.Client("127.0.0.1", port, 4)
                    client.set_timeout(5.0)
                    server = client.get_server_version()
                    break
                except (OSError, RuntimeError):
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.5)
            else:
                raise RuntimeError(f"服务器在握手前退出，请检查 {logfile}")
            client.set_timeout(90.0)
            if server != client.get_client_version() or not server.startswith("0.9.16"):
                raise RuntimeError(f"版本不符 {server} / {client.get_client_version()}")
            yield client
        finally:
            # 主进程可能先于附属进程退出，按本次新建的组回收。
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
                deadline = time.monotonic() + 12
                while time.monotonic() < deadline:
                    proc.poll()
                    os.killpg(proc.pid, 0)
                    time.sleep(0.1)
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def validate_scenario(config, case):
    """冻结后检查同一份剧本契约，社区路线单独按折线子定义校验。"""
    from jsonschema import Draft202012Validator

    schema = load_json(config / "scenario.schema.json")
    Draft202012Validator(schema).validate(case)
    if case["stage"] == "community":
        Draft202012Validator(schema["$defs"]["sidewalk"]).validate(load_json(config / case["sidewalk"]))


def freeze(directory):
    """记录实际代码差异，包含尚未加入 Git 的样板文件。"""
    src = project_root()
    config = src / "configs/simulation/street"
    shutil.copytree(config, directory / "config")
    changes = git("status", "--porcelain", "-uall")
    if changes:
        (directory / "source.diff").write_text(git("diff", "--binary", "HEAD") + "\n")
        for name in git("ls-files", "--others", "--exclude-standard").splitlines():
            if name.startswith(("scripts/run_street_", "src/embodied_navigation/simulation/street/",
                                "src/embodied_navigation/visualization/street_monitor", "tests/unit/test_street_",
                                "experiments/street-game-simulation/")):
                dest = directory / "untracked" / name
                dest.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(src / name, dest)
    return {
        "branch": git("branch", "--show-current"), "commit": git("rev-parse", "HEAD"),
        "changes": changes, "status": "starting", "source_bag": None, "backup": None,
        "reproduce": [sys.executable, *sys.argv], "config": "config/",
        "report": "experiments/street-game-simulation/ARCHITECTURE.md",
        "ground_truth": "private/actors.jsonl", "sensors": "bag/",
        "clock": "CARLA 仿真秒，消息与包时间均为采样时刻，剧本以首帧为零",
        "frames": "私有轨迹为 UE 世界米制左手系，传感器共心，雷达与惯导前左上，相机光学右下前",
        "fast_livo_complete_scan": False, "go2_physics": False,
    }


def interrupt(signum, frame):
    raise KeyboardInterrupt


def run(port, episodes, preview):
    from .capture import capture
    from .scene import validate_sample

    base = data_root()
    assets = base / "runtime_assets/street"
    sys.path.insert(0, str(assets / "client"))

    signal.signal(signal.SIGTERM, interrupt)
    with ExitStack() as stack:
        for index in range(episodes):
            check_volume(base)
            run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            directory = base / "runs/street-game-simulation" / run_id
            directory.mkdir(parents=True)
            print(directory, flush=True)
            receipt = freeze(directory)
            manifest = directory / "manifest.json"
            atomic_write_json(manifest, receipt)
            try:
                config = directory / "config"
                case = load_json(config / "corner.json")
                validate_scenario(config, case)
                cfg = load_json(config / "capture.json")
                validate_sample(case, cfg)
                if index == 0:
                    # 启动大场景前检查原生依赖，避免无录包能力却占用显存。
                    for module in ("carla", "rclpy.serialization", "rosbag2_py", "sensor_msgs.msg",
                                   "rosgraph_msgs.msg", "cv2", "PIL.ImageFont"):
                        import_module(module)
                    if not os.access(assets / "carla/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping", os.X_OK):
                        raise FileNotFoundError("缺少 CARLA 发行包，请按街道实验文档准备数据卷")
                    server_log = directory / "server.log"
                    client = stack.enter_context(dedicated_server(assets / "carla", port, server_log))
                receipt.update(server_log=str(server_log), server=client.get_server_version())
                receipt.update(capture(client, case, cfg, directory, preview))
                receipt["bag_sha256"] = sha256_file(next((directory / "bag").glob("*.mcap")))
                receipt["status"] = "passed"
                print(receipt["metrics"], flush=True)
            except BaseException:
                receipt.update(status="incomplete", error=traceback.format_exc())
                raise
            finally:
                atomic_write_json(manifest, receipt, ensure_ascii=False, indent=2, allow_nan=False)
