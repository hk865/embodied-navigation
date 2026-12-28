"""与控制、仿真及 ROS 完全分离的显存采样。只记录整卡与本场 Kit 进程。"""

from __future__ import annotations

from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import threading

from embodied_navigation.common.runtime_io import atomic_write_json, load_json


def _query(fields, format_):
    return subprocess.check_output(["nvidia-smi", "--query-" + fields, "--format=" + format_],
                                   text=True, stderr=subprocess.STDOUT, timeout=3)


def measured_mib(pid, output):
    """仅接收渲染进程自己的整数显存计数。驱动缺测或跨多卡时不冒充单卡测量。"""
    hits = [r[1].strip() for r in csv.reader(output.splitlines()) if len(r) == 2 and r[0].strip() == str(pid)]
    return int(hits[0]) if len(hits) == 1 and hits[0].isdigit() else None


def _collect(folder, stop):
    record = dict(samples=0, process_samples=0, errors=0, interval_s=1., source="nvidia-smi")
    marker = folder / "renderer.json"
    pid = None
    try:
        with (folder / "gpu.csv").open("x", buffering=1) as board, (
                folder / "gpu_process.csv").open("x", buffering=1) as process:
            process.write("UTC,pid,used_memory_mib\n")
            while not stop.is_set():
                try:
                    sample = _query("gpu=timestamp,memory.used,memory.free,utilization.gpu,power.draw",
                                    "csv" if record["samples"] == 0 else "csv,noheader")
                    if len(sample.splitlines()) != 1 + int(record["samples"] == 0):
                        record["unavailable"] = "本次采样只核查单卡，驱动返回行数不匹配"
                        break
                    board.write(sample)
                    record["samples"] += 1
                    if pid is None and marker.exists():
                        pid = load_json(marker)["process_id"]
                    if pid is not None:
                        rows = _query("compute-apps=pid,used_memory", "csv,noheader,nounits")
                        usage = measured_mib(pid, rows)
                        if usage is not None:
                            utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                            process.write(f"{utc},{pid},{usage}\n")
                            record["process_samples"] += 1
                except (OSError, subprocess.SubprocessError) as exc:
                    record["errors"] += 1
                    record["last_error"] = type(exc).__name__
                    if isinstance(exc, FileNotFoundError):
                        break
                stop.wait(record["interval_s"])
    finally:
        atomic_write_json(folder / "gpu_sampling.json", record, ensure_ascii=False)


@contextmanager
def memory_samples(folder: Path):
    """在启动器进程采样，不在高频物理线程等待驱动。观测失败不干预控制。"""
    stop = threading.Event()
    worker = threading.Thread(target=_collect, args=(folder, stop), daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()
