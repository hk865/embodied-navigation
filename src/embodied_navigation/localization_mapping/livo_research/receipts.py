"""汇总运行收据、配置与算法对照。两套工作树可用同一入口核验。"""
import json
from pathlib import Path

from .rollup import digest
from .trajectory import identity

CORE_FILES = ("windows.csv", "aft_mapped_to_init.tum", "post_vio_odometry.tum",
              "updates.bin", "planes.bin", "ghost_events.csv")


def files(path):
    """按验证阶段读取实际的轨迹、树和提交点，保留第一次受检的强摘要。"""
    return {f: digest(path/f) for f in CORE_FILES if (path/f).is_file()}


def receipts(root):
    """只遍历一次运行的三层结果目录，避开源码和测试副本。"""
    for base in (root, root/"rebuilt", root/"strict"):
        for file in sorted(base.glob("*/*/*/receipt.json")):
            if file.parent.parent.name in ("Dynamic01", "Dynamic02", "Dynamic03",
                                            "Corridor02", "Hilti_Exp18"):
                yield file


def summary(root, file, check_map=False):
    folder = file.parent
    obj = json.loads(file.read_text())
    seq = folder.parent.name
    ros = "rate" in obj
    conf = obj.get("config", {})
    partial = (obj.get("seconds") if ros else conf["seconds"]) != 0
    info = dict(run=str(folder.relative_to(root)), sequence=seq, arm=folder.name,
                receipt=digest(file), ros=ros, partial=partial, complete=obj["complete"],
                cores=",".join(map(str, obj["cpu"])), domain=obj["domain"],
                binary=obj.get("exe", obj.get("binary")),
                library=obj.get("library_sha") if ros else obj["library"],
                rate=obj.get("rate"), applied=obj.get("applied"))
    if not obj["complete"]:
        return info
    if ros:
        info.update(template=obj["template"], delay_p99_ms=obj["lag_p99_ms"],
                    frames=obj.get("status"), input_sha=obj["input_sha"])
        for key in ("same_windows", "same_aft_mapped_to_init", "same_post_vio_odometry",
                    "same_serial_aft_mapped_to_init", "same_serial_post_vio_odometry"):
            info[key] = obj.get(key)
        ref = Path(obj["template"])
        for name, value in files(folder).items():
            info[name] = value
            info["serial_"+name] = digest(ref/name) == value if (ref/name).exists() else None
        # 收发一致只表示传输完整。必须同时核对全段窗口、双轨迹、写图和树。
        required = CORE_FILES if (ref/"ghost_events.csv").is_file() else CORE_FILES[:5]
        info["serial_equivalent"] = (not partial and all(info.get("serial_"+k) for k in required))
    else:
        identity(folder)
        info.update(calib=obj["calib"], config=obj["frontend"], input=obj["data"],
                    windows=obj["windows"], frames=obj["post_vio_odometry"]["n"],
                    fed_images=obj["input"]["image"], fed_lidar=obj["input"]["lidar"],
                    exit_code=obj["code"])
        if check_map:
            info.update(files(folder))
    return info


def validate_settings(row, arm, cpu, extra=None):
    """核对本轮主机核型和实际干预，避免用目录名替代配置。"""
    cores = set(row["cpu"])
    expected = set(range(8) if cpu == "P" else range(8, 20))
    if cpu not in ("P", "E") or not cores or not cores <= expected:
        raise ValueError(f"unexpected core group {cpu} {cores}")
    config = row["config"]
    if not row["complete"] or row["arm"] != arm or config["seconds"] != 0 or not config["record"]:
        raise ValueError(f"short, failed or incorrect arm {arm}")
    params = {k: v for k, v in config.items() if k not in ("mcap", "seconds", "record")}
    if config["mcap"] != row["data"]:
        raise ValueError("different MCAP")
    if arm != "ref":
        actual = f'{int(params.pop("support"))}{params.pop("dynamic")}{"OGWM"[params.pop("visual")]}'
        if actual != arm or params.pop("map_stride") != 1:
            raise ValueError(f"unexpected settings {arm} {actual}")
        if params.pop("uncertain") != .25 or params.pop("fraction") != .65:
            raise ValueError(f"unexpected budget {arm}")
    if params != (extra or {}):
        raise ValueError(f"unexpected overlay {params}")


def verified_run(folder, cpu, extra=None, events=True):
    """只有完整的全程串行回放可作干预对照。"""
    row = json.loads((folder/"receipt.json").read_text())
    validate_settings(row, folder.name, cpu, extra)
    expected = CORE_FILES if events else CORE_FILES[:5]
    if folder.name != "ref":
        for key in expected:
            if not (folder/key).is_file() or not (folder/key).stat().st_size:
                raise ValueError(f"missing output {folder/key}")
    return identity(folder)
