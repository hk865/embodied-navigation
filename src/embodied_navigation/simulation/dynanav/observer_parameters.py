"""解析 DynaNav 原生观测器的 ROS 覆盖参数，保护采集标定和发布契约。"""

from dataclasses import dataclass, field


@dataclass
class ObserverParameters:
    """汇总观测进程的参数冲突、整扫交接、时间水位与归档预算。"""
    conflicts: list[str] = field(default_factory=list)
    handoff: bool = False
    watermark: bool = False
    reconstruction_frames: int = 0
    snapshot_directory: str = ""

    def archive_errors(self, core_bytes):
        """请求独立归档时，旧二进制会忽略陌生参数，必须在启动前报告。"""
        errors = []
        if self.reconstruction_frames:
            if not self.snapshot_directory:
                errors.append("Reconstruction archive requires backend.snapshot_directory")
            if b"backend.reconstruction_frames" not in core_bytes:
                errors.append("Selected core lacks backend.reconstruction_frames. Rebuild the native core.")
        return errors


def _flatten(values, prefix=""):
    for name, value in values.items():
        key = prefix + str(name)
        if isinstance(value, dict):
            yield from _flatten(value, key + ".")
        else:
            yield key, value


def _blocks(values):
    if isinstance(values, dict):
        for name, value in values.items():
            if name == "ros__parameters" and isinstance(value, dict):
                yield value
            else:
                yield from _blocks(value)


def observer_parameters(override, mode, sensor_values, calibration, post_vio_enabled):
    """标定、话题和时间基准来自实际采集，调度参数与独立重建归档可显式指定。"""
    result = ObserverParameters(handoff=sensor_values.get("common", {}).get("same_pair_vio_handoff", False))
    if override is None:
        return result
    import yaml

    blocks = list(_blocks(yaml.safe_load(override.read_text())))
    if not blocks:
        raise ValueError("Override requires a ROS ros__parameters mapping")
    fixed = {"common.img_en": int(mode == "livo"), "common.allow_lio_only": mode == "lio",
             "common.lidar_en": 1, "common.use_gps": False,
             "common.lid_topic": "/dynanav/lidar_static", "common.imu_topic": "/dynanav/imu",
             "use_sim_time": True, "publish.post_vio_odometry_en": post_vio_enabled}
    if mode == "livo":
        fixed["common.img_topic"] = "/dynanav/camera"
        fixed.update({k: v for k, v in calibration.items() if k != "extrin_calib"})
        fixed.update({"extrin_calib." + k: v for k, v in calibration["extrin_calib"].items()})
    fixed.update(_flatten(sensor_values))
    fixed.pop("common.same_pair_vio_handoff", None)
    for block in blocks:
        for name, value in _flatten(block):
            if name == "backend.reconstruction_frames":
                if type(value) is not int or value < 0:
                    raise ValueError("backend.reconstruction_frames must be a nonnegative integer")
                result.reconstruction_frames = value
            elif name == "backend.snapshot_directory":
                result.snapshot_directory = value
            elif name in ("common.complete_scan_watermark", "common.same_pair_vio_handoff"):
                if type(value) is not bool:
                    raise ValueError(f"{name} must be a boolean")
                if name == "common.complete_scan_watermark":
                    result.watermark = value
                else:
                    result.handoff = value
            if name in fixed and value != fixed[name]:
                result.conflicts.append(name)
    return result
