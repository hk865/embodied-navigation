"""只验收已归档的前视双联图。用同戳 MCAP 彩色像素与留存栅格重绘，不回写任何观测。"""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
import math
import re
import struct
from zipfile import ZIP_STORED

import numpy as np

from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.perception.street import GRID_SIDE
from embodied_navigation.perception.street_observer import DIRECTIONS, NS, TOPICS, coverage_counts, coverage_table
from embodied_navigation.visualization.street_bev import PANEL, front_and_bev
from ..rtx_audit import RGB


STAMPS = {"stamp_ns", "rgb_stamp_ns", "lio_cloud_stamp_ns", "lio_odometry_stamp_ns",
          "started_monotonic_ns", "first_arrival_monotonic_ns", "valid_until_monotonic_ns"}
BUNDLE = STAMPS | {"resolution_m", "front_bev_rgb", "local_occupancy", "coverage_counts"}
LATEST = {"stamp_ns", "started_monotonic_ns", "first_arrival_monotonic_ns",
          "valid_until_monotonic_ns", "stale", "coverage"}
COUNTERS = {"matched", "pending_groups", "superseded", "invalid_measurements", "rendered",
            "stale_at_render", "archive_written", "archive_retained"}
SUMMARY = COUNTERS | {"status", "elapsed_wall_s", "started_monotonic_ns", "ttl_ns", "streams",
                      "discarded_groups", "first_stamp_ns", "last_stamp_ns", "stale", "coverage"}
SCOPE = ("逐帧复核实际留存的双联图、原始彩色像素、三路消息头收据与栅格。"
         "七路原包不含去畸变云和雷惯位姿原文，无法独立重算栅格或验证未存档的瞬时观测。")


def _object(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("观测收据有重复键")
    return row


def _keys(row, names):
    if not isinstance(row, dict) or set(row) != names:
        raise ValueError("观测收据缺少必要字段或含非白名单字段")


def _count(value):
    if type(value) is not int or value < 0:
        raise ValueError("计数和纳秒时戳必须为非负整数")
    return value


def _seconds(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("观测时间须为非负有限秒")
    return value


def _coverage(table, frames):
    _keys(table, set(DIRECTIONS))
    counts = []
    for direction in DIRECTIONS:
        row = table[direction]
        _keys(row, {"ground", "obstacle", "unknown", "unknown_fraction"})
        counts.append([_count(row[k]) for k in ("unknown", "ground", "obstacle")])
        if row["unknown_fraction"] is not None:
            _seconds(row["unknown_fraction"])
        if sum(counts[-1]) != frames * GRID_SIDE**2 // 4:
            raise ValueError("四向格数与渲染帧数不符")
    result = np.asarray(counts, dtype=np.int64)
    if coverage_table(result) != table:
        raise ValueError("未知格比例与格数不符")
    return result


def _check_summary(row, latest):
    _keys(row, SUMMARY)
    _keys(latest, LATEST)
    if row["status"] not in ("duration", "sigint", "sigterm") or row["stale"] is not True or latest["stale"] is not True:
        raise ValueError("观测器尚未正常停机或最新帧未标过期")
    if (_count(row["started_monotonic_ns"]) != _count(latest["started_monotonic_ns"])
            or _count(row["ttl_ns"]) == 0):
        raise ValueError("输出目录含不同轮次或无效期限")
    for key in COUNTERS:
        _count(row[key])
    elapsed = _seconds(row["elapsed_wall_s"])
    rendered = row["rendered"]
    if (row["pending_groups"] != 0 or row["matched"] != rendered + row["superseded"] + row["invalid_measurements"]
            or row["stale_at_render"] > rendered or not row["archive_retained"] <= row["archive_written"] <= rendered
            or bool(row["archive_written"]) != bool(row["archive_retained"])):
        raise ValueError("配对数、渲染数、过期数或存档数不守恒")
    _keys(row["streams"], set(TOPICS))
    dropped = row["discarded_groups"]
    if not isinstance(dropped, dict) or set(dropped) - {"advanced", "capacity", "shutdown"}:
        raise ValueError("丢配原因未登记")
    groups = sum(_count(v) for v in dropped.values())
    unpaired = 0
    for info in row["streams"].values():
        _keys(info, {"received", "rejected_stamp", "unpaired", "silence_s", "longest_silence_s"})
        if (not _seconds(info["silence_s"]) <= _seconds(info["longest_silence_s"]) <= elapsed
                or _count(info["received"]) != row["matched"] + _count(info["rejected_stamp"]) + _count(info["unpaired"])
                or info["unpaired"] > groups):
            raise ValueError("各测量源的接收、拒收、静默或丢配统计不相容")
        unpaired += info["unpaired"]
    if not groups <= unpaired <= 2 * groups:
        raise ValueError("未配对的每组应包含一到两路消息")
    if rendered:
        a, b = _count(row["first_stamp_ns"]), _count(row["last_stamp_ns"])
        if a > b or (a == b) != (rendered == 1) or b != _count(latest["stamp_ns"]):
            raise ValueError("首尾观测时戳或索引不符")
        _count(latest["first_arrival_monotonic_ns"])
        _count(latest["valid_until_monotonic_ns"])
    elif any(v is not None for v in (row["first_stamp_ns"], row["last_stamp_ns"], latest["stamp_ns"],
                                      latest["first_arrival_monotonic_ns"], latest["valid_until_monotonic_ns"])):
        raise ValueError("空观测收据夹带时间索引")
    return _coverage(row["coverage"], rendered), _coverage(latest["coverage"], int(rendered > 0))


def _bundle(raw):
    """只允许观测器写出的纯数值表。重编码比对拦截附加成员、重复键、注释和尾随字节。"""
    with np.load(BytesIO(raw), allow_pickle=False) as arrays:
        if (len(arrays.files) != len(BUNDLE) or set(arrays.files) != BUNDLE
                or any(z.compress_type != ZIP_STORED for z in arrays.zip.infolist())):
            raise ValueError("双联帧字段不在只读观测白名单中")
        fields = dict(arrays)
    for key in STAMPS:
        if fields[key].shape or fields[key].dtype != np.int64 or fields[key].item() < 0:
            raise ValueError("双联帧的时间标量不是原始整数纳秒")
    scale, panel = fields["resolution_m"], fields["front_bev_rgb"]
    if (scale.shape or scale.dtype != np.float64 or scale.item() != .1
            or panel.shape != (PANEL, 2*PANEL, 3) or panel.dtype != np.uint8):
        raise ValueError("双联图分辨率、尺寸或通道不符")
    counts = fields["coverage_counts"]
    if counts.dtype != np.int64 or not np.array_equal(counts, coverage_counts(fields["local_occupancy"])):
        raise ValueError("双联图四向统计与三态格图不一致")
    encoded = BytesIO()
    np.savez(encoded, **fields)
    if encoded.getvalue() != raw:
        raise ValueError("双联帧含额外内容或非原生存档布局")
    return fields


def observer_inventory(folder):
    """逐份核对存留双联图，包含正式封存后新增或被替换的文件。"""
    if folder.resolve() != folder:
        raise ValueError("观测目录不能重定向到另一场次")
    if not folder.exists():
        return {}
    sample = folder / "samples"
    if not folder.is_dir() or sample.is_symlink() or not sample.is_dir():
        raise ValueError("传感器目录或采样目录不完整")
    result = {}
    for directory in (folder, sample):
        for path in directory.iterdir():
            if path == sample:
                continue
            if path.is_symlink() or not path.is_file():
                raise ValueError("观测目录含链接或未登记的子目录")
            if directory == sample and not re.fullmatch(r"(?:0|[1-9][0-9]*)\.npz", path.name):
                raise ValueError("存档必须以原始整数纳秒命名")
            result[str(path.relative_to(folder))] = sha256_file(path)
    if not {"latest.json", "summary.json"} <= result.keys():
        raise ValueError("启用旁路后缺少停机索引或收据")
    return result


class ObserverAudit:
    """按留存的时戳过滤原包，内存中仅保留小格图与双联图摘要。"""

    def __init__(self, run, verify_png):
        self.folder = root = run / "measured/egoview"
        self.files = observer_inventory(root)
        self.expected = {}
        self.required = set()
        self.rgb_count = 0
        if not self.files:
            return
        self.summary = row = json.loads((root / "summary.json").read_bytes(), object_pairs_hook=_object)
        latest = json.loads((root / "latest.json").read_bytes(), object_pairs_hook=_object)
        totals, last_counts = _check_summary(row, latest)
        samples = sorted((p for p in self.files if p.startswith("samples/")), key=lambda p: int(p[8:-4]))
        names = {"latest.json", "summary.json", *samples}
        if row["rendered"]:
            names.update(("latest.npz", "latest.png"))
        if self.files.keys() != names or len(samples) != row["archive_retained"]:
            raise ValueError("双联帧目录存在额外文件、缺件或保留数量不符")
        if not row["rendered"]:
            return
        first, last = row["first_stamp_ns"], row["last_stamp_ns"]
        self.required.add(first)
        if samples and (samples[0] == f"samples/{first}.npz") != (row["archive_written"] == len(samples)):
            raise ValueError("首个观测与采样淘汰计数不符")
        start = row["started_monotonic_ns"]
        previous = start
        for name in [*samples, "latest.npz"]:
            fields = _bundle((root / name).read_bytes())
            stamp = int(fields["stamp_ns"])
            if any(int(fields[k]) != stamp for k in ("rgb_stamp_ns", "lio_cloud_stamp_ns", "lio_odometry_stamp_ns")):
                raise ValueError("前视、雷惯去畸变云和雷惯位姿未按同一纳秒配对")
            arrival, until = (int(fields[k]) for k in ("first_arrival_monotonic_ns", "valid_until_monotonic_ns"))
            if (int(fields["started_monotonic_ns"]) != start or until - arrival != row["ttl_ns"]
                    or not previous <= arrival <= start + round(row["elapsed_wall_s"] * NS)):
                raise ValueError("样本的启动轮次、接收次序或过期期限不符")
            previous = arrival
            counts = fields["coverage_counts"]
            digest = sha256(fields["front_bev_rgb"].tobytes()).hexdigest()
            if name == "latest.npz":
                if (stamp != last or arrival != latest["first_arrival_monotonic_ns"]
                        or until != latest["valid_until_monotonic_ns"] or not np.array_equal(counts, last_counts)):
                    raise ValueError("最新观测与时间索引或四向统计不符")
                png = root / "latest.png"
                with png.open("rb") as source:
                    header = source.read(24)
                if len(header) != 24 or struct.unpack_from(">II", header, 16) != (2*PANEL, PANEL):
                    raise ValueError("最新双联预览图尺寸不符")
                verify_png(png, digest)
                if stamp in self.expected:
                    if self.files[name] != self.files[f"samples/{stamp}.npz"]:
                        raise ValueError("最新双联帧与同戳保留样本不一致")
                    continue
            elif not first <= stamp <= last or name != f"samples/{stamp}.npz":
                raise ValueError("保留样本跨界或原始时戳与文件名不符")
            self.expected[stamp] = (fields["local_occupancy"], digest)
            self.required.add(stamp)
            totals -= counts
        # 未留存的帧只能检查计数余量。若全部留存则四向每类计数必须逐项完全相等。
        if len(self.required) > row["rendered"] or np.any(totals < 0):
            raise ValueError("留存帧数或逐类格数超过整轮汇总")

    def check_rgb(self, stamp, message):
        """传入主验收器已核验过编码和坐标系的原始前视，左半幅按原视场缩放，右半幅重新着色。"""
        if not self.files:
            return
        self.rgb_count += 1
        self.required.discard(stamp)
        if stamp in self.expected:
            grid, digest = self.expected[stamp]
            rgb = np.frombuffer(message.data, np.uint8).reshape(message.height, message.width, 3)
            rebuilt = front_and_bev(rgb, grid, .1)
            if sha256(rebuilt.tobytes()).hexdigest() != digest:
                raise ValueError("重绘双联图与同戳原始前视或留存格图不一致")

    def finish(self):
        if self.files != observer_inventory(self.folder):
            raise ValueError("核验期间双联图或其封存清单发生变化")
        if not self.files:
            return dict(status="not_sampled", enabled=False, scope=SCOPE)
        row = self.summary
        rgb = row["streams"][RGB]
        if self.required or rgb["received"] - rgb["rejected_stamp"] > self.rgb_count:
            raise ValueError("原包中缺少观测依赖的彩色曝光")
        return dict(status="verified" if self.expected else "no_frames", enabled=True, scope=SCOPE,
                    stop=row["status"], rendered=row["rendered"], retained_samples=row["archive_retained"],
                    verified_unique_frames=len(self.expected), unretained_frames=row["rendered"] - len(self.expected),
                    first_stamp_ns=row["first_stamp_ns"], last_stamp_ns=row["last_stamp_ns"],
                    ttl_ns=row["ttl_ns"], files=self.files)
