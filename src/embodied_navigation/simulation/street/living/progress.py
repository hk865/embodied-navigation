"""仅在封存后关联运动回执、估计与人审图表。物理路径、操作员任务和感知面积分别统计。"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from embodied_navigation.common.runtime_io import load_json, sha256_file
from ..rtx_audit import LIO_CLOUD, LIO_ODOMETRY, source_rows


def _sheets(run, path):
    """只从正式客户端导出的同源摘要取计数，不从视图空白、轨迹宽度或多高度相加推断地面。"""
    if path.resolve() != path:
        return None
    data = load_json(path)
    if (data.get("ground_truth_used") is not False or data.get("pose_source") != "lio_estimate"
            or data.get("cloud_topic") != LIO_CLOUD or data.get("odometry_topic") != LIO_ODOMETRY):
        return None
    frame = data.get("last_frame") or {}
    pair = frame.get("pair_contract") or {}
    stamp = pair.get("reference_stamp_ns")
    if (pair.get("stage") != "LIO" or not isinstance(stamp, int)
            or stamp != pair.get("cloud_stamp_ns") or stamp != pair.get("pose_stamp_ns")):
        return None
    levels = []
    for key, sheet in data["levels"].items():
        export = sheet.get("grid_export")
        if not export:
            continue
        # 从别场拷来的客户端记录不能作为本场观测。只核对清单路径的归属，不按其中的路径读文件。
        if Path(export["manifest"]).parent != run / "native/operator_grid":
            return None
        counts, resolution = export["counts"], export["resolution_m"]
        if counts["total"] != counts["free"] + counts["occupied"] or min(counts["free"], counts["occupied"]) < 0:
            return None
        levels.append(dict(level=key, resolution_m=resolution, observed_cells=counts["total"],
                           observed_m2=counts["total"] * resolution**2, free_m2=counts["free"] * resolution**2,
                           grid_sha256=export["sha256"], actionable=sheet["actionable"],
                           reasons=sheet["reasons"]))
    if not levels:
        return None
    return dict(path=str(path.relative_to(run)), sha256=sha256_file(path), last_pair_ns=stamp,
                accepted_frames=data["accepted_frames"], rejected_frames=data["rejected_frames"],
                last_accepted=frame["accepted"], last_reasons=frame["reasons"], layers=levels,
                frame=pair["map_frame"], partial=data["event"] == "operator_map_partial")


def measured_area(run):
    """同分辨率同坐标系下，最后最大单层减去首批所有层，是新增唯一投影格面积的保守下界。"""
    latest = run / "native/capture/operator_map/latest.json"
    paths = sorted((run / "measured").glob("*/map.json"))
    if latest.exists():
        paths.append(latest)
    samples = [s for p in paths if (s := _sheets(run, p)) is not None]
    samples.sort(key=lambda s: (s["last_pair_ns"], s["accepted_frames"]))
    gain = None
    if len(samples) >= 2:
        first, last = samples[0], samples[-1]
        sizes = {row["resolution_m"] for s in (first, last) for row in s["layers"]}
        if (len(sizes) == 1 and first["frame"] == last["frame"]
                and first["last_pair_ns"] < last["last_pair_ns"]):
            delta = (max(v["observed_cells"] for v in last["layers"])
                     - sum(v["observed_cells"] for v in first["layers"]))
            gain = max(0, delta) * sizes.pop()**2
    return dict(snapshots=len(samples), excluded=len(paths)-len(samples),
                first=samples[0] if samples else None, last=samples[-1] if samples else None,
                new_projected_lower_bound_m2=gain,
                note="局部估计坐标系的观测格，含障碍。末次最大层减首次各层总计。高度层可能重叠，不能换算为真实通行面积。")


def execution_record(run, meta):
    """用接收序号区分到达、抢占、失败、停车。仅衡量载体执行，不能代替语义任务判分。"""
    motion_path = run / "private/motion.json"
    movement = load_json(motion_path)
    mail = run / "native/capture/interactive/receipts.jsonl"
    rows = list(source_rows(mail)) if mail.is_file() else []
    cancelled = {r["seq"]: r["reason"] for r in rows
                 if r["event"] == "action_cancelled" and r.get("action") == "goto"}
    accepted = movement["accepted"]
    reached = movement["reached"]
    closed = set(cancelled) | set(reached) | set(map(int, movement["failed"]))
    return dict(speed_ceiling_mps=meta["speed_ceiling_mps"], physics=movement["physics"],
                estimated_xy_displacement_m=movement["estimated_xy_displacement_m"],
                accepted=accepted, reached=reached, reached_fraction=len(reached)/len(accepted) if accepted else None,
                cancelled=cancelled, failed=movement["failed"], unresolved=sorted(set(accepted)-closed),
                receipt_counts=dict(Counter(r["event"] for r in rows)),
                stop_ack=movement["stop_ack"], parking_confirmed=meta["parking_confirmed"],
                motion_sha256=sha256_file(motion_path), mail_sha256=sha256_file(mail) if mail.is_file() else None,
                operator_charts=measured_area(run))
