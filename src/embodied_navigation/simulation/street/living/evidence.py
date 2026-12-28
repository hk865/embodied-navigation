"""核对原场物理与私卷。所有检查只在写盘或离线阶段进行。"""

from __future__ import annotations

import numpy as np

from embodied_navigation.common.runtime_io import load_json, sha256_file
from ..rtx_audit import IMU, source_rows


TRUTH = "native/capture/truth_scoring_stream.jsonl"
LEDGERS = ("contacts.jsonl", "events.jsonl")
SCORE_INPUTS = (*LEDGERS, "motion_samples.npz", "frames.npz", "prop_surfaces.npz", "plan.json", "director.json",
                "facts.json", "episode.json")
FILES = ("audit.json", TRUTH, "private/sync.json", "private/motion.json", *("private/" + f for f in SCORE_INPUTS),
         *("native/capture/" + f for f in ("result.json", "rtx_lidar_frames.jsonl", "camera_render_pose.jsonl",
                                           "camera_frames.jsonl")))


def unique_fields(pairs):
    """收据与提交按原始字节核对，不允许解析器静默覆盖同名字段。"""
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("收据或提交有重复键")
    return row


def physics_reference(source, archive, imu, count):
    """先核对整条物理网格和独立读回。驱动只取已完成的上一步位姿与速度。"""
    rows = [[r["time"], *r["position"], *r["quat_wxyz"], *r["velocity"]] for r in source_rows(source)]
    samples = np.asarray(rows, dtype=np.float64)
    if len(rows) != count or count != imu["received"] or not count or samples.shape != (count, 11):
        raise ValueError("物理轨迹与惯导步数或向量维度不符")
    ticks = np.rint(samples[:, 0] * 200).astype(np.int64)
    if (not np.isfinite(samples).all() or not np.all(np.diff(ticks) == 1)
            or not np.allclose(samples[:, 0], ticks / 200., atol=1e-12, rtol=0.)
            or ticks[0] != round(imu["first_ns"] / 5e6) or ticks[-1] != round(imu["last_ns"] / 5e6)):
        raise ValueError("封存物理步缺失、错序或偏离惯导网格")
    if not np.array_equal(samples[:, 0], archive["times"]):
        raise ValueError("物理采样时间与实测机身不符")
    robot = samples[:, [1, 2, 3, 5, 6, 7, 4]].astype(np.float32)
    if (not np.array_equal(archive["robot"], robot)
            or np.any(np.abs(np.linalg.norm(robot[:, 3:], axis=1)-1.) > 1.e-5)):
        raise ValueError("机身位姿与物理读回不符")
    return ticks, samples


def _digest(run, name):
    path = run / name
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"封存输入缺失或被重定向 {name}")
    return sha256_file(path)


def ledger_receipt(private, counts):
    """原生写入端刚关闭两条流。计数来自内存中实际写出的条目。"""
    return {name: dict(rows=count, sha256=_digest(private, name))
            for name, count in zip(LEDGERS, counts)}


def seal(run):
    """绑定录制时已关闭的私卷和物理轨迹，含长度为零的合法接触表。"""
    inputs = {name: _digest(run, name) for name in FILES}
    receipt = load_json(run / "private/episode.json")["ledgers"]
    for name in LEDGERS:
        with (run / "private" / name).open("rb") as stream:
            count = sum(1 for _ in stream)
        if dict(rows=count, sha256=inputs["private/"+name]) != receipt[name]:
            raise ValueError(f"原生收据与落盘私账不符 {name}")
    return inputs


def verify_seal(run, meta):
    """允许在旧记录上补做独立读回核对，但必须保留其未在采集时封存的事实。"""
    expected = meta.get("capture_seal")
    if expected is None:
        episode = run / "private/episode.json"
        if meta.get("capture_seal_required") or (episode.exists() and "ledgers" in load_json(episode)):
            raise ValueError("录制端封存摘要缺失")
        return False
    if not isinstance(expected, dict) or expected.keys() != set(FILES):
        raise ValueError("录制端封存范围不完整")
    for name in FILES:
        if _digest(run, name) != expected[name]:
            raise ValueError(f"采集后输入已变更 {name}")
    return True


def verify_reference(run, meta, audit):
    """位姿评分也要对住同场独立物理读回，不能只验首尾时戳。"""
    if meta.get("director") != "private/plan.json" and not (run / "private/motion_samples.npz").exists():
        if meta.get("capture_seal_required") or "capture_seal" in meta:
            raise ValueError("录制端缺少在线人群来源")
        return None
    sealed = verify_seal(run, meta)
    imu = audit["stamps"][IMU]
    with np.load(run / "private/motion_samples.npz", allow_pickle=False) as sample:
        physics_reference(run / TRUTH, sample, imu, imu["expected"])
    return dict(capture_sealed=sealed, independent_readback_steps=imu["expected"])
