"""离线证明在线旁录、复播前端和完整扫描来自同一次测量。"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from .livo_affinity import affinity_evidence
from .livo_review import drained, read_estimates, sync_details, verified_output
from .rtx_audit import POST_VIO, POST_STATUS, SCAN, source_rows


def source_receipt(folder):
    """固定输入场次与离线评分所需的来源。只存摘要，不传给前端。"""
    names = ("manifest.json", "audit.json")
    return {name: sha256_file(folder / name) for name in names}


def runtime_checks(first, second):
    """比较有效前端配置。允许域、传输配置和异步快照位置不同。"""
    fields = ("core_sha256", "runner_sha256", "parameter_sha256", "camera_config_sha256")
    result = {k: bool(first.get(k)) and first[k] == second.get(k) for k in fields}
    for key, value in (("lidar_sensor_parameters", "sha256"), ("camera_calibration", "selected_fields")):
        left, right = ((run.get(key) or {}).get(value) for run in (first, second))
        result[key + "_" + value] = bool(left) and left == right
    return result


def input_evidence(native, replay):
    """核验排空、实际采用的末条惯导和配置。回调时队列最末消息未必已被使用。"""
    folders = native / "observer", replay / "observer"
    runs = [load_json(f / "launch.json") for f in folders]
    configs = [load_json(f / "preflight.json") for f in folders]
    checks = runtime_checks(*runs)
    checks.update(affinity_evidence(folders, runs))
    checks["scan_handoff"] = all(c.get("rtx_handoff_requested") is True
                                 and c.get("complete_scan_watermark_requested") is True
                                 and c.get("subscribed_lidar_topic") == SCAN for c in configs)
    streams = [sync_details(folder / "runner.log") for folder in folders]
    a, b = streams
    checks["sync"] = bool(a) and a == b and all(row[2] == 1 and row[3] is not None for row in a)
    evidence = {}
    for name, folder in zip(("online", "replay"), folders):
        debug = folder / "fastlivo_debug"
        checks[name + "_drained"] = drained(load_json(debug / "pipeline_v19_summary.json"))
        evidence[name] = {f.relative_to(folder).as_posix(): sha256_file(f) for f in (
            folder / "launch.json", folder / "preflight.json", folder / "runner.log",
            debug / "mat_out.txt", debug / "imu.txt", debug / "pipeline_v19_summary.json")}
        if (folder / "affinity.json").is_file():
            evidence[name]["affinity.json"] = sha256_file(folder / "affinity.json")
    imu = "fastlivo_debug/imu.txt"
    checks["imu_log_equal"] = evidence["online"][imu] == evidence["replay"][imu]
    return dict(checks=checks, files=evidence, same_input_comparable=all(checks.values()))


def matching_indices(stamps, ticks):
    """完整在线关键帧必须逐一精确落在复播序列上。不能求交集后把未匹配项丢掉。"""
    for values in (stamps, ticks):
        a = np.asarray(values)
        if a.ndim != 1 or not a.size or a.dtype.kind not in "iu" or np.any(a[1:] <= a[:-1]):
            raise ValueError("同戳评分要求非空、严格递增的整数纳秒序列")
    source = np.asarray(stamps, dtype=np.int64)
    candidates = np.asarray(ticks, dtype=np.int64)
    indices = np.searchsorted(candidates, source)
    if indices[-1] >= len(candidates) or not np.array_equal(candidates[indices], source):
        raise ValueError("存在未严格命中复播原始时戳的在线关键帧")
    return indices


def verify_keyframes(ticks, poses, stamps, raw):
    """核验每个后端输入关键帧的完整位姿。同戳错源和只交换旋转也必须拒绝。"""
    i = matching_indices(stamps, ticks)
    # 两路均来自同一双精度状态，容差只覆盖四元数与旋转矩阵往返的浮点舍入。
    if not np.allclose(np.asarray(poses)[i], raw, atol=1.e-9, rtol=0.):
        raise ValueError("在线旁录与后端原始关键帧位姿不符")
    return len(stamps)


def stage_proof(observer, estimates):
    """两路位姿均应与本进程双阶段日志相符。日志只核来源，严禁用它替代精确位姿或配对。"""
    ticks, poses, updates = estimates
    contract = load_json(observer / "preflight.json")
    post = contract.get("post_vio_output_contract") or {}
    if (contract.get("post_vio_odometry_enabled") is not True
            or contract.get("post_vio_status_topic") != POST_STATUS
            or contract.get("navigation_pose_topic") != POST_VIO
            or post.get("pose_source") != "livo_post_vio" or post.get("state_stage") != "post_vio"):
        raise ValueError("前端双阶段话题契约不符")
    debug = observer / "fastlivo_debug"
    past = sync_details(observer / "runner.log")
    if (not ticks or len(updates) != len(ticks) or any(row[2] != 1 for row in past)
            or [row[0] for row in past[-len(ticks):]] != ticks):
        raise ValueError("位姿与前端同步时戳不一致")
    log = np.loadtxt(debug / "mat_out.txt", ndmin=2)
    if (len(log) != 2*len(ticks) or log.shape[1] < 7 or not np.isfinite(log).all()
            or not np.array_equal(log[::2, 0], log[1::2, 0]) or np.any(np.diff(log[::2, 0]) <= 0)):
        raise ValueError("前端双阶段日志缺失、乱序或损坏")
    for offset, name in enumerate(("lio", "post_vio")):
        rows = log[offset::2]
        pose = np.asarray(poses[name])
        if not np.array_equal(np.char.mod("%.6g", pose[:, :3, 3]).astype(float), rows[:, 4:7]):
            raise ValueError(f"{name} 平移与本次前端日志不符")
        # 原生日志以弧度乘 57.3 写六位有效数。三个欧拉角最坏舍入总和为 3×0.0005/57.3 弧度。
        recorded = Rotation.from_euler("xyz", rows[:, 1:4]/57.3)
        difference = recorded.inv() * Rotation.from_matrix(pose[:, :3, :3])
        if np.any(difference.magnitude() > 3*.0005/57.3 + 1.e-9):
            raise ValueError(f"{name} 旋转与本次前端日志不符")
    return dict(paired=len(ticks), first_ns=ticks[0], last_ns=ticks[-1], visual_updates=sum(updates),
                log_sha256=sha256_file(debug / "mat_out.txt"))


def online_receipt(run, meta):
    """旧场无旁录独立标记。新场或已有旁录痕迹时禁止静默降为稀疏评分。"""
    receipt = meta.get("online_estimates")
    required = meta.get("online_estimates_required") is True
    if receipt is None:
        if required or any((run / "private" / name).exists() for name in ("online", "online.log")):
            raise ValueError("缺少在线旁录收据")
        return None
    if (receipt.get("exit") != 0 or receipt.get("premature_exit") or not receipt.get("files")
            or required and (meta.get("online_estimates_complete") is not True
                             or not receipt.get("metadata_sha256", {}).get("online") or not receipt.get("proof"))):
        raise ValueError("原生在线旁录未完整封存")
    return receipt


def verified_camera_ticks(native):
    """逐条验证同步日志，返回含启动期的原生相机纳秒序列。"""
    observer = native / "observer"
    source = [round(row["published_time"]*1.e9) for row in source_rows(native / "capture/camera_frames.jsonl")]
    if [row[0] for row in sync_details(observer / "runner.log")] != source[1:]:
        raise ValueError("前端同步记录不覆盖原生图像序列")
    return source


def online_proof(run, receipt):
    """停机后独立只读检查旁录，直接比较前端与后端输入，不读取机器人导航所选的话题。"""
    private, native = run / "private", run / "native"
    verified_output(private, "online", receipt)
    estimates = read_estimates(private, online=True)
    observer = native / "observer"
    proof = stage_proof(observer, estimates)
    if not drained(load_json(observer / "fastlivo_debug/pipeline_v19_summary.json")):
        raise ValueError("原生前端未完整排空")
    verified_camera_ticks(native)
    archive = native / "map/map.json"
    keyframes = load_json(archive)["keyframes"]
    stamps = [f["stamp_ns"] for f in keyframes]
    raw = [f["T_odom_body"] for f in keyframes]
    proof["keyframes"] = verify_keyframes(estimates[0], estimates[1]["post_vio"], stamps, raw)
    proof["map_sha256"] = sha256_file(archive)
    return estimates, proof


def audit_online(folder):
    """在录包解释器内只读重开已停机的私有三路，无需创建节点。"""
    receipt = load_json(folder / "manifest.json")["online_estimates"]
    _, proof = online_proof(folder, receipt)
    atomic_write_json(folder / "private/online.audit.json", proof, allow_nan=False)
