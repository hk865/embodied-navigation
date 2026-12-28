"""原包整帧识字。单向像素流封存后才可读取私有招牌和几何证据。"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.project import data_root, project_root
from .reading_boxes import depth_boxes, match_boxes


def _write(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _recognize():
    """在独立的识字解释器内执行。只接收整帧字节，不接收时刻、路径、坐标、字典或候选词。"""
    import cv2
    import onnxruntime
    import rapidocr_onnxruntime as rapid

    library = Path(rapid.__file__).resolve().parent
    if version("rapidocr-onnxruntime") != "1.4.4" or library.parent != data_root() / "runtime_assets/street/reading":
        raise ValueError("识字包须使用数据卷已安装的 RapidOCR 1.4.4")
    cv2.setNumThreads(1)
    ocr = rapid.RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    sessions = (ocr.text_det.infer, ocr.text_cls.infer, ocr.text_rec.session)
    if any(s.session.get_providers() != ["CPUExecutionProvider"] for s in sessions):
        raise ValueError("文字验收只允许使用处理器")
    dependencies = [library / "config.yaml", *sorted((library / "models").glob("*.onnx"))]
    engine = dict(rapidocr=version("rapidocr-onnxruntime"), onnxruntime=onnxruntime.__version__,
                  provider="CPUExecutionProvider", op_threads=[2, 1], text_score=ocr.text_score,
                  python=sys.version, opencv=cv2.__version__, numpy=np.__version__,
                  model_sha256={str(p.relative_to(library)): sha256_file(p) for p in dependencies})
    with os.fdopen(int(sys.argv[1]), "w", encoding="utf-8") as output:
        _write(output, {"engine": engine})
        i = 0
        while pixels := sys.stdin.buffer.read(512 * 512 * 3):
            rgb = np.frombuffer(pixels, np.uint8).reshape(512, 512, 3)
            readings, _ = ocr(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            boxes = [dict(quad=np.asarray(quad).tolist(), text=text, score=float(score))
                     for quad, text, score in readings or []]
            _write(output, dict(index=i, rgb_sha256=sha256(pixels).hexdigest(), boxes=boxes))
            i += 1


def sampled(i, frame_ns, interval_ns):
    """首张曝光为原点。按原生节拍取每个间隔到达后的第一帧，保留原始整数消息头。"""
    return not i or interval_ns is None or i * frame_ns // interval_ns > (i - 1) * frame_ns // interval_ns


def _scan(bag, out, frame_ns, interval_ns):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image
    from ..livo_review import recorded_images
    from ..rtx_audit import payload_problem, RGB

    root = data_root()
    python = root / "envs/vision-tools/bin/python"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(("src", str(root / "runtime_assets/street/reading"))))
    script = "from embodied_navigation.simulation.street.living.reading import _recognize; _recognize()"
    count = 0
    with (out / "ocr.jsonl").open("wb") as output, (out / "reader.log").open("wb") as log:
        fd = output.fileno()
        with subprocess.Popen([str(python), "-Bu", "-c", script, str(fd)], pass_fds=(fd,),
                              env=env, cwd=project_root(), stdin=subprocess.PIPE, stdout=log,
                              stderr=subprocess.STDOUT) as process:
            with (out / "frames.jsonl").open("w", encoding="utf-8") as journal:
                for i, (stamp, serialized) in enumerate(recorded_images(bag)):
                    msg = deserialize_message(serialized, Image)
                    if ((msg.height, msg.width, msg.encoding, msg.step) != (512, 512, "rgb8", 1536)
                            or msg.header.frame_id != "go2_camera_optical" or payload_problem(RGB, msg)):
                        raise ValueError(f"原始前视曝光无效 {stamp}")
                    idx = None
                    if sampled(i, frame_ns, interval_ns):
                        idx = count
                        process.stdin.write(msg.data)
                        count += 1
                        if not count % 100:
                            print(f"已送入 {count} 帧原始彩色图", flush=True)
                    _write(journal, dict(stamp_ns=stamp, rgb_sha256=sha256(msg.data).hexdigest(), index=idx))
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError("整帧识别失败，见 reader.log")
    return count


def assign_boxes(boxes, signs, view, camera):
    """识别完成后才将框中心射线与牌面相交，多个投影重合时只认最近正面。"""
    assignment = [[] for _ in signs]
    if not boxes:
        return assignment
    uv = np.asarray([b["quad"] for b in boxes], dtype=float).mean(axis=1)
    inv = np.linalg.inv(view)
    rays = (camera.backproject(uv[:, 0], uv[:, 1], 1.) * [1., -1., -1.]) @ inv[:3, :3]
    eye = inv[3, :3]
    for i, ray in enumerate(rays):
        nearest, match = math.inf, None
        for j, sign in enumerate(signs):
            x, y, z = sign["xyz_m"]
            w, h = sign["size_m"]
            # 橱窗沿街道布设。灯杆上的导览牌还可能面朝横街方向。
            nx, ny = sign.get("normal_xy", (0., sign.get("normal_y", 1)))
            start = (eye[0] - x) * nx + (eye[1] - y) * ny
            slope = ray[0] * nx + ray[1] * ny
            if start <= 0 or slope >= -1e-12:
                continue
            distance = -start / slope
            if not .05 < distance < nearest:
                continue
            point = eye + distance * ray
            horizontal = (point[1] - y) * nx - (point[0] - x) * ny
            if abs(horizontal) <= w/2 and abs(point[2] - z) <= h/2:
                nearest, match = distance, j
        if match is not None:
            assignment[match].append(i)
    return assignment


def _stats(hits, key):
    values = {item: sum(h[key][item] for h in hits) for item in ("name", "number", "pair")}
    values["pair_rate"] = values["pair"] / len(hits) if hits else None
    values["first_pair_stamp_ns"] = next((h["stamp_ns"] for h in hits if h[key]["pair"]), None)
    return values


def verify_exposures(frames, stamps, views, raw, expected):
    """负值只表示未曝光的物理步。已有曝光不能错序、去重、容忍近邻或按人工时差配对。"""
    valid = stamps >= 0
    times = [f["stamp_ns"] for f in frames]
    if (stamps.ndim != 1 or stamps.dtype.kind != "i" or any(type(t) is not int for t in times)
            or any(a >= b for a, b in zip(times, times[1:])) or len(frames) != expected
            or times != stamps[valid].tolist()
            or set(times) != views.keys() or [(f["stamp_ns"], f["rgb_sha256"]) for f in frames] != raw):
        raise ValueError("原图、深度、识字流或相机曝光的逐帧时戳和内容未能完整对齐")
    return valid


def _judge(run, score, out, audit, frames, observations):
    from embodied_navigation.common.geometry.camera import PinholeCamera
    from ..native_curation import camera_views, native_depth_pairs
    from ..rtx_audit import source_rows, RGB
    from .reading_guides import open_guides
    from .visibility import MIN_PIXELS

    private, capture = run / "private", run / "native/capture"
    manifest = load_json(score / "manifest.json")
    sources = [capture / name for name in ("result.json", "camera_frames.jsonl", "camera_render_pose.jsonl")]
    sources.extend([private / "director.json", private / "plan.json",
                    score / "manifest.json", score / "sightings.npz"])
    refs = {str(p.relative_to(run)): sha256_file(p) for p in sources}
    if (manifest["status"] != "reviewed" or manifest["files"] != audit["files"]
            or any(refs["private/" + k] != manifest["inputs"][k] for k in ("director.json", "plan.json"))
            or manifest["outputs"]["sightings.npz"] != refs[str((score / "sightings.npz").relative_to(run))]):
        raise ValueError("私有判卷依据和原包不属于同一次封存")
    plan = load_json(private / "plan.json")
    config = plan["inputs"]
    if manifest["config"] != config or any(sha256_file(run / "config" / k) != v for k, v in config.items()):
        raise ValueError("冻结配置已变更")
    signs = load_json(private / "director.json")["signs"]
    views = camera_views(capture)
    camera = PinholeCamera(*load_json(capture / "result.json")["sensor_installation"]["camera_intrinsics"])
    raw = [(round(r["published_time"] * 1e9), r["rgb_sha256"]) for r in source_rows(capture / "camera_frames.jsonl")]
    with np.load(score / "sightings.npz", allow_pickle=False) as data:
        stamps, pixels = data["stamp_ns"], data["sign_pixels"]
    if pixels.shape != (len(stamps), len(signs)):
        raise ValueError("招牌列与封存几何不一致")
    valid = verify_exposures(frames, stamps, views, raw, audit["stamps"][RGB]["received"])
    guides = open_guides(run, plan, manifest, refs)
    summary = compare(frames, observations, signs, pixels[valid], views, camera, out, MIN_PIXELS,
                      depth_pairs=native_depth_pairs(run / "sensors"), guides=guides)
    if guides is not None:
        summary["wayfinding"] = guides.summary()
    summary["depth_definition"] = ("原严格得分不变。新增逐框证据要求原牌面投影的独立采样像素在框内过半"
                                   "与实测深度相差至多两厘米，且最邻近框中心的投影点获支持。"
                                   "争用像素按最坏归属扣除。不替代字符分割，不推断智能体已识别。")
    return summary, refs, config


def compare(frames, observations, signs, pixels, views, camera, out, minimum, *, depth_pairs=None, guides=None):
    """逐个封存的曝光归还给对应的原始彩色帧；每个店牌分别记录分母和误读。"""
    from .visibility import sign_surfaces

    scored = [[] for _ in signs]
    targets = [*signs, *guides.plane] if guides is not None else signs
    if depth_pairs is not None:
        depth_pairs = iter(depth_pairs)
        surfaces = list(sign_surfaces(dict(signs=signs)))
    sampled_pixels = [[] for _ in signs]
    text_counts = Counter()
    n = 0
    with (out / "matches.jsonl").open("w", encoding="utf-8") as journal:
        for i, frame in enumerate(frames):
            if depth_pairs is not None:
                item = next(depth_pairs, None)
                if item is None or item[0] != frame["stamp_ns"] or item[1] != camera:
                    raise ValueError("文字框的深度、标定与本次彩色曝光不同步")
                depth = item[2]
            if frame["index"] is None:
                continue
            if (n >= len(observations) or frame["index"] != n or observations[n]["index"] != n
                    or frame["rgb_sha256"] != observations[n]["rgb_sha256"]):
                raise ValueError("整帧识字结果缺失、错序或像素不一致")
            boxes, stamp = observations[n]["boxes"], frame["stamp_ns"]
            text_counts.update(b["text"] for b in boxes)
            assignment = assign_boxes(boxes, targets, views[stamp], camera)
            if guides is not None:
                guides.accept(stamp, views[stamp], camera, depth, boxes, assignment[len(signs):])
            for j, sign in enumerate(signs):
                support = int(pixels[i, j])
                sampled_pixels[j].append(support)
                row = dict(stamp_ns=stamp, index=n, sign=j, sign_pixels=support, boxes=assignment[j],
                           eligible=support >= minimum)
                if row["eligible"]:
                    row.update(match_boxes(boxes, assignment[j], sign))
                    if depth_pairs is not None:
                        row["depth_support"] = depth_boxes(boxes, assignment[j], sign, surfaces[j], views[stamp],
                                                           camera, depth, support)
                    scored[j].append(row)
                _write(journal, row)
            n += 1
    if depth_pairs is not None and next(depth_pairs, None) is not None:
        raise ValueError("文字框深度流多出无对应彩色曝光的记录")
    if n != len(observations):
        raise ValueError("整帧识字流多出无法归属的检测记录")
    entries = []
    for j, (sign, hits) in enumerate(zip(signs, scored)):
        other = Counter(observations[h["index"]]["boxes"][i]["text"] for h in hits for i in h["other_boxes"])
        entries.append(dict(sign=j, text=sign["text"], number=str(sign["number"]),
                            supported_full=int(np.count_nonzero(pixels[:, j] >= minimum)),
                            peak_pixels_full=int(pixels[:, j].max()), peak_pixels_sampled=max(sampled_pixels[j], default=None),
                            eligible=len(hits), strict=_stats(hits, "strict"), folded=_stats(hits, "folded"),
                            no_box=sum(not h["boxes"] for h in hits),
                            merged=sum(bool(h["merged_boxes"]) for h in hits), other_text=dict(other)))
        if depth_pairs is not None:
            confirmation = [dict(stamp_ns=h["stamp_ns"], strict=h["depth_support"]["strict"]) for h in hits]
            entries[-1]["depth_strict"] = _stats(confirmation, "strict")
    return dict(exposures=len(frames), sampled=n, detected_boxes=sum(text_counts.values()),
                frames_with_text=sum(bool(r["boxes"]) for r in observations), detected_text=dict(text_counts),
                min_pixels=minimum, signs=entries,
                definition="原始整帧独立识别之后，按原曝光纳秒和同帧深度支持筛选。框中心仅归属最近正面牌面。",
                matching="严格逐字，宽松只忽略大小写和空白。成对必须同帧同牌两个独立框。合框和其他误读单列。",
                limit="无达标曝光则比例为空。文字可读性不能证明智能体识别、导航、记忆或任务成功。")


def audit_signs(run: Path, interval_s=.5, score=None):
    from ..launch import check_volume, git
    from .reading_qa import append_reading_evidence
    from ..rtx_audit import RGB, source_rows

    root, repo = data_root(), project_root()
    check_volume(root, 32 * 1024**2)
    run = run.resolve()
    run.relative_to(root / "runs/street-game-simulation")
    private = run / "private"
    if private.resolve() != private:
        raise ValueError("验收路径不能离开本次私有目录")
    score = (score or private / "score").resolve()
    score.relative_to(private)
    if not (score / "manifest.json").is_file() or not (score / "sightings.npz").is_file():
        raise ValueError("请先完成同包私有评分")
    meta, audit = load_json(run / "manifest.json"), load_json(run / "audit.json")
    if (meta["status"] != "recorded" or not audit["complete"] or len(audit["stamps"]) != 7
            or not all(x["exact"] for x in audit["stamps"].values())):
        raise ValueError("只验收已逐话题核验完整的七路原生录包")
    files = {p.name: sha256_file(p) for p in (run / "sensors").glob("*.mcap")}
    if not files or files != {k: v["sha256"] for k, v in audit["files"].items()}:
        raise ValueError("传感器录包与原始封存哈希不一致")
    if interval_s is not None and (not math.isfinite(interval_s) or interval_s < 1e-9):
        raise ValueError("识字间隔必须为正且能以纳秒表示")
    interval_ns = None if interval_s is None else round(interval_s * 1e9)
    frame_ns = audit["stamps"][RGB]["source_period_ns"]
    out = private / datetime.now(timezone.utc).strftime("reading-%Y%m%dT%H%M%S.%fZ")
    out.mkdir(mode=0o700)
    print(out, flush=True)
    receipt = out / "manifest.json"
    scripts = [repo / "scripts/audit_living_signs.py", Path(__file__).resolve(),
               Path(__file__).with_name("reading_qa.py").resolve(), Path(__file__).with_name("reading_boxes.py"),
               Path(__file__).with_name("reading_guides.py"), Path(__file__).with_name("guideposts.py"),
               Path(__file__).with_name("signal.py"),
               Path(__file__).with_name("visibility.py"), Path(__file__).parent.parent / "storefront_review.py"]
    command = ["python3", "-B", "scripts/audit_living_signs.py", str(run), "--score", str(score)]
    command.extend(["--all"] if interval_s is None else ["--interval-s", str(interval_s)])
    record = dict(status="incomplete", branch=git("branch", "--show-current"), commit=git("rev-parse", "HEAD"),
                  changes=git("status", "--porcelain", "-uall"), source_commit=meta["commit"],
                  code_sha256={str(p.relative_to(repo)): sha256_file(p) for p in scripts},
                  source_bag=run.name + "/sensors", files=audit["files"], calibration=meta["calibration"],
                  source_manifest=sha256_file(run / "manifest.json"), audit_sha256=sha256_file(run / "audit.json"),
                  ground_truth=str(score.relative_to(run)), reproduce=command, backup=None, interval_ns=interval_ns,
                  frames="原生前视整图，文字框坐标为像素。判卷时用右手米制场景和同曝光光学视图。",
                  clock="第一张曝光起按相机周期取指定间隔后的首帧。按原始消息头整数纳秒匹配，禁止邻帧替代。",
                  report="experiments/street-game-simulation/LIVING.md")
    atomic_write_json(receipt, record, ensure_ascii=False)
    try:
        count = _scan(run / "sensors", out, frame_ns, interval_ns)
        payloads = {k: sha256_file(out / k) for k in ("ocr.jsonl", "frames.jsonl")}
        rows = source_rows(out / "ocr.jsonl")
        engine, observations = next(rows)["engine"], list(rows)
        frames = list(source_rows(out / "frames.jsonl"))
        if count != len(observations) or any((f["index"] is not None) != sampled(i, frame_ns, interval_ns)
                                             for i, f in enumerate(frames)):
            raise ValueError("整帧识别数量与冻结采样规则不一致")
        record.update(engine=engine, sampled=count, recognition_sha256=payloads, recognition_complete=True)
        atomic_write_json(receipt, record, ensure_ascii=False)
        summary, inputs, config = _judge(run, score, out, audit, frames, observations)
        atomic_write_json(out / "summary.json", summary, ensure_ascii=False, allow_nan=False, indent=2)
        outputs = {name: sha256_file(out / name) for name in
                   ("ocr.jsonl", "frames.jsonl", "summary.json", "matches.jsonl", "reader.log")}
        if any(outputs[name] != digest for name, digest in payloads.items()):
            raise ValueError("判卷期间封存的原始识别记录发生变化")
        record.update(config=config, inputs=inputs, result="summary.json", outputs=outputs)
        append_reading_evidence(run, score, out, record, summary)
        record.update(status="reviewed", qa_supplement="qa_signs.json")
    except BaseException:
        record["error"] = traceback.format_exc()
        raise
    finally:
        atomic_write_json(receipt, record, ensure_ascii=False, allow_nan=False, indent=2)
    return out
