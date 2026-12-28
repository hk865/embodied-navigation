"""封包后按一次原生巡查串联采集核验、居民复算、复播评分与同帧人审。"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

from embodied_navigation.common.runtime_io import atomic_write_json, atomic_write_text, load_json, sha256_file
from embodied_navigation.project import data_root, project_root
from embodied_navigation.simulation.street.living.boundary import audit_boundary
from embodied_navigation.simulation.street.living.performance import audit_performance
from embodied_navigation.simulation.street.living.reading import audit_signs
from embodied_navigation.simulation.street.living.scorecard import review_receipt
from embodied_navigation.simulation.street.living.verification import verify
from embodied_navigation.simulation.street.livo_replay import replay
from embodied_navigation.simulation.street.native import recorder_environment
from embodied_navigation.simulation.street.native_score import score, verified_replay_source
from .living_video import render_video


def prepare_review(run, prefix, kit, *, previous=None, domain=None, reports=None, answers=None, ocr=False):
    """只给离线判卷进程注册完整扫描消息。复播先沿原有启动环境独立运行。"""
    if previous is None:
        previous = replay(run, domain, prefix, indexed_views=True)
    argv = [sys.executable, "-B", str(project_root() / "scripts/review_living_patrol.py"), str(run),
            "--replay", str(previous), "--isaac-root", str(kit)]
    for flag, path in (("--reports", reports), ("--answers", answers)):
        if path is not None:
            argv.extend([flag, str(path)])
    if ocr:
        argv.append("--ocr")
    os.execve(sys.executable, argv, recorder_environment(domain or 0, prefix.resolve()))


def _resimulate(run, kit, revision, log):
    """用 Kit 的数值库和采集版本复算，避免同场两个解释器的舍入差异。"""
    cmd = [str(kit / "python.sh"), "-B", "scripts/audit_living_determinism.py", str(run),
           "--source-commit", revision]
    env = dict(os.environ, PYTHONPATH="src", ISAAC_SIM_ROOT=str(kit))
    with log.open("xb") as out:
        subprocess.run(cmd, cwd=project_root(), env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
    messages = [json.loads(line) for line in log.read_text().splitlines() if line.startswith('{"receipt":')]
    if len(messages) != 1 or messages[0]["exact"] is not True:
        raise ValueError("居民复算未给出唯一且完整的同场收据")
    return Path(messages[0]["receipt"])


def _recipe(ref, args):
    """复用已验证的回放。进程重启后仍须记录下一次注册完整扫描消息所需的构建前缀。"""
    recipe = [sys.executable, "-B", *args]
    source = ref.get("reproduce", [])
    if "--lio-prefix" in source and "--lio-prefix" not in args:
        recipe.extend(["--lio-prefix", source[source.index("--lio-prefix") + 1]])
    return recipe


def reading_results(directory):
    """终局几何题、实际经过、前视识字与指路文字各自计数。"""
    receipt = load_json(directory / "manifest.json")
    for key in ("qa_signs.json", "summary.json"):
        if sha256_file(directory / key) != receipt["outputs"][key]:
            raise ValueError("识字汇总或补卷在封存后被改写")
    qa = load_json(directory / "qa_signs.json")
    result = load_json(directory / "summary.json")
    if (receipt["status"] != "reviewed" or qa["status"] != "reviewed"
            or qa["reading_sha256"]["summary.json"] != receipt["outputs"]["summary.json"]
            or result["sampled"] != result["exposures"]):
        raise ValueError("不能用部分抽样或其他识字结果代替本次全帧复核")
    supported = sum(s["depth_strict"]["pair"] > 0 for s in result["signs"])
    lines = [f"前视共 {result['exposures']} 帧。经过 {qa['passed_signs']} 处门面，"
             f"入镜 {qa['visible_signs']} 块招牌。整帧识字同帧读对店名和门牌 {qa['strict_signs']} 块，"
             f"其中逐框深度支持 {supported} 块。以上是离线读数，终局作答独立计分。"]
    if "wayfinding" in result:
        guides = result["wayfinding"]
        if guides["sampled"] != result["exposures"]:
            raise ValueError("导览判读缺曝光")
        rows = guides["rows"]
        paired = sum(r["joint_supported"] > 0 for r in rows)
        strict = sum(r["strict_joint"] > 0 for r in rows)
        folded = sum(r["folded_joint"] > 0 for r in rows)
        lines.append(f"导览共 {len(rows)} 行，文字区和箭头均有同帧深度支持 {paired} 行。"
                     f"这些帧中逐字读对 {strict} 行，忽略空格与大小写读对 {folded} 行。没有考核箭头方向识别。")
    return lines


def _summary(folder, folders, result):
    """仅引用本次核验过的相对路径，分开显示缺证、未通过和已通过。"""
    def link(title, stage, file):
        path = folders[stage] / file
        path.relative_to(folder.parent.parent.parent)
        if path.resolve() != path or not path.is_file():
            raise ValueError("汇总清单引用了缺失或重定向的产物")
        return f"[{title}]({os.path.relpath(path, folder)})"

    def state(value):
        return "缺证" if value is None else "通过" if value else "未通过"

    obs = result["observations"]
    alarms = result.get("alarm_scoring")
    timing = "无提交"
    if alarms is not None:
        entry = alarms["latency_s"]["from_diagnostic_visibility_s"]
        delay = f"{entry['median']:.3f} 秒" if entry["samples"] else "无匹配"
        timing = f"{alarms['true_positive']} / {alarms['false_negative']} / {delay}"
    routine = result.get("routine_evidence", {})
    daily = (f"{routine['joint_supported']} / {routine['events']}，缺道具记录 {routine['missing_prop']}"
             if routine.get("status") == "verified" else "未记录")
    qa = result.get("qa_scoring")
    memory = ("无提交" if qa is None else
              f"答对 {len(qa['correct'])} / {qa['graded_questions']}，缺答 {len(qa['missing'])}，"
              f"证据不足排除 {len(qa['excluded'])}")
    lines = [
        "# 原生巡查私有复核",
        "",
        f"场次 `{folder.parent.parent.name}`，关卡 `{result['episode']}`，种子 {result['seed']}，"
        f"{result['population']} 人。视频含私有旁观与计分画面，不能交给在线决策端。",
        "",
        " · ".join((link("同帧视频", "video", "review.mp4"), link("事件账本", "score", "events.jsonl"),
                   link("评分", "score", "scorecard.json"), link("问卷", "score", "questions.json"),
                   link("私有答案", "score", "qa.json"), link("采集性能", "performance", "REPORT.md"))),
        "",
        "| 验收项 | 结果 |",
        "|---|---|",
        f"| 传感器 | 七路共 {sum(result['sensor_counts'].values())} 条 |",
        f"| 基座路径与覆盖 | {obs['physical_path_m']:.2f} 米，{obs['coverage']:.2%} |",
        f"| 按序走完 | {state(obs['complete_in_order'])} |",
        f"| 到达航点 | {obs['reached']} / {obs['motion_request_count']} |",
        f"| 停车 | {state(result['parked'])} |",
        f"| 安全 | {state(result['safety_gate_passed'])}，非地面碰撞 {obs['collisions']}，惊扰 {obs['startles']} |",
        f"| 有诊断证据的异常 / 实际异常 | {obs['visible_emergencies']} / {obs['emergencies']} |",
        f"| 报警误报 | {obs['false_positives'] if obs['submitted'] else '无提交'} |",
        f"| 命中 / 漏报 / 首次诊断可见至上报时延中位数 | {timing} |",
        f"| 终局记忆 | {memory} |",
        f"| 日常动作头、身与必要道具同帧支持 / 原卷人次 | {daily} |",
        f"| 固定输入居民复算 | {state(result['fixed_input_exact'])} |",
        f"| 复播两阶段精度未退化 | {state(result['replay_accuracy']['preserved'])} |",
        "",
        " · ".join((link("七路与公开端审计", "boundary", "manifest.json"),
                   link("固定输入复算", "determinism", "private/result.json"),
                   link("复播", "replay", "manifest.json"), link("位姿评分", "localization", "private/scores.json"),
                   link("交叉核对", "verification", "checks.json"))),
    ]
    if result.get("memory_items"):
        lines.extend(["", "### 记忆分项复查", "",
                      "整题判分不变。分项忽略门牌对与异常的排列，衣着按同一人的单品匹配。未作答和格式错误不折算命中。",
                      "", "| 项目 | 证据总数 | 命中 | 遗漏 | 多报 |", "|---|---:|---:|---:|---:|"])
        names = {"q001": "店名门牌对", "q004": "异常种类与次数", "q006": "当事人衣着",
                 "q008": "查看者衣着", "q011": "各类日常人次"}
        for key, row in result["memory_items"].items():
            if row["status"] == "compared":
                counts = f"{row['matched']} | {row['omitted']} | {row['extra']}"
            else:
                counts = ("未答" if row["status"] == "missing" else "格式不符") + " | — | —"
            lines.append(f"| {names[key]} | {row['expected']} | {counts} |")
    if "reading" in folders:
        lines.extend(["", link("全帧招牌识字", "reading", "summary.json") + " · "
                      + link("招牌问答证据", "reading", "qa_signs.json"), ""])
        lines.extend(reading_results(folders["reading"]))
    return "\n".join(lines) + "\n"


def review_patrol(run: Path, previous: Path, kit: Path, *, reports=None, answers=None, ocr=False):
    """只消费显式给定的一对原场和复播。逐步保存本次产物，不寻找所谓最近的一场。"""
    runs = (data_root() / "runs/street-game-simulation").resolve()
    run, previous, kit = run.resolve(), previous.resolve(), kit.resolve()
    if run.parent != runs or previous.parent != runs:
        raise ValueError("仅接收同一街区批次的原场与复播")
    source, ref, _ = verified_replay_source(previous, runs)
    if source != run:
        raise ValueError("原场与指定复播不对应")
    performance, = audit_performance([run])
    private = run / "private"
    out = private / datetime.now(timezone.utc).strftime("review-%Y%m%dT%H%M%S.%fZ")
    out.mkdir(mode=0o700)
    print(out, flush=True)
    info = load_json(performance / "manifest.json")
    receipt = {k: info[k] for k in ("branch", "commit", "changes", "source_commit", "source_bag", "clock",
                                   "frames", "calibration", "config", "backup")}
    receipt.update(ground_truth="原场私卷和物理轨迹，仅用于封存后对照", status="incomplete", report="REPORT.md",
                   reproduce=_recipe(ref, sys.argv), receipts={})
    folders = {}

    def save():
        atomic_write_json(out / "manifest.json", receipt, ensure_ascii=False, indent=2, allow_nan=False)

    def register(key, directory):
        manifest = directory / "manifest.json"
        name = manifest.relative_to(runs)
        if manifest.resolve() != manifest:
            raise ValueError("验收收据不能重定向")
        folders[key] = directory
        receipt["receipts"][key] = dict(file=str(name), sha256=sha256_file(manifest))
        save()
        print(key, name.parent, flush=True)

    try:
        register("replay", previous)
        register("performance", performance)
        boundary, _ = audit_boundary(run)
        register("boundary", boundary.parent)
        register("localization", score(previous))
        scoring, card = review_receipt(run, reports, answers)
        register("score", scoring)
        if card["freeze_probe"]["evidence"] == "frozen":
            raise ValueError("居民冻结，拒绝计入巡查成绩")
        register("determinism", _resimulate(run, kit, ref["source_commit"], out / "kit.log"))
        register("video", render_video(run, kit, score=scoring))
        verification, data = verify(folders["video"], folders["boundary"], folders["determinism"],
                                    folders["localization"], reports=reports, answers=answers)
        register("verification", verification)
        if ocr:
            register("reading", audit_signs(run, None, scoring))
        for entry in receipt["receipts"].values():
            if sha256_file(runs / entry["file"]) != entry["sha256"]:
                raise ValueError("汇总过程中验收收据发生变化")
        atomic_write_text(out / "REPORT.md", _summary(out, folders, data))
        receipt.update(status="reviewed", report_sha256=sha256_file(out / "REPORT.md"))
    except BaseException as error:
        receipt.update(error=str(error))
        raise
    finally:
        save()
    return out, data
