"""按同一冻结测量流验证局部优化、逐束筛选和弱方向补救。评分另进程执行。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import time

import yaml

from embodied_navigation.agent.adapters.midterm_revision import RevisionLink
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file


CASES = ("native", "feedback", "dynamic", "combined")
ROOT = Path(__file__).resolve().parents[2]


def save(file, record):
    """收据只写入独立运行目录。"""
    atomic_write_json(file, record, indent=2, ensure_ascii=False, allow_nan=False)


def git(*args):
    """冻结实际工作树的分支和改动。"""
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def profile(params, case, sequence, aiding):
    """各组共用同一支持域修复。保留原生输入和地图，让动态效果只经中端与守卫传递。"""
    dynamic = case in ("dynamic", "combined")
    guard = case in ("combined", "guard_only")
    ba = case not in ("native", "guard_only")
    params["midterm_dynamic"] = dict(enable=dynamic, filter_lio_input=False, clean_map=False,
                                    profile_id=1 if sequence == "lobby-walk" else 2)
    params["lio"]["guard"] = dict(enabled=guard, project=guard, ratio_enter=.008,
                                  ratio_recover=.020, ratio_early=.05)
    params["feedback"] = dict(optimize=ba, hot_swap=ba)
    if guard and sequence == "Corridor02":
        params["feedback"]["aiding_directory"] = str(aiding)


def replay(exe, source, out, case, aiding, domain, *, prefix_filter=None):
    """单独冻结每臂完整配置，运行结束后把修订、日志和轨迹摘要绑定在一起。"""
    out.mkdir()
    config = yaml.safe_load((source / "config.yaml").read_text())
    profile(config["/**"]["ros__parameters"], case, source.name, aiding)
    frozen = out / "config.yaml"
    frozen.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    env = dict(os.environ, DEMO_RUN_DIR=str(out), ROS_LOG_DIR=str(out / "roslog"),
               ROS_AUTOMATIC_DISCOVERY_RANGE="OFF", ROS_DOMAIN_ID=str(domain))
    start = time.monotonic()
    with RevisionLink(out) as link, (out / "run.log").open("xb") as log:
        command = [str(exe), str(source / "input.bin"), str(out), "--revision-fd", str(link.fd),
                   "--ros-args", "--params-file", str(frozen)]
        options = dict(env=env, pass_fds=(link.fd,), stdout=log, stderr=subprocess.STDOUT)
        if prefix_filter is None:
            rc = subprocess.run(command, **options).returncode
        else:
            rc = prefix_filter(command, out, options)
    record = dict(returncode=rc, revisions=link.count, seconds=time.monotonic()-start,
                  config_sha256=sha256_file(frozen), command=command,
                  files={p.name: sha256_file(p) for p in sorted(out.glob("*.txt"))})
    save(out / "receipt.json", record)
    print(source.name, case, rc, round(record["seconds"], 2), flush=True)
    return rc


def matrix(exe, source, output, aiding, domain, *, guard_only=False):
    """拒绝把异源配置、不同程序或被改写的输入放进同一组比较。"""
    output.mkdir(parents=True)
    meta = load_json(source / "manifest.json")
    for name, key in (("config.yaml", "config_sha256"), ("input.bin", "input_sha256")):
        if sha256_file(source / name) != meta[key]:
            raise ValueError(f"冻结输入摘要不符 {name}")
    changed = git("diff", "--name-only", "--diff-filter=ACMRT", "HEAD").splitlines()
    changed += git("ls-files", "--others", "--exclude-standard").splitlines()
    evidence = dict(branch=git("branch", "--show-current"), commit=git("rev-parse", "HEAD"),
                    status=git("status", "--short"), files={p: sha256_file(ROOT / p) for p in changed},
                    binary=sha256_file(exe), library=sha256_file(exe.parents[1]/"install/ros/lib/libfast_livo2_core.so"),
                    source=str(source), inputs=meta, state="running", frame="IMU", time="相机曝光纳秒",
                    aiding={name: sha256_file(aiding/name) for name in ("forward.txt", "visual.txt", "proprio.txt")}
                    if source.name == "Corridor02" else {})
    save(output / "manifest.json", evidence)
    cases = ("guard_only",) if guard_only else CASES
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        tasks = [pool.submit(replay, exe, source, output/case, case, aiding, domain+i)
                 for i, case in enumerate(cases)]
        evidence["codes"] = [task.result() for task in tasks]
    evidence["state"] = "failed" if any(evidence["codes"]) else "complete"
    save(output / "manifest.json", evidence)
    if evidence["state"] == "failed":
        raise RuntimeError("存在未完成回放，见分臂日志")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("exe", "source", "output", "aiding"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--domain", type=int, default=151)
    parser.add_argument("--guard-only", action="store_true", help="单独核验守卫开启、热换和局部优化关闭")
    args = parser.parse_args()
    matrix(args.exe.resolve(), args.source.resolve(), args.output.resolve(), args.aiding.resolve(), args.domain,
           guard_only=args.guard_only)
