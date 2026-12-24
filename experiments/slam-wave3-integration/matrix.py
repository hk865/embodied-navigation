"""按同一冻结测量流验证局部优化、逐束筛选和弱方向补救。评分另进程执行。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time

import yaml

from embodied_navigation.agent.adapters.midterm_revision import RevisionLink
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file


CASES = ("native", "geometry", "regularized", "combined")
CONTROLS = ("guard_only", "masked_guard", "guard_map", "combined_fixed", "combined_masked")
NO_BA = ("native", "guard_only", "masked_guard", "guard_map")
MAX_ATTEMPTS = 12
ROOT = Path(__file__).resolve().parents[2]


def save(file, record):
    """收据只写入独立运行目录。"""
    atomic_write_json(file, record, indent=2, ensure_ascii=False, allow_nan=False)


def git(*args):
    """冻结实际工作树的分支和改动。"""
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def profile(params, case, sequence, aiding):
    """各组共用同一支持域修复。保留原生输入和地图，让动态效果只经中端与守卫传递。"""
    dynamic = case not in ("native", "guard_only")
    guard = case == "combined" or case in CONTROLS
    ba = case not in NO_BA
    regularized = case in ("regularized", "combined", "combined_masked", "guard_map")
    params["midterm_dynamic"] = dict(enable=dynamic, filter_lio_input=False, clean_map=False,
                                    profile_id=1 if sequence == "lobby-walk" else 2)
    params["lio"]["guard"] = dict(enabled=guard, project=guard, ratio_enter=.008,
                                  ratio_recover=.020, ratio_early=.05)
    params["feedback"] = dict(optimize=ba, hot_swap=ba,
                              publication="regularized" if regularized else "geometry",
                              preserve_lio=case in ("combined", "combined_fixed", "guard_map"))
    if guard and sequence == "Corridor02":
        params["feedback"]["aiding_directory"] = str(aiding)


def prefix(path, n):
    """只读取原生位置、四元数和相机时钟；保留 17 位原文以逐值比较。"""
    with (path / "online.txt").open() as stream:
        rows = [stream.readline().split() for _ in range(n)]
    if any(len(row) != 23 for row in rows):
        raise ValueError(f"原生前缀不完整 {path}")
    return [(row[0], *row[15:22]) for row in rows]


def reference_prefix(reference, meta, sequence):
    """只接受同一冻结流的成功回放，既可选主矩阵、独立对照，也可选配对成功的复跑。"""
    receipt = load_json(reference / "receipt.json")
    if receipt["returncode"] or receipt["files"]["online.txt"] != sha256_file(reference / "online.txt"):
        raise ValueError("前缀参考未完成或轨迹已变更")
    root = reference.parent
    if (root / "matched.json").exists():
        match = load_json(root / "matched.json")
        if str(match["attempt"]) != reference.name:
            raise ValueError("该次历史复跑未配对成功")
        root = Path(match["original"])
    manifest = load_json(root / "manifest.json")
    if manifest["state"] != "complete" or any(
            manifest["inputs"][key] != meta[key] for key in ("input_sha256", "config_sha256")):
        raise ValueError("前缀参考和当前传感器流或基础配置不一致")
    # 动态序列从索引 7 起已可能按掩码剔除匹配，之后的估计不能用于选择启动前缀。
    return prefix(reference, 7 if sequence == "Dynamic03" else 16)


def filtered(command, out, options, expected):
    """按传感器记录边界早停。只在启动前缀相同时送完余下测量。"""
    path = Path(command[1])
    command[1] = "/dev/stdin"
    online = out / "online.txt"
    with path.open("rb") as source, subprocess.Popen(command, stdin=subprocess.PIPE, **options) as process:
        with process.stdin as pipe:
            # 按真实曝光次数检查，兼容不同图像和点云大小，避免按固定字节数预读不足。
            cameras = 0
            while header := source.read(13):
                kind, _, size = struct.unpack("<cQI", header)
                pipe.write(header)
                pipe.write(source.read(size))
                if kind != b"C":
                    continue
                cameras += 1
                if cameras < len(expected):
                    continue
                pipe.flush()
                if online.exists() and online.read_bytes().count(b"\n") >= len(expected):
                    if prefix(out, len(expected)) == expected:
                        shutil.copyfileobj(source, pipe, length=1024**2)
                    break
    if process.returncode:
        raise RuntimeError(f"原生回放异常 {out}")
    return 0 if prefix(out, len(expected)) == expected else 2


def replay(exe, source, out, case, aiding, domain, *, prefix_filter=None, frozen_config=None):
    """单独冻结每臂完整配置，运行结束后把修订、日志和轨迹摘要绑定在一起。"""
    out.mkdir()
    frozen = out / "config.yaml"
    if frozen_config is not None:
        shutil.copyfile(frozen_config, frozen)
    else:
        config = yaml.safe_load((source / "config.yaml").read_text())
        profile(config["/**"]["ros__parameters"], case, source.name, aiding)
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
    record = dict(returncode=rc, revisions=link.count, seconds=time.monotonic()-start, source=str(source),
                  config_sha256=sha256_file(frozen), command=command,
                  files={p.name: sha256_file(p) for p in sorted(out.glob("*.txt"))})
    save(out / "receipt.json", record)
    print(source.name, case, rc, round(record["seconds"], 2), flush=True)
    return rc


def run_case(exe, source, output, case, aiding, domain, expected, attempts):
    """首个完整匹配直接留在评分目录。不匹配则保留现场，绝不按最终轨迹筛选。"""
    out = output / case
    check = (lambda *args: filtered(*args, expected)) if expected else None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        rc = replay(exe, source, out, case, aiding, domain, prefix_filter=check)
        receipt = load_json(out / "receipt.json")
        row = dict(attempt=attempt, directory=case, returncode=rc, seconds=receipt["seconds"])
        if expected:
            actual = prefix(out, len(expected))
            mismatch = next((i for i, pair in enumerate(zip(actual, expected)) if pair[0] != pair[1]), None)
            row.update(matched=mismatch is None, first_mismatch=mismatch)
            if mismatch is not None:
                row.update(directory=f"unmatched/{case}/{attempt}", observed=actual[mismatch])
            receipt["pairing"] = row
            save(out / "receipt.json", receipt)
        attempts.append(dict(row, receipt_sha256=sha256_file(out / "receipt.json")))
        if not expected or row["matched"]:
            return rc
        rejected = output / row["directory"]
        rejected.parent.mkdir(parents=True, exist_ok=True)
        out.rename(rejected)
    raise RuntimeError(f"{case} 连续 {MAX_ATTEMPTS} 次启动前缀均未匹配")


def matrix(exe, source, output, aiding, domain, *, cases=CASES, reference=None):
    """拒绝把异源配置、不同程序或被改写的输入放进同一组比较。"""
    if len(set(cases)) != len(cases):
        raise ValueError("重复组名会写入同一输出目录")
    meta = load_json(source / "manifest.json")
    expected = reference_prefix(reference, meta, source.name) if reference else []
    for name, key in (("config.yaml", "config_sha256"), ("input.bin", "input_sha256")):
        if sha256_file(source / name) != meta[key]:
            raise ValueError(f"冻结输入摘要不符 {name}")
    changed = git("diff", "--name-only", "--diff-filter=ACMRT", "HEAD").splitlines()
    changed += git("ls-files", "--others", "--exclude-standard").splitlines()
    output.mkdir(parents=True)
    attempts = {case: [] for case in cases}
    evidence = dict(branch=git("branch", "--show-current"), commit=git("rev-parse", "HEAD"),
                    cases=cases, attempts=attempts, reference=str(reference) if reference else None,
                    prefix_length=len(expected), expected_prefix=expected,
                    status=git("status", "--short"), files={p: sha256_file(ROOT / p) for p in changed},
                    binary=sha256_file(exe), library=sha256_file(exe.parents[1]/"install/ros/lib/libfast_livo2_core.so"),
                    source=str(source), inputs=meta, state="running", frame="IMU", time="相机曝光纳秒",
                    aiding={name: sha256_file(aiding/name) for name in ("forward.txt", "visual.txt", "proprio.txt")}
                    if source.name == "Corridor02" else {})
    save(output / "manifest.json", evidence)
    errors = {}
    codes = []
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        tasks = [pool.submit(run_case, exe, source, output, case, aiding, domain+i, expected, attempts[case])
                 for i, case in enumerate(cases)]
        for case, task in zip(cases, tasks):
            try:
                codes.append(task.result())
            except Exception as error:
                errors[case] = str(error)
                codes.append(-1)
    evidence.update(codes=codes, errors=errors, state="failed" if any(codes) else "complete")
    save(output / "manifest.json", evidence)
    if evidence["state"] == "failed":
        raise RuntimeError(f"存在未完成回放，见分臂日志 {errors}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("exe", "source", "output", "aiding"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--domain", type=int, default=151)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--guard-only", action="store_true", help="单独核验守卫开启、热换和局部优化关闭")
    subset.add_argument("--cases", nargs="+", choices=CASES + CONTROLS, default=CASES, help="按组名指定回放")
    parser.add_argument("--reference", type=Path, help="逐值锁定启动前缀的既有回放组目录")
    args = parser.parse_args()
    matrix(args.exe.resolve(), args.source.resolve(), args.output.resolve(), args.aiding.resolve(), args.domain,
           cases=("guard_only",) if args.guard_only else args.cases,
           reference=args.reference.resolve() if args.reference else None)
