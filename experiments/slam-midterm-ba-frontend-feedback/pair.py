"""按原生启动前缀配对。参考臂和首次反馈前的帧数预先固定，配对过程不读评分真值。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil

from embodied_navigation.common.runtime_io import load_json, sha256_file
from matrix import CASES, SEQUENCES, prefix, revision, run_case, save


def match(binary, inputs, source, target, name):
    """以先进先出窗的外置臂为基准，核对输入和原生启动轨迹。"""
    directory = inputs / name
    meta = load_json(directory / "manifest.json")
    original = load_json(source / "manifest.json")
    if (original["executable"] != sha256_file(binary) or
            original["library"] != sha256_file(binary.parents[1] / "install/ros/lib/libfast_livo2_core.so")):
        raise ValueError("必须复用原矩阵二进制文件")
    for file, key in (("input.bin", "input_sha256"), ("config.yaml", "config_sha256")):
        if sha256_file(directory / file) != meta[key]:
            raise ValueError("输入不一致")
    reference = prefix(source / name / "fifo-1")
    out = target / name
    out.mkdir(parents=True, exist_ok=False)

    def pair(case):
        """优先复用启动轨迹一致的原结果，否则在限定次数内重放配对。"""
        mode, arm = case
        key = f"{mode}-{arm}"
        first = source / name / key
        if load_json(first / "receipt.json")["returncode"]:
            raise ValueError("原始矩阵未成功结束")
        if prefix(first) == reference:
            shutil.copytree(first, out / key)
            return key, 0
        for attempt in range(1, 17):
            trial = target / "attempts" / name / key / str(attempt)
            if run_case(binary, directory, trial, mode, arm, reference) == 0:
                shutil.copytree(trial, out / key)
                return key, attempt
        raise RuntimeError(f"未配对 {key}")

    with ThreadPoolExecutor(max_workers=3) as pool:
        attempts = dict(pool.map(pair, CASES))
    save(out / "matching.json", dict(
        attempts=attempts, reference="fifo-1", frames=16, inputs=meta, commit=revision("rev-parse", "HEAD"),
        status=revision("status", "--short"), scripts={p: sha256_file(Path(__file__).with_name(p))
                                                     for p in ("pair.py", "matrix.py")}))
    if all((target / item / "matching.json").exists() for item in SEQUENCES):
        receipt = load_json(source / "manifest.json")
        if receipt["state"] != "complete":
            raise ValueError("原始矩阵尚未完成")
        receipt["pairing"] = {item: load_json(target / item / "matching.json") for item in SEQUENCES}
        for item in SEQUENCES:
            if receipt["inputs"][item] != receipt["pairing"][item]["inputs"]:
                raise ValueError("配对输入与原矩阵不同")
        save(target / "manifest.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("source", type=Path, help="原始矩阵")
    parser.add_argument("target", type=Path, help="配对矩阵")
    parser.add_argument("sequence", choices=SEQUENCES)
    args = parser.parse_args()
    match(args.binary.resolve(), args.inputs.resolve(), args.source.resolve(), args.target.resolve(), args.sequence)
