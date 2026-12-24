"""在独立目录还原已固化补丁的前像，逐张检查全链，并核对原生构建副本。"""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

from embodied_navigation.localization_mapping.fast_livo2_source import (
    FAST_LIVO2_BUILD_PATCHES, FAST_LIVO2_VENDORED_PATCHES,
)

ROOT = Path(__file__).resolve().parents[2]
VENDOR = Path("third_party/fast_livo2")
PATCHES = VENDOR / "patches"


def verify(staged, scratch):
    """0007 还更新了仓外层级的配置和测试，正向检查保留这三份文件。"""
    shutil.copytree(ROOT / VENDOR, scratch / VENDOR)
    ordered = FAST_LIVO2_VENDORED_PATCHES + FAST_LIVO2_BUILD_PATCHES
    if tuple(sorted(p.name for p in (scratch / PATCHES).glob("*.patch"))) != ordered:
        raise RuntimeError("补丁目录与登记的有序链不一致")

    def apply(name, *args):
        """在临时副本中先检查补丁，再按指定方向应用。"""
        # 0001 内的路径从供应商源码根开始，其余补丁从工程根开始。
        base = [f"--directory={VENDOR}"] if name == ordered[0] else []
        for check in (["--check"], []):
            subprocess.run(["git", "apply", *base, *args, *check, PATCHES / name], cwd=scratch, check=True)

    # 同一次历史提交还追加过与补丁无关的测试和说明，先按历史边界截取前像。
    for name, lines in (("tests/native/dynanav_lio/CMakeLists.txt", 37),
                        ("tests/native/dynanav_lio/README.md", 105),
                        ("configs/simulation/dynanav/fastlivo_rtx_os1_32.yaml", None)):
        blob = subprocess.check_output(["git", "show", f"b314337:{name}"], cwd=ROOT)
        file = scratch / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"".join(blob.splitlines(keepends=True)[:lines]))
    special = FAST_LIVO2_VENDORED_PATCHES[6]
    apply(special, "-R", "--include=configs/*")
    for name in reversed(FAST_LIVO2_VENDORED_PATCHES):
        subset = [f"--include={VENDOR}/*"] if name == special else []
        apply(name, "-R", *subset)
    for name in ordered:
        apply(name)
        print(name, "通过")
    subprocess.run(["diff", "-qr", scratch / VENDOR, staged], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staged", type=Path, help="构建目录下 source/third_party/fast_livo2")
    with tempfile.TemporaryDirectory() as tmp:
        verify(parser.parse_args().staged, Path(tmp))
