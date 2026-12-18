"""核验发布件与既有校验文件的来源，保留本次正式输出的逐文件摘要。"""

import argparse
import json
from pathlib import Path

from embodied_navigation.common.runtime_io import sha256_file


def describe_sources(raw, data, hilti, calibration, template):
    sources = {}
    for name in ("Dynamic01", "Dynamic02", "Dynamic03", "Corridor02"):
        bag = raw / (name + ".bag")
        receipt = json.loads((raw / (name + ".bag.receipt.json")).read_text())
        digest = sha256_file(bag)
        if not receipt["verified"] or digest.lower() != receipt["sha256"].lower():
            raise ValueError(f"source checksum mismatch for {name}")
        sources[name] = dict(bag=str(bag.relative_to(data.parent)), sha256=digest, size=bag.stat().st_size,
                             reference_sha256=sha256_file(raw / (name + ".txt")))
        if name in ("Dynamic01", "Dynamic03"):
            saved = data / "cache/slam_baselines" / ("M3DGR_" + name)
            directory = saved / "sensors_livo_10hz_mcap"
            if not (directory / "metadata.yaml").exists():
                raise FileNotFoundError(directory)
            sources[name].update(cache_sha256=sha256_file(saved / "gt.tum"),
                                 sensor_cache=str(directory.relative_to(data.parent)))
    meta = json.loads((hilti / "extracted/full/manifest.json").read_text())
    stem = Path(meta["source"]).stem
    sources["Hilti_Exp18"] = dict(bag=str((hilti / meta["source"]).relative_to(data.parent)),
                                   sha256=meta["bag_sha256"], size=meta["source_bytes"], extracted=meta["sha256"],
                                   calibration_revision="e62017f907007fdc5ab8c721842e4ae7359d7f49",
                                   dense_sha256=sha256_file(hilti / (stem + "_imu.txt")),
                                   sparse_sha256=sha256_file(hilti / (stem + "_imu_3dof.txt")))
    sources["M3DGR_calibration"] = sha256_file(raw / "calibration.md")
    sources["D02_historical_mount"] = sha256_file(calibration / "dynamic02_vrpn_calib.json")
    sources["frontend_template"] = {p.name: sha256_file(p) for p in sorted(template.glob("*.yaml"))}
    sources["frontend_template"]["transport.xml"] = sha256_file(template / "transport.xml")
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "run", "raw", "hilti", "calibration", "template"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sources = describe_sources(args.raw, args.data, args.hilti, args.calibration, args.template)
    run = args.run
    files = [p for directory in sorted(run.iterdir()) if directory.name.startswith(("M3DGR_", "Hilti_"))
             for p in sorted(directory.rglob("*")) if p.is_file()]
    files.extend(sorted(run.glob("*-projection.json")))
    files.append(run / "reference_audit.json")
    outputs = {str(p.relative_to(run)): dict(sha256=sha256_file(p), bytes=p.stat().st_size) for p in files}
    report = json.dumps(dict(inputs=sources, outputs=outputs), indent=2) + "\n"
    (run / "input_output_checksums.json").write_text(report)
    print("核验输入及输出", len(sources), len(outputs))


if __name__ == "__main__":
    main()
