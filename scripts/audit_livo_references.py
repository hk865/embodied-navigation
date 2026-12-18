"""只读原始录包与参考文件，复核测量点、采样时间和位置参考。"""

import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.backend.corridor_reference import audit_endpoint
from embodied_navigation.localization_mapping.backend.replay_reference import audit_dynamic, audit_hilti, audit_outdoor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("m3dgr", "dynamic-cache", "outdoor-cache", "mount", "hilti-cache", "hilti-calibration", "run"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    results = {"Hilti_Exp18": audit_hilti(args.hilti_cache, args.run / "Hilti_Exp18", args.hilti_calibration)}
    cal = args.m3dgr / "calibration.md"
    for name in ("Dynamic01", "Dynamic02"):
        results[name] = audit_dynamic(args.m3dgr / (name + ".bag"), args.m3dgr / (name + ".txt"),
                                     cal, args.mount, args.dynamic_cache / "gt.tum" if name == "Dynamic01" else None)
    results["Dynamic03"] = audit_outdoor(args.m3dgr / "Dynamic03.bag", args.m3dgr / "Dynamic03.txt",
                                          args.outdoor_cache / "gt.tum")
    endpoint = audit_endpoint(args.m3dgr / "Corridor02.bag", cal, args.m3dgr / "Corridor02.txt")
    for path, data in (("reference_audit.json", results), ("M3DGR_Corridor02/endpoint.json", endpoint)):
        (args.run / path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        print(path)


if __name__ == "__main__":
    main()
