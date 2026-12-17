"""复用交叉评分库，冻结后检查独立序列。"""
import json
from pathlib import Path
import sys
from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.localization_mapping.probability_map.map_query import Depth, Laser, renderer, predict, summarize
from embodied_navigation.localization_mapping.probability_map.trajectory_score import _verified

data, dest = map(Path,sys.argv[1:])
runs = data/"runs"
assert _verified(dest/"A")[0] == _verified(dest/"E")[0]
render = renderer(runs/"livo-value-evidence/20261217-causal/render.so")
for name, kind, file in (("depth", Depth, "livo-joint-frontend/20261216-closed-loop/depth/Dynamic02.npz"),
                         ("avia", Laser, "livo-replay-evidence/20261216-sensors/M3DGR_Dynamic02/avia.npz")):
    source = kind(runs/file)
    paths = {}
    for arm in ("A","E"):
        paths[arm] = dest/(name+"-"+arm+".npz")
        predict(dest/arm, source, render, 1., paths[arm])
    result = summarize(paths)
    assert result["views"] == 14
    result["input_sha256"] = sha256_file(runs/file)
    (dest/(name+".json")).write_text(json.dumps(result,indent=2,allow_nan=False))
