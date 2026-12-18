"""离线 GPU 行人代理。结果仅供评分，不向任何估计器发消息。"""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torchvision


def infer(output, seq, model, model_hash):
    colors = np.load(output / f"{seq}.bgr.npy", mmap_mode="r")
    with np.load(output / f"{seq}.aligned.npz") as source:
        t = source["rgb_ns"]
        depth_t = source["depth_ns"]
        depth = source["depth"]
    if depth.shape != colors.shape[:-1] or len(t) != len(colors):
        raise ValueError(seq)
    masks = np.zeros_like(depth, dtype=np.bool_)
    strict = np.zeros_like(depth, dtype=np.bool_)
    counts, confidences = [], []
    start = time.monotonic()
    for b in range(0, len(t), 4):
        rgb = np.ascontiguousarray(colors[b:b+4, :, :, ::-1])
        tensor = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(device="cuda", dtype=torch.float32) / 255
        predictions = model(list(tensor))
        for j, result in enumerate(predictions, start=b):
            use = (result["labels"] == 1) & (result["scores"] >= .70)
            scores = result["scores"][use]
            pixels = result["masks"][use, 0] >= .50
            masks[j] = pixels.any(0).cpu().numpy()
            strict[j] = pixels[scores >= .90].any(0).cpu().numpy()
            counts.append(int(len(scores)))
            confidences.extend(scores.cpu().tolist())
        if b % 100 == 0:
            print(seq, b, len(t), time.monotonic()-start, flush=True)
    np.savez_compressed(output / f"{seq}.npz",
                        t=t.astype(float)*1e-9, depth_t=depth_t.astype(float)*1e-9,
                        rgb_ns=t, depth_ns=depth_t, mask=masks, strict=strict, depth=depth,
                        count=np.array(counts, dtype=np.int32),
                        scores=np.array(confidences, dtype=np.float32))
    meta = dict(dataset=seq, device=torch.cuda.get_device_name(), model="maskrcnn_resnet50_fpn_v2",
                model_sha256=model_hash, torch=torch.__version__, torchvision=torchvision.__version__,
                dtype="float32", batch=4, n=len(t), detected_frames=int(np.count_nonzero(counts)),
                detected_objects=int(sum(counts)), size=list(masks.shape), seconds=time.monotonic()-start,
                fraction=float(masks.mean()), strict_fraction=float(strict.mean()))
    print(meta, flush=True)
    (output / f"{seq}.detections.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(0)
    weights = Path(sys.argv[1])
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    expected = json.loads(weights.with_suffix(".receipt.json").read_text())["sha256"]
    if digest != expected:
        raise ValueError("invalid model hash")
    network = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
    network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    network = network.eval().cuda()
    with torch.inference_mode():
        for sequence in sys.argv[3:]:
            infer(Path(sys.argv[2]), sequence, network, digest)
