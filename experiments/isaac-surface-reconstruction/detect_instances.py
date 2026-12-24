"""对训练图像独立运行本地通用实例分割，压缩保存查询所需的预测掩码。"""

import argparse
from collections import Counter
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from observations import Training, read_rgb


@torch.inference_mode()
def detect(train, weights, out, stride):
    """按给定步长对训练图像分割并压缩保存候选实例掩码。"""
    cv2.setNumThreads(2)
    names = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1.meta["categories"]
    model = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, box_score_thresh=.45)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval().cuda()
    out.mkdir(parents=True, exist_ok=False)
    elapsed, counts = [], Counter()
    records = {}
    for key in train.keys[::stride]:
        image = torch.from_numpy(read_rgb(train.root, key)).cuda().permute(2, 0, 1)/255.
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = model([image])[0]
        torch.cuda.synchronize()
        elapsed.append((time.perf_counter()-start)*1000.)
        scores = result["scores"].cpu().numpy()
        labels = [names[k] for k in result["labels"].tolist()]
        masks = result["masks"][:, 0].cpu().numpy() > .5
        np.savez_compressed(out/(key+".npz"), masks=np.packbits(masks, axis=2))
        records[key] = dict(labels=labels, scores=scores.tolist())
        counts.update(labels)
    summary = dict(weights=sha256_file(weights), training=sha256_file(train.root/"training.json"),
                   stride=stride, classes=dict(counts), predictions=records,
                   latency_ms=np.percentile(elapsed[1:], [50, 95]).tolist())
    atomic_write_json(out/"predictions.json", summary, indent=2)
    print(len(records), counts.most_common(12), summary["latency_ms"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stride", default=2, type=int)
    args = parser.parse_args()
    detect(Training.open(args.capture), args.weights, args.out, args.stride)
