"""从原回放输入提取相机人像，隔离系统 ROS 和带 GPU 的推理解释器。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import numpy as np


def extract(bag, fd):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image
    import rosbag2_py as rb
    reader = rb.SequentialReader()
    reader.open(rb.StorageOptions(uri=str(bag), storage_id="mcap"), rb.ConverterOptions("", ""))
    with os.fdopen(fd, "wb") as stream:
        start = None
        while reader.has_next():
            topic, packet, t = reader.read_next()
            if start is None:
                start = t
            if t >= start + 30000000000:
                break
            if topic == "/camera/color/image_raw":
                msg = deserialize_message(packet, Image)
                assert (msg.height, msg.width, msg.encoding, msg.step) == (480, 640, "bgr8", 1920)
                stamp = msg.header.stamp.sec*1000000000 + msg.header.stamp.nanosec
                stream.write(struct.pack("<Q", stamp))
                stream.write(msg.data)


def images(bag):
    r, w = os.pipe()
    p = subprocess.Popen(["/usr/bin/python3", "-B", __file__, str(bag), "--fd", str(w)], pass_fds=[w])
    os.close(w)
    with os.fdopen(r, "rb") as stream:
        while raw := stream.read(8):
            t, = struct.unpack("<Q", raw)
            yield t, np.frombuffer(stream.read(640*480*3), np.uint8).reshape(480,640,3)
    if p.wait():
        raise ValueError("image reader failed")


def segment(data, out):
    import torch
    import torchvision
    weights = data/"models/perception/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth"
    net = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
    net.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    net = net.eval().cuda()
    payload = dict(torch=torch.__version__, torchvision=torchvision.__version__,
                   weights=str(weights), sha256=hashlib.file_digest(weights.open("rb"), "sha256").hexdigest())
    for seq in ("Dynamic01", "Dynamic03"):
        bag = data/"cache/slam_baselines"/("M3DGR_"+seq)/"sensors_livo_10hz_mcap"
        stamps, labels, counts = [], [], []
        with torch.inference_mode():
            for t, img in images(bag):
                rgb = torch.from_numpy(img[:,:,::-1].copy()).cuda().permute(2,0,1)/255.
                pred = net([rgb])[0]
                selected = (pred["labels"] == 1) & (pred["scores"] >= .75)
                masks = (pred["masks"][selected,0] >= .60).cpu().numpy()
                lab = np.zeros((480,640), dtype=np.uint8)
                for j, mask in enumerate(masks, 1):
                    lab[mask & (lab==0)] = j
                counts.append(len(masks))
                stamps.append(t)
                labels.append(lab)
        path = out/(seq+".npz")
        np.savez_compressed(path, time_ns=stamps, labels=labels)
        payload[seq] = dict(images=len(stamps), with_people=sum(n>0 for n in counts),
                            detections=sum(counts), sha256=hashlib.file_digest(path.open("rb"),"sha256").hexdigest())
        print(seq, payload[seq], flush=True)
    (out/"detector.json").write_text(json.dumps(payload,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fd", type=int)
    args = parser.parse_args()
    if args.fd is not None:
        extract(args.data, args.fd)
    else:
        segment(args.data, args.out)
