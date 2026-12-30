"""Label camera pictures with a standard pretrained detector (torchvision, trained on COCO).

It is slow (seconds per picture on a laptop) but needs no labels of our own. Its counts
teach the small network in vision.py. Only vehicles on the road area of each camera count.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
from torchvision.transforms.functional import to_tensor

from .cameras import FRAMES
from .config import ROOT

VEHICLES = {3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}
OUT = ROOT / "data" / "teacher_labels.csv"
BANNER = 22  # pixels of caption text along the top of each picture


SIZES = (800,)  # adding a second pass at 480 found few extra vehicles and doubled the time
MIN_SCORE = 0.35


def load_teacher():
    m = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1, box_score_thresh=MIN_SCORE,
                                   box_detections_per_img=200)
    return m.eval()


@torch.inference_mode()
def detect(model, img: Image.Image) -> list:
    x, found = to_tensor(img), []
    for size in SIZES:
        model.transform.min_size = (size,)
        r = model([x])[0]
        for b, l, s in zip(r["boxes"].numpy(), r["labels"].tolist(), r["scores"].tolist()):
            if l in VEHICLES and (b[1] + b[3]) / 2 > BANNER and (b[2] - b[0]) < 0.6 * img.width:
                found.append((*b.round(1), s))
    # the same vehicle is often found twice: as both a car and a truck
    keep = []
    for d in sorted(found, key=lambda d: -d[4]):
        if all(iou(d, k) < 0.45 and inside(d, k) < 0.8 for k in keep):
            keep.append(d)
    return keep


def inside(a, b) -> float:
    """Share of the smaller box that lies within the larger one."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return max(0, w) * max(0, h) / max(small, 1e-6)


def iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def draw(img: Image.Image, boxes: list) -> Image.Image:
    img = img.copy()
    d = ImageDraw.Draw(img)
    for b in boxes:
        d.rectangle(b[:4], outline=(255, 60, 60))
    d.text((6, img.height - 14), f"{len(boxes)}", fill=(255, 255, 0))
    return img


def main(limit: int, part: int, parts: int) -> None:
    """Label new pictures. Several copies can share the work: --part 0 --parts 3, and so on."""
    done = set(pd.read_csv(OUT).file) if OUT.exists() else set()
    todo = [f for f in sorted(FRAMES.glob("*/*.jpg"), key=lambda f: f.name) if f"{f.parent.name}/{f.name}" not in done]
    todo = todo[part::parts][:limit]
    if not todo:
        return print("nothing new to label")
    model, rows = load_teacher(), []
    for f in todo:
        img = Image.open(f).convert("RGB")
        b = detect(model, img)
        rows.append(dict(file=f"{f.parent.name}/{f.name}", camera_id=int(f.parent.name), count=len(b), width=img.width, height=img.height,
                         boxes=json.dumps([[float(v) for v in x[:4]] for x in b])))
    # one write at the end keeps parallel copies from mixing rows
    pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    print(len(rows), "labelled")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=10_000)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    a = p.parse_args()
    main(a.limit, a.part, a.parts)
