"""RoadCount: a small vehicle-counting network, designed and trained for these cameras.

Input : one still picture and the camera it came from.
Output: a coarse map of where vehicles are; the map sums to the count.

It learns from the counts of a large pretrained detector (teacher.py). Training from
scratch keeps it small enough to run on every camera, every minute, on a laptop.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

from .cameras import CAMERAS, FRAMES
from .config import REPORTS, ROOT

SIZE = (224, 126)  # width, height
CAMS = {c: i for i, c in enumerate(sorted(CAMERAS))}
MODEL = ROOT / "models" / "roadcount.pt"


class RoadCount(nn.Module):
    def __init__(self, cameras: int = len(CAMS), width: int = 24):
        super().__init__()
        def block(a, b, stride):
            return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))
        self.stem = nn.Sequential(block(3, width, 2), block(width, width, 1), block(width, 2 * width, 2))
        self.camera = nn.Embedding(cameras, 2 * width)  # each camera sees a different length of road
        self.body = nn.Sequential(block(2 * width, 3 * width, 1), block(3 * width, 3 * width, 2),
                                  block(3 * width, 3 * width, 1), nn.Dropout2d(0.1))
        self.head = nn.Conv2d(3 * width, 1, 1)
        nn.init.constant_(self.head.bias, -4.0)

    def density(self, x, cam):
        z = self.stem(x) + self.camera(cam)[:, :, None, None]
        return nn.functional.softplus(self.head(self.body(z)))

    def forward(self, x, cam):
        return self.density(x, cam).sum(dim=(1, 2, 3))


def picture(path) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    a = np.asarray(im.resize(SIZE, Image.BILINEAR), dtype=np.float32) / 255
    a = a.copy()
    a[:12] = 0  # hide the caption and logo row
    return torch.from_numpy(a).permute(2, 0, 1)


def augment(x: torch.Tensor) -> torch.Tensor:
    n = len(x)
    x = x * (0.75 + 0.5 * torch.rand(n, 1, 1, 1)) + 0.1 * (torch.rand(n, 1, 1, 1) - 0.5)
    return (x + 0.02 * torch.randn_like(x)).clamp(0, 1)


def split(d: pd.DataFrame, test_share: float = 0.25) -> pd.Series:
    """Alternate half-hour blocks: every fourth block is test, so light conditions match
    while neighboring pictures of the same vehicles never sit on both sides."""
    t = pd.to_datetime(d.file.str.extract(r"(\d{8}T\d{6})")[0], format="%Y%m%dT%H%M%S")
    block = ((t - pd.Timestamp("2026-01-01")).dt.total_seconds() // 1800).astype(int)
    return block % round(1 / test_share) == 0


def train(d: pd.DataFrame, epochs: int = 40, seed: int = 7):
    torch.manual_seed(seed)
    x = torch.stack([picture(FRAMES / f) for f in d.file])
    c = torch.tensor([CAMS[i] for i in d.camera_id])
    y = torch.tensor(d["count"].to_numpy(), dtype=torch.float32)
    m = RoadCount()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-3)
    steps = epochs * max(1, len(d) // 32)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps + epochs + 1)
    loss_fn = nn.PoissonNLLLoss(log_input=False)
    for _ in range(epochs):
        m.train()
        for i in torch.randperm(len(d)).split(32):
            if len(i) < 4:
                continue
            opt.zero_grad()
            loss_fn(m(augment(x[i]), c[i]), y[i]).backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
    return m.eval()


@torch.inference_mode()
def predict(m: RoadCount, d: pd.DataFrame) -> np.ndarray:
    out = []
    for i in range(0, len(d), 64):
        p = d.iloc[i:i + 64]
        out.append(m(torch.stack([picture(FRAMES / f) for f in p.file]), torch.tensor([CAMS[k] for k in p.camera_id])))
    return torch.cat(out).numpy()


def report(y, p, base) -> dict:
    y, p, base = map(np.asarray, (y, p, base))
    return dict(pictures=len(y), mean_count=round(float(y.mean()), 2), error=round(float(abs(p - y).mean()), 2),
                error_if_always_average=round(float(abs(base - y).mean()), 2),
                correlation=round(float(np.corrcoef(y, p)[0, 1]), 3) if len(y) > 2 and y.std() > 0 else None)


def main(epochs: int) -> None:
    d = pd.read_csv(ROOT / "data" / "teacher_labels.csv")
    d = d[d.camera_id.isin(CAMS) & np.array([(FRAMES / f).exists() for f in d.file])].reset_index(drop=True)
    te = split(d)
    t = time.time()
    m = train(d[~te], epochs)
    secs = time.time() - t
    d["roadcount"] = predict(m, d)
    d["test"] = te
    d["camera_average"] = d.camera_id.map(d[~te].groupby("camera_id")["count"].mean())
    MODEL.parent.mkdir(exist_ok=True)
    torch.save(m.state_dict(), MODEL)
    q = d[te]
    out = dict(train_pictures=int((~te).sum()), parameters=sum(p.numel() for p in m.parameters()),
               train_seconds=round(secs), test=report(q["count"], q.roadcount, q.camera_average),
               by_camera={CAMERAS[c][0]: report(g["count"], g.roadcount, g.camera_average) for c, g in q.groupby("camera_id")})
    d.to_csv(ROOT / "data" / "vision_predictions.csv", index=False)
    (REPORTS / "vision.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=40)
    main(p.parse_args().epochs)
