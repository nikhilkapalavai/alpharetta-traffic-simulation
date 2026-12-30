"""RoadCount: a small vehicle-counting network, designed and trained for these cameras.

Input : one still traffic picture.
Output: a grid saying how many vehicles are centered in each cell. The grid adds up to the count.

It learns from a large pretrained detector (teacher.py): both how many vehicles there are and
where. No camera identity is given to it, so it can be tried on cameras it has never seen.

Daylight only: at night the detector mostly sees headlight glare and answers "no vehicles", so
its night labels are wrong and would teach the network that dark roads are empty.
"""
import argparse
import json
import time
import zlib

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

from .cameras import FRAMES, camera_table
from .config import REPORTS, ROOT

SIZE = (448, 252)  # width, height
STRIDE = 8
GRID = (SIZE[1] // STRIDE + (SIZE[1] % STRIDE > 0), SIZE[0] // STRIDE)  # rows, columns
MODEL = ROOT / "models" / "roadcount.pt"
LABELS = ROOT / "data" / "teacher_labels.csv"
DAYLIGHT = (8 * 60, 17 * 60 + 15)  # minutes after midnight, late December: sun up 7:42 to 17:38


class RoadCount(nn.Module):
    def __init__(self, width: int = 20):
        super().__init__()

        def block(a, b, stride=1, dilation=1):
            return nn.Sequential(nn.Conv2d(a, b, 3, stride, dilation, dilation, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))

        w = width
        self.near = nn.Sequential(block(3, w, 2), block(w, 2 * w, 2), block(2 * w, 2 * w), block(2 * w, 3 * w, 2), block(3 * w, 3 * w))
        self.far = nn.Sequential(block(3 * w, 3 * w, 1, 2), block(3 * w, 3 * w, 1, 4), block(3 * w, 3 * w, 1, 8))  # wider view for big vehicles
        self.head = nn.Sequential(block(6 * w, 2 * w), nn.Dropout2d(0.1), nn.Conv2d(2 * w, 1, 1))
        nn.init.constant_(self.head[-1].bias, -5.0)

    def density(self, x):
        a = self.near(x)
        return nn.functional.softplus(self.head(torch.cat([a, self.far(a)], 1)))[:, 0]

    def forward(self, x):
        return self.density(x).sum(dim=(1, 2))


def picture(path) -> torch.Tensor:
    a = np.asarray(Image.open(path).convert("RGB").resize(SIZE, Image.BILINEAR), dtype=np.uint8).copy()
    a[:22] = 0  # hide the caption row
    return torch.from_numpy(a).permute(2, 0, 1)


def target(boxes: list, width: int, height: int) -> torch.Tensor:
    """Spread each vehicle over its nearest cells, so every vehicle adds exactly 1."""
    g = np.zeros(GRID, np.float32)
    yy, xx = np.mgrid[:GRID[0], :GRID[1]]
    for x0, y0, x1, y1 in boxes:
        cx, cy = (x0 + x1) / 2 * SIZE[0] / width / STRIDE - 0.5, (y0 + y1) / 2 * SIZE[1] / height / STRIDE - 0.5
        s = min(2.0, max(0.7, (x1 - x0) * SIZE[0] / width / STRIDE / 4))
        k = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
        g += (k / k.sum()).astype(np.float32)
    return torch.from_numpy(g)


def load_labels() -> pd.DataFrame:
    d = pd.read_csv(LABELS).drop_duplicates("file")
    d = d[np.array([(FRAMES / f).exists() for f in d.file])].reset_index(drop=True)
    d["ts"] = pd.to_datetime(d.file.str.extract(r"(\d{8}T\d{6})")[0], format="%Y%m%dT%H%M%S")
    local = d.ts.dt.tz_localize("UTC").dt.tz_convert("America/New_York")
    minute = local.dt.hour * 60 + local.dt.minute
    return d[minute.between(*DAYLIGHT)].reset_index(drop=True)


def held_out(camera_id) -> bool:
    return zlib.crc32(str(camera_id).encode()) % 5 == 0


def split(d: pd.DataFrame) -> pd.Series:
    """Two honest tests. 'new camera': about one camera in five is never trained on, picked by its
    number so the list stays the same when more cameras or pictures arrive.
    'new time': the latest fifth of the collection period, on cameras that were trained on."""
    late = d.ts >= d.ts.quantile(0.8)
    return pd.Series(np.where(d.camera_id.map(held_out), "new camera", np.where(late, "new time", "train")), d.index)


def augment(x: torch.Tensor, g: torch.Tensor):
    if torch.rand(()) < 0.5:
        x, g = x.flip(3), g.flip(2)
    n = len(x)
    x = x * (0.7 + 0.6 * torch.rand(n, 1, 1, 1)) + 0.15 * (torch.rand(n, 1, 1, 1) - 0.5)
    gray = torch.rand(n, 1, 1, 1) < 0.3
    x = torch.where(gray, x.mean(1, keepdim=True).expand_as(x), x)
    return (x + 0.02 * torch.randn_like(x)).clamp(0, 1), g


def train(d: pd.DataFrame, epochs: int, seed: int = 7) -> RoadCount:
    torch.manual_seed(seed)
    x = torch.stack([picture(FRAMES / f) for f in d.file])
    g = torch.stack([target(json.loads(b), w, h) for b, w, h in zip(d.boxes, d.width, d.height)])
    m, size = RoadCount(), 8
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-3)
    batches = len(d) // size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=max(4, epochs * batches))
    for _ in range(epochs):
        m.train()
        for i in torch.randperm(len(d))[: batches * size].split(size):
            a, b = augment(x[i].float() / 255, g[i])
            p = m.density(a)
            where = (p - b * torch.log(p + 1e-6)).sum((1, 2)).mean()  # Poisson fit in every cell
            count = nn.functional.smooth_l1_loss(torch.sqrt(p.sum((1, 2)) + 0.25), torch.sqrt(b.sum((1, 2)) + 0.25))
            opt.zero_grad()
            (0.1 * where + count).backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
    return m.eval()


@torch.inference_mode()
def predict(m: RoadCount, files) -> np.ndarray:
    files = list(files)
    return np.concatenate([m(torch.stack([picture(FRAMES / f) for f in files[i:i + 16]]).float() / 255).numpy() for i in range(0, len(files), 16)])


def report(y, p, base) -> dict:
    y, p, base = (np.asarray(v, float) for v in (y, p, base))
    return dict(pictures=len(y), cameras=None, mean_count=round(y.mean(), 2), error=round(abs(p - y).mean(), 2),
                error_if_always_average=round(abs(base - y).mean(), 2),
                correlation=round(float(np.corrcoef(y, p)[0, 1]), 3) if len(y) > 2 and y.std() > 0 else None)


def main(epochs: int) -> None:
    d = load_labels()
    d["split"] = split(d)
    tr = d[d.split == "train"]
    t = time.time()
    m = train(tr, epochs)
    secs = round(time.time() - t)
    t = time.time()
    d["roadcount"] = predict(m, d.file)
    ms = 1000 * (time.time() - t) / len(d)
    MODEL.parent.mkdir(exist_ok=True)
    torch.save(m.state_dict(), MODEL)
    out = dict(train_pictures=len(tr), train_cameras=int(tr.camera_id.nunique()), parameters=sum(p.numel() for p in m.parameters()),
               train_seconds=secs, ms_per_picture=round(ms))
    for name, q in d[d.split != "train"].groupby("split"):
        base = q.camera_id.map(tr.groupby("camera_id")["count"].mean()).fillna(tr["count"].mean())
        out[name] = {**report(q["count"], q.roadcount, base), "cameras": int(q.camera_id.nunique())}
    names = camera_table()
    d["camera"], d["group"] = d.camera_id.map(names.name), d.camera_id.map(names.group)
    d.drop(columns="boxes").to_csv(ROOT / "data" / "vision_predictions.csv", index=False)
    (REPORTS / "vision.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=40)
    main(p.parse_args().epochs)
