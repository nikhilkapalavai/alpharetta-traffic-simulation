"""Camera logger: rotates through GA 400 and Alpharetta cameras on 511GA.

Each picture on the site changes about every 15 minutes, so asking one camera every
minute wastes calls. This logger spreads its calls over many cameras instead: one every
7 seconds, about 8 a minute, inside 511GA's documented limit of 10. A camera that is
down is skipped for an hour. Two calls a minute stay free for the events feed, which
needs GA511_API_KEY.

Pictures stay on this computer (data/frames is git-ignored). GDOT's pages do not say
whether they may be redistributed, so they are never published.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
from PIL import Image

from .config import ROOT

FRAMES = ROOT / "data" / "frames"
LOG = ROOT / "data" / "camera_log.csv"
EVENTS = ROOT / "data" / "events_log.jsonl"
IMAGE_URL = "https://511ga.org/map/Cctv/{id}"
EVENTS_URL = "https://511ga.org/api/v2/get/event"
GAP_SECONDS = 7
RETRY_DOWN_SECONDS = 3600


def camera_table() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "reference" / "cameras.csv").set_index("id")


def is_placeholder(img: Image.Image) -> bool:
    """True for the black 'STREAM NOT AVAILABLE' card."""
    a = np.asarray(img.convert("RGB").resize((90, 50)))
    return float((a < 12).all(axis=2).mean()) > 0.9


def fetch(cam: int, session: requests.Session):
    r = session.get(IMAGE_URL.format(id=cam), params={"t": int(time.time())}, timeout=15)
    r.raise_for_status()
    return r.content, Image.open(io.BytesIO(r.content)).convert("RGB")


def log_events(session: requests.Session, key: str) -> int:
    r = session.get(EVENTS_URL, params={"key": key, "format": "json"}, timeout=20)
    r.raise_for_status()
    near = [e for e in r.json()
            if 33.95 < (e.get("Latitude") or 0) < 34.20 and -84.40 < (e.get("Longitude") or 0) < -84.15]
    with EVENTS.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "events": near}) + "\n")
    return len(near)


def run(minutes: float) -> None:
    FRAMES.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    key = os.environ.get("GA511_API_KEY")
    end = time.time() + minutes * 60
    s = requests.Session()
    s.headers["User-Agent"] = "python-requests (student traffic research)"
    last: dict[int, str] = {}  # the site repeats a picture until it changes; keep each one once
    next_try = {int(c): 0.0 for c in camera_table().index}
    events_at = 0.0
    with LOG.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["ts_utc", "camera_id", "status", "bytes", "brightness", "file"])
        while time.time() < end:
            t0 = time.time()
            cam = min(next_try, key=next_try.get)  # the camera that has waited longest
            now = datetime.now(timezone.utc)
            status, size, bright, name, wait = "error", 0, "", "", 300.0
            try:
                raw, img = fetch(cam, s)
                size, digest = len(raw), hashlib.sha1(raw).hexdigest()
                if is_placeholder(img):
                    status, wait = "down", RETRY_DOWN_SECONDS
                elif last.get(cam) == digest:
                    status = "same"
                else:
                    status, wait = "ok", 600.0
                    bright = round(float(np.asarray(img.convert("L")).mean()), 1)
                    (FRAMES / str(cam)).mkdir(exist_ok=True)
                    name = f"{cam}/{now:%Y%m%dT%H%M%S}.jpg"
                    (FRAMES / name).write_bytes(raw)
                    last[cam] = digest
            except (requests.RequestException, OSError) as e:
                status = f"error:{type(e).__name__}"
            next_try[cam] = max(time.time(), next_try[cam]) + wait
            w.writerow([now.isoformat(timespec="seconds"), cam, status, size, bright, name])
            f.flush()
            if key and time.time() - events_at > 60:
                events_at = time.time()
                try:
                    log_events(s, key)
                except (requests.RequestException, ValueError) as e:
                    print("events:", type(e).__name__, flush=True)
            time.sleep(max(0, GAP_SECONDS - (time.time() - t0)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--minutes", type=float, default=60)
    run(p.parse_args().minutes)
