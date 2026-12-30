"""Camera logger: one still per camera per minute from 511GA.

511GA documents a limit of 10 calls a minute, so at most 8 cameras are followed,
which leaves 2 calls a minute for the events feed (needs GA511_API_KEY).
Pictures stay on this computer (data/frames is git-ignored); GDOT's pages do not
say whether they may be redistributed, so they are never published.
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
import requests
from PIL import Image

from .config import ROOT

FRAMES = ROOT / "data" / "frames"
LOG = ROOT / "data" / "camera_log.csv"
EVENTS = ROOT / "data" / "events_log.jsonl"
IMAGE_URL = "https://511ga.org/map/Cctv/{id}"
EVENTS_URL = "https://511ga.org/api/v2/get/event"
MAX_CAMERAS = 8

# id on 511GA -> (GDOT name, where it looks, GA 400 mile marker)
CAMERAS = {
    25048: ("GDOT-0836", "GA 400 N before SR 140", 14.6),
    25049: ("GDOT-0839", "GA 400 S at Mansell Rd", 16.3),
    24633: ("GDOT-0844", "GA 400 S at SR 120 / Old Milton", 19.5),
    24635: ("GDOT-0850", "GA 400 S past McFarland Pkwy", 22.7),
    24846: ("GDOT-0852", "GA 400 S past McFarland Pkwy", 23.7),
    24636: ("GDOT-0853", "GA 400 N at McFarland Pkwy", 23.9),
    25054: ("GDOT-0854", "GA 400 S before McFarland Pkwy", 25.2),
    23456: ("ALPH-0037", "Haynes Bridge Rd at Woodhaven Way", None),
}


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
    assert len(CAMERAS) <= MAX_CAMERAS, "stay inside 511GA's 10 calls a minute"
    FRAMES.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    key = os.environ.get("GA511_API_KEY")
    end = time.time() + minutes * 60
    last: dict[int, str] = {}  # the site repeats a picture for a few minutes; keep each one once
    s = requests.Session()
    s.headers["User-Agent"] = "python-requests (student traffic research)"
    with LOG.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["ts_utc", "camera_id", "status", "bytes", "brightness", "file"])
        while time.time() < end:
            t0 = time.time()
            for cam in CAMERAS:
                now = datetime.now(timezone.utc)
                status, size, bright, name = "error", 0, "", ""
                try:
                    raw, img = fetch(cam, s)
                    size = len(raw)
                    digest = hashlib.sha1(raw).hexdigest()
                    if is_placeholder(img):
                        status = "down"
                    elif last.get(cam) == digest:
                        status = "same"
                    else:
                        status = "ok"
                        bright = round(float(np.asarray(img.convert("L")).mean()), 1)
                        d = FRAMES / str(cam)
                        d.mkdir(exist_ok=True)
                        name = f"{cam}/{now:%Y%m%dT%H%M%S}.jpg"
                        (FRAMES / name).write_bytes(raw)
                        last[cam] = digest
                except (requests.RequestException, OSError) as e:
                    status = f"error:{type(e).__name__}"
                w.writerow([now.isoformat(timespec="seconds"), cam, status, size, bright, name])
                time.sleep(1)
            f.flush()
            if key:
                try:
                    log_events(s, key)
                except (requests.RequestException, ValueError) as e:
                    print("events:", type(e).__name__, flush=True)
            time.sleep(max(0, 60 - (time.time() - t0)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--minutes", type=float, default=60)
    run(p.parse_args().minutes)
