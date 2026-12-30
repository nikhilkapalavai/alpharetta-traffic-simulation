"""Download hourly weather for Alpharetta from Open-Meteo (free, non-commercial).

Two versions are kept apart on purpose:
  * fc_*  : the forecast issued about 24 hours earlier. Safe to use as a model input.
  * obs_* : what the weather model later settled on. Used only to describe days,
            never as an input, because it was not known at forecast time.
"""
import argparse

import pandas as pd
import requests

from .config import LAT, LON, PROCESSED, TZ
from .io import save

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
VARS = ["temperature_2m", "precipitation", "wind_speed_10m"]


def fetch(start: str, end: str) -> pd.DataFrame:
    hourly = VARS + [f"{v}_previous_day1" for v in VARS]
    r = requests.get(URL, timeout=120, params={
        "latitude": LAT, "longitude": LON, "start_date": start, "end_date": end,
        "hourly": ",".join(hourly), "timezone": TZ})
    r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    names = {"temperature_2m": "temp_c", "precipitation": "precip_mm", "wind_speed_10m": "wind_kmh"}
    out = {"ts": df["time"]}
    for v, n in names.items():
        out[f"obs_{n}"] = df[v]
        out[f"fc_{n}"] = df[f"{v}_previous_day1"]
    # The clock repeats an hour in November; keep the first copy.
    return pd.DataFrame(out).drop_duplicates("ts").reset_index(drop=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    a = p.parse_args()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    d = fetch(a.start, a.end)
    save(d, PROCESSED / "weather.parquet")
    print(len(d), "hours,", d.isna().sum().to_dict())
