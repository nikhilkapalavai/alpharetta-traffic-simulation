"""Model inputs. Every column is known at the moment the forecast is made.

`t` is the last finished hour and `target_ts = t + horizon` is the hour being forecast.
"""
import holidays
import numpy as np
import pandas as pd

from .config import PROCESSED, ROOT
from .io import load

REF = ROOT / "data" / "reference"

GROUPS = {
    "recent counts": ["now", "lag1", "lag2", "now_vs_usual", "lag1_vs_usual", "other_dir_vs_usual",
                      "left_lane_share", "right_lane_share"],
    "history": ["usual", "last_week", "yesterday", "yesterday_vs_usual"],
    "calendar": ["hour", "dow", "is_south", "holiday", "near_holiday", "school_day"],
    "weather forecast": ["fc_temp_c", "fc_precip_mm", "fc_wind_kmh", "fc_precip_3h"],
    "concerts": ["concert", "hours_to_8pm"],
    "nearby counters": ["buckhead_vs_usual", "old_alabama_vs_usual", "sr92_vs_usual"],
}
ALL = [c for g in GROUPS.values() for c in g]


def usual(s: pd.Series) -> pd.Series:
    """Median of the same weekday and hour over the previous four weeks."""
    return pd.concat([s.shift(168 * k) for k in range(1, 5)], axis=1).median(axis=1)


def school_days() -> set:
    off = pd.read_csv(REF / "school_2025.csv", parse_dates=["start", "end"])
    closed = {d for a, b in zip(off.start, off.end) for d in pd.date_range(a, b)}
    return {d for d in pd.date_range("2025-01-01", "2025-12-31") if d.weekday() < 5 and d not in closed}


def calendar(ts: pd.DatetimeIndex) -> pd.DataFrame:
    day = ts.normalize()
    hol = pd.to_datetime(sorted(holidays.US(years=[2024, 2025, 2026])))
    gap = np.abs(day.values[:, None] - hol.values[None, :]).min(axis=1) / np.timedelta64(1, "D")
    concerts = set(pd.read_csv(REF / "concerts_2025.csv", parse_dates=["date"]).date)
    show = day.isin(concerts)
    return pd.DataFrame({
        "hour": ts.hour, "dow": ts.weekday,
        "holiday": (gap == 0).astype(int), "near_holiday": ((gap > 0) & (gap <= 2)).astype(int),
        "school_day": day.isin(school_days()).astype(int),
        "concert": show.astype(int), "hours_to_8pm": np.where(show, 20 - ts.hour, 99)}, index=ts)


def flows() -> dict:
    h = load(PROCESSED / "hourly_counts.parquet")
    idx = pd.date_range("2025-01-01", "2025-12-31 23:00", freq="h")
    tot = h.groupby(["station", "direction", "ts"]).vehicles.sum().unstack(["station", "direction"]).reindex(idx)
    lane = h[h.station == "alpharetta"].pivot_table(index="ts", columns=["direction", "lane"], values="vehicles").reindex(idx)
    return {"total": tot, "lane": lane}


def build(horizon: int) -> pd.DataFrame:
    f = flows()
    tot, lane = f["total"], f["lane"]
    wx = load(PROCESSED / "weather.parquet").set_index("ts")
    wx["fc_precip_3h"] = wx.fc_precip_mm.rolling(3, min_periods=1).sum()
    near = {}
    for st in ("buckhead", "old_alabama", "sr92"):
        s = tot[st].sum(axis=1, min_count=2)
        near[f"{st}_vs_usual"] = s / usual(s).clip(lower=20)
    out = []
    for d, o in (("N", "S"), ("S", "N")):
        s, other = tot["alpharetta"][d], tot["alpharetta"][o]
        u, uo = usual(s), usual(other)
        x = pd.DataFrame({
            "now": s, "lag1": s.shift(1), "lag2": s.shift(2),
            "now_vs_usual": s / u, "lag1_vs_usual": (s / u).shift(1), "other_dir_vs_usual": other / uo,
            "left_lane_share": lane[d][4] / s, "right_lane_share": lane[d][1] / s, **near})
        x.index = x.index + pd.Timedelta(hours=horizon)  # from here on, indexed by the target hour
        x = x.reindex(s.index)
        x["usual"], x["last_week"], x["yesterday"] = u, s.shift(168), s.shift(24)
        x["yesterday_vs_usual"] = (s / u).shift(24)
        x = x.join(calendar(x.index)).join(wx[["fc_temp_c", "fc_precip_mm", "fc_wind_kmh", "fc_precip_3h"]])
        x["is_south"] = int(d == "S")
        x["direction"], x["horizon"], x["y"] = d, horizon, s
        x["target_ts"] = x.index
        out.append(x.reset_index(drop=True))
    df = pd.concat(out, ignore_index=True)
    return df[df.target_ts >= "2025-01-29"].dropna(subset=["usual", "now", "y"]).reset_index(drop=True)
