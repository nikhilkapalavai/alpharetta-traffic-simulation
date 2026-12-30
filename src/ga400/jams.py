"""Morning jams on GA 400 South in Alpharetta: label them, then forecast them.

There is no public speed feed, but a jam leaves a mark in the counts. When a road
breaks down it carries FEWER vehicles even though more people want to use it.

Label: on a weekday that is not a holiday, a morning is jammed when the lowest hourly
flow between 7 and 10 a.m. is under 85% of the 6 a.m. flow, and flow recovers by
10 a.m. to 1 p.m. The recovery rule keeps out snow days, when flow falls and stays low.
"""
import holidays
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import PROCESSED, REPORTS
from .features import flows, school_days
from .io import load, save

THRESHOLD = 0.85
TEST_START = "2025-04-01"


def label(threshold: float = THRESHOLD) -> pd.DataFrame:
    s = flows()["total"]["alpharetta"]["S"]
    p = s.to_frame("v").assign(date=s.index.normalize(), h=s.index.hour).pivot(index="date", columns="h", values="v")
    us = pd.to_datetime(sorted(holidays.US(years=[2025])))
    d = p[(p.index.weekday < 5) & ~p.index.isin(us)]
    low = d[[7, 8, 9]].min(axis=1)
    out = pd.DataFrame({"flow_4am": d[4], "flow_6am": d[6], "low_7_10": low, "ratio": low / d[6]})
    out["recovers"] = d[[10, 11, 12]].max(axis=1) > low * 1.05
    out["jam"] = ((out.ratio < threshold) & out.recovers).astype(int)
    out["vehicles_lost"] = (d[6] - d[[7, 8, 9]]).clip(lower=0).sum(axis=1).where(out.jam == 1, 0)
    return out


def inputs(d: pd.DataFrame) -> pd.DataFrame:
    day = d.index
    wx = load(PROCESSED / "weather.parquet").set_index("ts")
    am = wx[wx.index.hour.isin(range(5, 10))]
    rain = am.fc_precip_mm.groupby(am.index.normalize()).sum()
    cold = am.fc_temp_c.groupby(am.index.normalize()).min()
    hol = pd.to_datetime(sorted(holidays.US(years=[2024, 2025, 2026])))
    gap = np.abs(day.values[:, None] - hol.values[None, :]).min(axis=1) / np.timedelta64(1, "D")
    x = pd.DataFrame({
        "friday": (day.weekday == 4).astype(int), "monday": (day.weekday == 0).astype(int),
        "school_day": day.isin(school_days()).astype(int), "near_holiday": (gap <= 3).astype(int),
        "rain_mm": np.log1p(rain.reindex(day).values), "freezing": (cold.reindex(day).values <= 0).astype(int)}, index=day)
    x["last_week"] = d.ratio.reindex(day - pd.Timedelta(days=7)).values
    x["yesterday"] = d.ratio.shift(1).values
    # 4 a.m. traffic against its usual level: known at 5 a.m., before the jam forms
    prev = pd.concat([d.flow_4am.reindex(day - pd.Timedelta(days=7 * k)).reset_index(drop=True) for k in range(1, 5)], axis=1)
    x["early_traffic"] = d.flow_4am.values / prev.median(axis=1).values
    return x.fillna(x.median())


def walk_forward(d: pd.DataFrame, x: pd.DataFrame) -> pd.Series:
    prob = pd.Series(np.nan, index=d.index)
    for wk in pd.date_range(TEST_START, "2025-12-31", freq="W-MON").union([pd.Timestamp(TEST_START)]):
        te = (d.index >= wk) & (d.index < wk + pd.Timedelta(days=7)) & prob.isna().values
        tr = d.index < wk
        if te.any():
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(x[tr], d.jam[tr])
            prob[te] = m.predict_proba(x[te])[:, 1]
    return prob


def score(y: pd.Series, p: pd.Series) -> dict:
    return dict(days=len(y), correct=int((y == p).sum()), accuracy_pct=round(100 * (y == p).mean(), 1),
                jams=int(y.sum()), jams_caught=int(((y == 1) & (p == 1)).sum()),
                clear_days=int((y == 0).sum()), clear_caught=int(((y == 0) & (p == 0)).sum()))


def main() -> None:
    d = label()
    x = inputs(d)
    night = x.drop(columns="early_traffic")
    d["p_5am"], d["p_night_before"] = walk_forward(d, x), walk_forward(d, night)
    t = d[d.index >= TEST_START]
    last = d.jam.reindex(t.index - pd.Timedelta(days=7)).set_axis(t.index)
    rules = {"always jammed": pd.Series(1, t.index),
             "same as last week": last.fillna(1).astype(int),
             "Mon-Thu jammed, Fri clear": pd.Series((t.index.weekday != 4).astype(int), t.index),
             "model, night before": (t.p_night_before >= 0.5).astype(int),
             "model, 5 a.m.": (t.p_5am >= 0.5).astype(int)}
    out = pd.DataFrame([dict(method=k, **score(t.jam, v)) for k, v in rules.items()])
    REPORTS.mkdir(exist_ok=True)
    out.to_csv(REPORTS / "jam_metrics.csv", index=False)
    save(d.reset_index(names="date"), PROCESSED / "jams.parquet")
    print(out.to_string(index=False))
    print("jam days", int(d.jam.sum()), "of", len(d), "| by weekday", d.groupby(d.index.weekday).jam.agg(["sum", "count"]).T.to_dict())
    print("label under other cut-offs", {k: int(label(k).jam.sum()) for k in (0.75, 0.8, 0.85, 0.9, 0.95)})
    print("low flow but no recovery (snow):", [str(i.date()) for i in d.index[(d.ratio < THRESHOLD) & ~d.recovers]])


if __name__ == "__main__":
    main()
