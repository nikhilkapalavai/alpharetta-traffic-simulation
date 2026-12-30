"""Hourly forecast, 1 to 3 hours ahead, tested month by month on unseen data.

For each month from April to December 2025 the model trains only on earlier hours,
then forecasts that month. Nothing from the test month reaches the training data.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import PROCESSED, REPORTS
from .features import ALL, GROUPS, build
from .io import save

HORIZONS = (1, 2, 3)
TEST_START, TEST_END = "2025-04-01", "2025-12-31 23:00"
PARAMS = dict(objective="l1", learning_rate=0.05, num_leaves=31, min_child_samples=40,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_estimators=400,
              verbose=-1, random_state=7, n_jobs=3)


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, cols: list, params: dict = PARAMS) -> np.ndarray:
    """The model learns the gap between the real count and the usual count."""
    m = lgb.LGBMRegressor(**params).fit(train[cols], train.y - train.usual)
    return np.clip(m.predict(test[cols]) + test.usual, 0, None)


def walk_forward(df: pd.DataFrame, cols: list, params: dict = PARAMS, freq: str = "MS") -> pd.Series:
    edges = list(pd.date_range(TEST_START, TEST_END, freq=freq)) + [pd.Timestamp("2026-01-01")]
    if edges[0] > pd.Timestamp(TEST_START):
        edges.insert(0, pd.Timestamp(TEST_START))
    pred = pd.Series(np.nan, index=df.index)
    for a, b in zip(edges[:-1], edges[1:]):
        te = (df.target_ts >= a) & (df.target_ts < b)
        pred[te] = fit_predict(df[df.target_ts < a], df[te], cols, params)
    return pred


def job(args):
    name, horizon, cols = args
    df = build(horizon)
    return name, horizon, walk_forward(df, cols)


def main(ablation: bool) -> None:
    jobs = [("all sources", h, ALL) for h in HORIZONS]
    if ablation:
        jobs += [(f"without {g}", h, [c for c in ALL if c not in cols]) for g, cols in GROUPS.items() for h in HORIZONS]
    with ProcessPoolExecutor(5) as ex:
        res = list(ex.map(job, jobs))
    frames = []
    for h in HORIZONS:
        d = build(h)
        d["persistence"], d["same hour last week"], d["usual for this hour"] = d.now, d.last_week, d.usual
        d["usual, scaled to now"] = d.usual * d.now_vs_usual.clip(0.2, 3)
        for name, hh, p in res:
            if hh == h:
                d[name] = p
        frames.append(d[d.target_ts >= TEST_START])
    p = pd.concat(frames, ignore_index=True)
    models = ["persistence", "same hour last week", "usual for this hour", "usual, scaled to now"] + list(dict.fromkeys(r[0] for r in res))
    rows = []
    for h, g in p.groupby("horizon"):
        for m in models:
            e = (g[m] - g.y).abs()
            day = g.target_ts.dt.hour.between(6, 19)
            rows.append(dict(horizon=h, model=m, n=int(e.notna().sum()), mae=e.mean(), mae_6am_8pm=e[day].mean(),
                             wape_pct=100 * e.sum() / g.y[e.notna()].sum()))
    out = pd.DataFrame(rows).round(2)
    REPORTS.mkdir(exist_ok=True)
    out.to_csv(REPORTS / "hourly_metrics.csv", index=False)
    keep = ["target_ts", "direction", "horizon", "y", "usual", "now", "school_day", "holiday", "concert", "fc_precip_mm"] + models
    save(p[keep], PROCESSED / "hourly_predictions.parquet")
    print(out.pivot(index="model", columns="horizon", values="mae").loc[models].to_string())


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--no-ablation", action="store_true")
    main(not a.parse_args().no_ablation)
