"""Does the model go stale? Train once and freeze it, or retrain every week or month.

The public counts end in December 2025, before the 2026 lane closure, so this tests the
same question on a change the data does cover: spring training, then summer, the return
to school in August, and the holidays.

A retrained model also sees more data. To separate the two effects, one version is
refreshed monthly but only ever sees the latest 62 days, the size of the frozen set.
"""
import pandas as pd

from .config import REPORTS
from .features import ALL, build
from .train_hourly import PARAMS, TEST_START, fit_predict, walk_forward

HORIZON = 2


def recent_only(df: pd.DataFrame, p: dict, days: int = 62) -> pd.Series:
    pred = pd.Series(float("nan"), index=df.index)
    for a in pd.date_range(TEST_START, "2025-12-01", freq="MS"):
        te = (df.target_ts >= a) & (df.target_ts < a + pd.offsets.MonthBegin(1))
        tr = (df.target_ts < a) & (df.target_ts >= a - pd.Timedelta(days=days))
        pred[te] = fit_predict(df[tr], df[te], ALL, p)
    return pred


def main() -> None:
    df = build(HORIZON)
    p = {**PARAMS, "n_jobs": 8, "n_estimators": 250}
    te = df.target_ts >= TEST_START
    r = df.loc[te, ["target_ts", "y", "usual"]].copy()
    r["frozen in April"] = fit_predict(df[~te], df[te], ALL, p)
    r["retrained monthly"] = walk_forward(df, ALL, p, "MS")[te]
    r["retrained weekly"] = walk_forward(df, ALL, p, "W-MON")[te]
    r["monthly, latest 62 days only"] = recent_only(df, p)[te]
    cols = ["usual", "frozen in April", "retrained monthly", "retrained weekly", "monthly, latest 62 days only"]
    e = r[cols].sub(r.y, axis=0).abs()
    m = e.groupby(r.target_ts.dt.to_period("M").astype(str)).mean()
    m.loc["all"] = e.mean()
    m.round(1).to_csv(REPORTS / "drift_metrics.csv", index_label="month")
    print(m.round(1).to_string())


if __name__ == "__main__":
    main()
