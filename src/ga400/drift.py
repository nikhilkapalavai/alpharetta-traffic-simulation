"""Does the model go stale? Train once and freeze it, or retrain every week or month.

The public counts end in December 2025, before the 2026 lane closure, so this tests the
same question on a change the data does cover: spring training, then summer, the return
to school in August, and the holidays.
"""
import pandas as pd

from .config import REPORTS
from .features import ALL, build
from .train_hourly import PARAMS, TEST_START, fit_predict, walk_forward

HORIZON = 2


def main() -> None:
    df = build(HORIZON)
    p = {**PARAMS, "n_jobs": 8, "n_estimators": 250}
    te = df.target_ts >= TEST_START
    r = df.loc[te, ["target_ts", "y", "usual"]].copy()
    r["frozen in April"] = fit_predict(df[~te], df[te], ALL, p)
    r["retrained monthly"] = walk_forward(df, ALL, p, "MS")[te]
    r["retrained weekly"] = walk_forward(df, ALL, p, "W-MON")[te]
    cols = ["usual", "frozen in April", "retrained monthly", "retrained weekly"]
    e = r[cols].sub(r.y, axis=0).abs()
    m = e.groupby(r.target_ts.dt.to_period("M").astype(str)).mean()
    m.loc["all"] = e.mean()
    m.round(1).to_csv(REPORTS / "drift_metrics.csv", index_label="month")
    print(m.round(1).to_string())


if __name__ == "__main__":
    main()
