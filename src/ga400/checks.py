"""How sure are we? Resample whole days, because errors within a day move together."""
import numpy as np
import pandas as pd

from .config import PROCESSED, REPORTS
from .io import load


def diff_ci(p: pd.DataFrame, a: str, b: str, n: int = 2000, seed: int = 7) -> dict:
    """Percent change in average error when moving from method b to method a."""
    e = pd.DataFrame({"a": (p[a] - p.y).abs(), "b": (p[b] - p.y).abs()}).groupby(p.target_ts.dt.normalize()).agg(["sum", "count"])
    A, B, N = e["a"]["sum"].to_numpy(), e["b"]["sum"].to_numpy(), e["a"]["count"].to_numpy()
    i = np.random.default_rng(seed).integers(0, len(N), (n, len(N)))
    boot = 100 * (A[i].sum(1) / B[i].sum(1) - 1)
    return dict(hours=int(N.sum()), days=len(N), mae=A.sum() / N.sum(), mae_other=B.sum() / N.sum(),
                change_pct=100 * (A.sum() / B.sum() - 1), low=np.percentile(boot, 2.5), high=np.percentile(boot, 97.5))


def main() -> None:
    p = load(PROCESSED / "hourly_predictions.parquet")
    hr = p.target_ts.dt.hour
    base = ["persistence", "same hour last week", "usual for this hour", "usual, scaled to now"]
    rows = []
    for h, g in p.groupby("horizon"):
        best = min(base, key=lambda m: (g[m] - g.y).abs().mean())
        rows.append(dict(horizon=h, where="all hours", model="all sources", versus=best, **diff_ci(g, "all sources", best)))
    subsets = {"all hours": pd.Series(True, p.index), "rain forecast (over 0.5 mm)": p.fc_precip_mm > 0.5,
               "concert nights, 6 p.m. to midnight": (p.concert == 1) & (hr >= 18),
               "holidays": p.holiday == 1, "weekday 6 to 10 a.m., southbound": (p.direction == "S") & hr.between(6, 9) & (p.target_ts.dt.weekday < 5)}
    for group in ("weather forecast", "concerts", "calendar", "nearby counters", "history", "recent counts"):
        for w, m in subsets.items():
            rows.append(dict(horizon=0, where=w, model="all sources", versus=f"without {group}", **diff_ci(p[m], "all sources", f"without {group}")))
    out = pd.DataFrame(rows).round(2)
    out.to_csv(REPORTS / "confidence.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
