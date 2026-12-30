"""How much extra traffic does a show at Ameris Bank Amphitheatre add?

Each concert day is compared with the median of the same weekday in the three weeks
before and after it, leaving out other concert days and holidays.
"""
import holidays
import numpy as np
import pandas as pd

from .config import REPORTS
from .features import REF, flows


def main() -> None:
    tot = flows()["total"]["alpharetta"]
    shows = pd.read_csv(REF / "concerts_2025.csv", parse_dates=["date"]).date
    skip = set(shows) | set(pd.to_datetime(list(holidays.US(years=[2025]))))
    rows = []
    for d in shows:
        for direction in "NS":
            base = [d + pd.Timedelta(days=7 * k) for k in (-3, -2, -1, 1, 2, 3)]
            base = [b for b in base if b not in skip and b.year == 2025]
            for h in range(12, 24):
                b = tot[direction].reindex([x + pd.Timedelta(hours=h) for x in base]).median()
                rows.append((d, direction, h, tot[direction].get(d + pd.Timedelta(hours=h)) - b, b))
    r = pd.DataFrame(rows, columns=["date", "direction", "hour", "extra", "base"])
    rng = np.random.default_rng(7)
    out = []
    for (direction, h), g in r.groupby(["direction", "hour"]):
        x = g.extra.to_numpy()
        boot = np.median(rng.choice(x, (4000, len(x))), axis=1)
        out.append(dict(direction=direction, hour=h, shows=len(x), median_extra=np.median(x),
                        low=np.percentile(boot, 2.5), high=np.percentile(boot, 97.5),
                        pct=100 * np.median(x) / g.base.median()))
    out = pd.DataFrame(out).round(1)
    out.to_csv(REPORTS / "concert_effect.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
