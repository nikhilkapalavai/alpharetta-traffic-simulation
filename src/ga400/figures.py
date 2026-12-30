"""Draw the README chart from the exported tables."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import REPORTS
from .export import OUT

BLUE, ORANGE = "#2a6fdb", "#d9622b"


def main() -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9), width_ratios=[1.35, 1])
    p = pd.read_csv(OUT / "morning_profile.csv")
    a.plot(p.hour, p.jammed_mornings, color=BLUE, lw=2.4)
    a.plot(p.hour, p.clear_mornings, color=ORANGE, lw=2.4)
    a.text(8.05, 3150, "Jammed mornings", color=BLUE, ha="center", va="top")
    a.text(8.9, 5080, "Clear mornings", color=ORANGE, ha="center")
    a.set(ylim=(0, 6200), xticks=[4, 6, 8, 10, 12], xticklabels=["4 a.m.", "6 a.m.", "8 a.m.", "10 a.m.", "noon"], ylabel="Southbound vehicles an hour")
    a.set_title("A jam cuts the flow just as demand peaks", loc="left", fontsize=11, fontweight="bold")
    a.grid(axis="y", color="#eceae4")
    a.set_axisbelow(True)
    w = pd.read_csv(OUT / "jam_by_weekday.csv").iloc[::-1]
    b.barh(w.weekday, 100, color="#f0eee8")
    b.barh(w.weekday, w.jam_share_pct, color=BLUE)
    for i, r in enumerate(w.itertuples()):
        b.text(102, i, f"{r.jam_days} of {r.workdays}", va="center")
    b.set(xlim=(0, 122), xticks=[])
    b.spines[["bottom", "left"]].set_visible(False)
    b.tick_params(left=False)
    b.set_title("Workday mornings that jammed, 2025", loc="left", fontsize=11, fontweight="bold")
    fig.tight_layout(w_pad=3)
    fig.savefig(REPORTS / "morning_jams.png", dpi=150)


if __name__ == "__main__":
    main()
