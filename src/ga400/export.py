"""Write small, tidy CSV tables for Power BI and the web dashboard."""
import pandas as pd

from .config import PROCESSED, REPORTS, ROOT
from .features import flows
from .io import load

OUT = ROOT / "powerbi" / "data"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jams = load(PROCESSED / "jams.parquet").set_index("date")
    p = load(PROCESSED / "hourly_predictions.parquet")
    metrics = pd.read_csv(REPORTS / "hourly_metrics.csv")
    conf = pd.read_csv(REPORTS / "confidence.csv")
    drift = pd.read_csv(REPORTS / "drift_metrics.csv")
    conc = pd.read_csv(REPORTS / "concert_effect.csv")
    jam_m = pd.read_csv(REPORTS / "jam_metrics.csv")

    # jam share by weekday
    g = jams.groupby(jams.index.weekday).jam.agg(["sum", "count"])
    pd.DataFrame({"weekday_order": g.index, "weekday": DAYS, "jam_days": g["sum"].values, "workdays": g["count"].values,
                  "jam_share_pct": (100 * g["sum"] / g["count"]).round(1).values}).to_csv(OUT / "jam_by_weekday.csv", index=False)

    # average southbound flow by hour on jammed and clear mornings
    s = flows()["total"]["alpharetta"]["S"].to_frame("v")
    s["date"], s["hour"] = s.index.normalize(), s.index.hour
    s = s[s.date.isin(jams.index) & s.hour.between(4, 12)].assign(jam=lambda d: d.date.map(jams.jam))
    prof = s.groupby(["hour", "jam"]).v.mean().round(0).unstack().rename(columns={0: "clear_mornings", 1: "jammed_mornings"})
    prof.reset_index().to_csv(OUT / "morning_profile.csv", index=False)

    jams.reset_index()[["date", "flow_6am", "low_7_10", "ratio", "jam", "vehicles_lost", "p_night_before", "p_5am"]].round(3).to_csv(
        OUT / "jam_days.csv", index=False)
    jam_m.to_csv(OUT / "jam_forecast_scores.csv", index=False)

    # hourly forecast, two hours ahead
    h = p[p.horizon == 2].copy()
    h["date"], h["hour"] = h.target_ts.dt.strftime("%Y-%m-%d"), h.target_ts.dt.hour
    h["direction"] = h.direction.map({"N": "Northbound", "S": "Southbound"})
    h.rename(columns={"y": "actual", "all sources": "forecast"})[["date", "hour", "direction", "actual", "forecast", "usual", "concert", "holiday"]].round(0).astype(
        {"actual": int, "forecast": int, "usual": int}).to_csv(OUT / "forecast_2h.csv", index=False)

    # error by horizon
    names = {"all sources": "This model", "usual, scaled to now": "Usual count, scaled to now", "usual for this hour": "Usual count for the hour",
             "same hour last week": "Same hour last week", "persistence": "No change from now"}
    m = metrics[metrics.model.isin(names)].assign(method=lambda d: d.model.map(names))
    m[["horizon", "method", "mae", "wape_pct"]].rename(columns={"horizon": "hours_ahead", "mae": "avg_error", "wape_pct": "error_pct"}).to_csv(
        OUT / "error_by_horizon.csv", index=False)

    # how much worse the forecast gets without each source
    c = conf[(conf["where"] == "all hours") & conf.versus.str.startswith("without")]
    worse = lambda x: (100 * (1 / (1 + x / 100) - 1)).round(2)
    pd.DataFrame({"source": c.versus.str.replace("without ", "").str.capitalize(), "error_increase_pct": worse(c.change_pct),
                  "low": worse(c.high), "high": worse(c.low)}).sort_values("error_increase_pct", ascending=False).to_csv(OUT / "source_value.csv", index=False)

    d = drift[drift.month != "all"]
    d.rename(columns={"usual": "usual_count", "frozen in April": "trained_once", "retrained monthly": "retrained_monthly", "retrained weekly": "retrained_weekly",
                      "monthly, latest 62 days only": "refreshed_same_size"}).to_csv(OUT / "retraining.csv", index=False)
    conc[(conc.hour >= 17)].assign(direction=lambda x: x.direction.map({"N": "Northbound", "S": "Southbound"})).to_csv(OUT / "concert_effect.csv", index=False)

    v = conf[conf.horizon > 0].set_index("horizon")
    t = drift.set_index("month").loc["all"]
    jm = jam_m.set_index("method")
    c11 = conc[(conc.direction == "S") & (conc.hour == 23)].iloc[0]
    pd.DataFrame([dict(
        jam_days=int(jams.jam.sum()), workdays=len(jams), fridays=int(g["count"][4]), friday_jams=int(g["sum"][4]),
        vehicles_per_day=int(round(flows()["total"]["alpharetta"].sum(axis=1).groupby(lambda x: x.normalize()).sum().mean(), -2)),
        error_2h=round(v.mae[2]), error_2h_simple=round(v.mae_other[2]), gain_1h_pct=round(-v.change_pct[1], 1), gain_2h_pct=round(-v.change_pct[2], 1),
        gain_3h_pct=round(-v.change_pct[3], 1), gain_2h_low=round(-v.high[2], 1), gain_2h_high=round(-v.low[2], 1),
        jam_correct=int(jm.correct["model, night before"]), jam_tested=int(jm.days["model, night before"]), jam_rule_correct=int(jm.correct["Mon-Thu jammed, Fri clear"]),
        trained_once_error=t["frozen in April"], retrained_error=t["retrained monthly"], usual_error=t["usual"],
        show_extra_11pm=int(round(c11.median_extra)), show_extra_11pm_pct=round(c11.pct), show_low=int(round(c11.low)), show_high=int(round(c11.high)), shows=int(c11.shows))]).to_csv(OUT / "summary.csv", index=False)
    for f in sorted(OUT.glob("*.csv")):
        print(f.name, f.stat().st_size)


if __name__ == "__main__":
    main()
