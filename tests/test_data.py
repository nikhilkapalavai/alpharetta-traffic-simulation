import pandas as pd

from ga400.config import PROCESSED
from ga400.features import calendar, flows, school_days
from ga400.io import load


def test_alpharetta_counts_are_complete():
    h = load(PROCESSED / "hourly_counts.parquet")
    a = h[h.station == "alpharetta"]
    assert len(a) == 365 * 24 * 2 * 4  # days, hours, directions, lanes
    assert not a.duplicated(["ts", "direction", "lane"]).any()
    assert a.vehicles.between(0, 2600).all()


def test_weather_covers_the_year():
    w = load(PROCESSED / "weather.parquet")
    assert w.ts.min() == pd.Timestamp("2025-01-01") and w.ts.max() == pd.Timestamp("2025-12-31 23:00")
    assert w.isna().sum().sum() == 0


def test_school_calendar():
    s = school_days()
    for closed in ("2025-04-09", "2025-07-15", "2025-10-15", "2025-11-04", "2025-12-24"):
        assert pd.Timestamp(closed) not in s
    for opened in ("2025-01-07", "2025-05-22", "2025-08-04", "2025-12-19"):
        assert pd.Timestamp(opened) in s


def test_calendar_marks_concerts_and_holidays():
    c = calendar(pd.DatetimeIndex(["2025-09-16 20:00", "2025-12-25 09:00", "2025-03-12 09:00"]))
    assert c.concert.tolist() == [1, 0, 0]
    assert c.holiday.tolist() == [0, 1, 0]


def test_flow_table_has_every_hour():
    assert len(flows()["total"]) == 8760
