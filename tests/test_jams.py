import pandas as pd

from ga400.jams import inputs, label


def test_label_counts():
    d = label()
    assert len(d) == 250 and d.jam.sum() == 181
    assert d[d.index.weekday == 4].jam.sum() == 0


def test_snow_day_is_not_a_jam():
    assert label().loc["2025-01-10", "jam"] == 0


def test_label_barely_moves_with_the_cutoff():
    n = [label(k).jam.sum() for k in (0.8, 0.85, 0.9, 0.95)]
    assert max(n) - min(n) <= 8


def test_inputs_do_not_include_the_answer():
    x = inputs(label())
    assert not {"jam", "ratio", "low_7_10", "flow_6am", "vehicles_lost"} & set(x.columns)
