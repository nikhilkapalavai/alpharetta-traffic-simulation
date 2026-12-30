"""The forecast must not depend on anything that happens after it is made."""
import numpy as np
import pandas as pd
import pytest

from ga400 import features


@pytest.mark.parametrize("horizon", [1, 3])
def test_changing_the_future_does_not_change_the_inputs(monkeypatch, horizon):
    made_at = pd.Timestamp("2025-06-11 07:00")  # last finished hour
    target = made_at + pd.Timedelta(hours=horizon)
    before = features.build(horizon)
    real = features.flows()

    def scrambled():
        out = {k: v.copy() for k, v in real.items()}
        for t in out.values():
            t.loc[t.index > made_at] = 99_999.0
        return out

    monkeypatch.setattr(features, "flows", scrambled)
    after = features.build(horizon)
    a = before[before.target_ts == target].sort_values("direction")[features.ALL].to_numpy(float)
    b = after[after.target_ts == target].sort_values("direction")[features.ALL].to_numpy(float)
    assert len(a) == 2
    np.testing.assert_allclose(a, b)


def test_model_never_uses_observed_weather():
    assert not [c for c in features.ALL if c.startswith("obs_")]


def test_groups_do_not_overlap():
    assert len(features.ALL) == len(set(features.ALL))
