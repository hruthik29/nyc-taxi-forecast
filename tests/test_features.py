from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import make_panel, to_counts

from nyc_taxi_forecast.features import DAY, HORIZONS, MIN_HISTORY, NAMES, STEP, WEEK, Panel, build


@pytest.mark.parametrize("horizon", HORIZONS)
def test_nothing_after_the_origin_is_read(panel: Panel, horizon: int) -> None:
    at = np.array([MIN_HISTORY + 50])
    changed = panel.values.copy()
    changed[at[0] + 1 :] = 9999
    np.testing.assert_array_equal(
        build(panel, at, horizon), build(Panel(panel.times, changed), at, horizon)
    )


@pytest.mark.parametrize("horizon", HORIZONS)
def test_serving_sees_what_training_saw(panel: Panel, horizon: int) -> None:
    """Serving has only the last MIN_HISTORY windows, read back from sparse rows."""
    origin = MIN_HISTORY + 300
    recent = slice(origin - MIN_HISTORY + 1, origin + 1)
    stored = Panel.from_counts(to_counts(Panel(panel.times[recent], panel.values[recent])))
    np.testing.assert_allclose(
        build(stored, np.array([MIN_HISTORY - 1]), horizon),
        build(panel, np.array([origin]), horizon),
        rtol=1e-5,
    )


def test_lags_point_at_the_right_windows(panel: Panel) -> None:
    at, horizon, zone = MIN_HISTORY + 10, 3, 161
    row = dict(zip(NAMES, build(panel, np.array([at]), horizon)[zone - 1], strict=True))
    v, target = panel.values[:, zone - 1], at + horizon
    when = panel.times[target]
    assert row["zone"] == zone
    assert row["slot"] == when.hour * 4 + when.minute // 15
    assert row["weekday"] == when.dayofweek
    assert row["lag_1"] == v[at]
    assert row["lag_4"] == v[at - 3]
    assert row["same_slot_yesterday"] == v[target - DAY]
    assert row["same_slot_last_week"] == v[target - WEEK]


def test_an_empty_zone_is_zero_but_a_missing_window_is_unknown() -> None:
    start = pd.Timestamp("2026-03-08 01:45")
    counts = pd.DataFrame(
        {"window_start": [start, start + 2 * STEP], "zone": [1, 2], "pickups": [3, 4]}
    )
    grid = Panel.from_counts(counts).values
    assert grid[0, 0] == 3 and grid[0, 1] == 0
    assert np.isnan(grid[1]).all()


def test_too_little_history_is_refused() -> None:
    with pytest.raises(ValueError, match="history"):
        build(make_panel(MIN_HISTORY), np.array([MIN_HISTORY - 2]), 1)
