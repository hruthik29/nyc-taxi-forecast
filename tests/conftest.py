from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nyc_taxi_forecast.features import MIN_HISTORY, Panel


def make_panel(windows: int, seed: int = 0) -> Panel:
    rng = np.random.default_rng(seed)
    times = pd.date_range("2026-01-05", periods=windows, freq="15min")
    daily = 6 + 5 * np.sin(np.arange(windows) * 2 * np.pi / 96)
    busy = np.linspace(0.2, 2, 263)
    return Panel(times, rng.poisson(daily[:, None] * busy).astype(np.float32))


def to_counts(panel: Panel) -> pd.DataFrame:
    """As the stream stores it: no row where there were no pickups."""
    at, zone = np.nonzero(panel.values > 0)
    return pd.DataFrame(
        {
            "window_start": panel.times[at],
            "zone": zone + 1,
            "pickups": panel.values[at, zone].astype(int),
        }
    )


@pytest.fixture(scope="session")
def panel() -> Panel:
    return make_panel(MIN_HISTORY + 96 * 8)
