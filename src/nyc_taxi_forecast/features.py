"""Features for a forecast. The same function builds them for training and for serving.

A forecast is made at an *origin*: the last finished window. Horizon 1 is the window after it.
Nothing later than the origin may be read, which `tests/test_features.py` checks directly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from nyc_taxi_forecast.zones import ZONE_IDS

Floats = npt.NDArray[np.float32]
Ints = npt.NDArray[np.int64]

STEP = pd.Timedelta(minutes=15)
DAY = 96
WEEK = 7 * DAY
WEEKS = 4
HORIZONS = (1, 2, 3, 4)
MIN_HISTORY = WEEKS * WEEK + 4  # windows needed up to and including the origin

NAMES = (
    "zone", "horizon", "slot", "weekday", "holiday",
    "lag_1", "lag_2", "lag_3", "lag_4", "last_hour", "last_day",
    "same_slot_yesterday", "same_slot_last_week", "same_slot_4_weeks",
    "last_hour_usual", "city_vs_usual",
)  # fmt: skip
CATEGORICAL = ("zone", "weekday")


@dataclass(frozen=True)
class Panel:
    """Pickups as a windows x zones grid with no missing windows."""

    times: pd.DatetimeIndex
    values: Floats

    @classmethod
    def from_counts(cls, counts: pd.DataFrame) -> Panel:
        """Rows of (window_start, zone, pickups).

        A zone missing from a window had no pickups. A window missing for *every* zone means
        the data has a hole, so it stays unknown instead of becoming a citywide zero.
        """
        if counts.empty:
            raise ValueError("no demand history")
        grid = counts.pivot(index="window_start", columns="zone", values="pickups")
        grid = grid.reindex(columns=ZONE_IDS).fillna(0)
        times = pd.date_range(grid.index.min(), grid.index.max(), freq=STEP)
        return cls(times, grid.reindex(times).to_numpy(np.float32))

    def index(self, when: pd.Timestamp) -> int:
        return int((when - self.times[0]) / STEP)


def build(panel: Panel, origins: Ints, horizon: int) -> Floats:
    """Feature rows ordered by origin, then zone."""
    if len(origins) and (origins.min() < MIN_HISTORY - 1 or origins.max() >= len(panel.times)):
        raise ValueError(f"each origin needs {MIN_HISTORY} windows of history")
    v = panel.values
    target = origins + horizon
    n, zones = len(origins), v.shape[1]

    def trailing_mean(ends: Ints, width: int) -> Floats:
        return _nanmean(np.stack([v[ends - i] for i in range(width)]))

    usual_hours = np.stack([trailing_mean(origins - k * WEEK, 4) for k in range(1, WEEKS + 1)])
    last_hour = trailing_mean(origins, 4)
    usual = _nanmean(usual_hours)
    with np.errstate(divide="ignore", invalid="ignore"):
        city = np.nansum(last_hour, axis=1) / np.nansum(usual, axis=1)
    city = np.where(np.isfinite(city), city, np.nan)

    when = panel.times[0] + pd.to_timedelta(target * 15, unit="min")
    holidays = USFederalHolidayCalendar().holidays(when.min(), when.max()) if n else []

    def per_origin(x: npt.ArrayLike) -> Floats:
        return np.repeat(np.asarray(x, np.float32)[:, None], zones, axis=1)

    columns = [
        np.repeat(np.asarray(ZONE_IDS, np.float32)[None, :], n, axis=0),
        np.full((n, zones), horizon, np.float32),
        per_origin(when.hour * 4 + when.minute // 15),
        per_origin(when.dayofweek),
        per_origin(when.normalize().isin(holidays)),
        *(v[origins - i] for i in range(4)),
        last_hour,
        trailing_mean(origins, DAY),
        v[target - DAY],
        v[target - WEEK],
        _nanmean(np.stack([v[target - k * WEEK] for k in range(1, WEEKS + 1)])),
        usual,
        per_origin(city),
    ]
    return np.stack(columns, axis=-1).reshape(n * zones, len(NAMES)).astype(np.float32)


def _nanmean(x: Floats) -> Floats:
    """Mean over the first axis; NaN where nothing is known, without numpy's warning."""
    known = np.isfinite(x)
    n = known.sum(axis=0)
    total = np.where(known, x, 0).sum(axis=0)
    return np.where(n > 0, total / np.maximum(n, 1), np.nan).astype(np.float32)
