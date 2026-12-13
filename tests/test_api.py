from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import to_counts
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from nyc_taxi_forecast.api import Forecaster, create_app
from nyc_taxi_forecast.features import MIN_HISTORY, NAMES, STEP, Floats, Panel
from nyc_taxi_forecast.store import Store


class LastWindow:
    calls = 0

    def predict(self, x: Floats) -> Floats:
        self.calls += 1
        return x[:, NAMES.index("lag_1")]


@pytest.fixture(params=["sqlite", "postgres"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Store]:
    url = f"sqlite:///{(tmp_path / 'demand.db').as_posix()}"
    if request.param == "postgres":
        url = os.environ.get("TEST_POSTGRES", "")
        if not url:
            pytest.skip("TEST_POSTGRES is not set")
        with create_engine(url).begin() as db:
            db.execute(text("DROP TABLE IF EXISTS demand"))
    opened = Store(url)
    yield opened
    opened.close()


def fill(store: Store, panel: Panel, windows: slice) -> None:
    counts = to_counts(Panel(panel.times[windows], panel.values[windows]))
    store.save(counts.itertuples(index=False, name=None))


def test_saving_the_same_batch_twice_changes_nothing(store: Store) -> None:
    rows = [(pd.Timestamp("2026-06-01 08:00").to_pydatetime(), 161, 40)]
    store.save(rows)
    store.save(rows)
    assert store.since(pd.Timestamp("2026-06-01"))["pickups"].tolist() == [40]


def test_forecast_follows_the_newest_window(store: Store, panel: Panel) -> None:
    fill(store, panel, slice(0, MIN_HISTORY))
    model = LastWindow()
    client = TestClient(create_app(lambda: Forecaster(store, model)))

    body = client.get("/v1/forecasts/161").json()
    origin = MIN_HISTORY - 1
    assert pd.Timestamp(body["as_of"]) == panel.times[origin] + STEP
    assert body["zones"][0]["windows"][0]["pickups"] == panel.values[origin, 160]
    assert pd.Timestamp(body["zones"][0]["windows"][0]["start"]) == panel.times[origin + 1]

    client.get("/v1/forecasts/busiest")
    assert model.calls == 4  # one per horizon: the second request reused the first's work

    fill(store, panel, slice(MIN_HISTORY, MIN_HISTORY + 1))
    body = client.get("/v1/forecasts/161").json()
    assert body["zones"][0]["windows"][0]["pickups"] == panel.values[origin + 1, 160]


def test_busiest_is_sorted(store: Store, panel: Panel) -> None:
    fill(store, panel, slice(0, MIN_HISTORY))
    client = TestClient(create_app(lambda: Forecaster(store, LastWindow())))
    found = client.get("/v1/forecasts/busiest?limit=5").json()["zones"]
    totals = [z["next_hour"] for z in found]
    assert len(totals) == 5 and totals == sorted(totals, reverse=True)
    assert totals[0] == pytest.approx(4 * np.max(panel.values[MIN_HISTORY - 1]))


def test_it_says_when_it_cannot_forecast(store: Store, panel: Panel) -> None:
    client = TestClient(create_app(lambda: Forecaster(store, LastWindow())))
    assert client.get("/v1/forecasts/161").status_code == 503
    assert client.get("/v1/forecasts/999").status_code == 404

    fill(store, panel, slice(0, 100))
    assert "four weeks" in client.get("/v1/forecasts/161").json()["detail"]

    fill(store, panel, slice(100, MIN_HISTORY - 2))
    fill(store, panel, slice(MIN_HISTORY - 1, MIN_HISTORY))
    assert "missing" in client.get("/v1/forecasts/161").json()["detail"]
