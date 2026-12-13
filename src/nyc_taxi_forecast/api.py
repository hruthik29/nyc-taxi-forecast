"""Serves the latest forecast. Recomputed when a new window lands, not on every request."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from threading import Lock
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from nyc_taxi_forecast import zones
from nyc_taxi_forecast.features import HORIZONS, MIN_HISTORY, STEP, Floats, Panel, build
from nyc_taxi_forecast.store import Store


class NotReady(Exception):
    """There is not enough recent demand to forecast from."""


class Window(BaseModel):
    start: datetime
    pickups: float


class ZoneForecast(BaseModel):
    zone: int
    name: str
    next_hour: float
    windows: list[Window]


class Forecast(BaseModel):
    as_of: datetime
    zones: list[ZoneForecast]


@dataclass(frozen=True)
class _Latest:
    origin: pd.Timestamp
    grid: Floats  # horizons x zones


class Forecaster:
    def __init__(self, store: Store, model: Any) -> None:
        self._store, self._model = store, model
        self._latest: _Latest | None = None
        self._lock = Lock()

    def latest(self) -> _Latest:
        origin = self._store.latest()
        if origin is None:
            raise NotReady("no demand has been recorded yet")
        with self._lock:
            if self._latest is None or self._latest.origin != origin:
                self._latest = _Latest(origin, self._compute(origin))
            return self._latest

    def _compute(self, origin: pd.Timestamp) -> Floats:
        panel = Panel.from_counts(self._store.since(origin - (MIN_HISTORY - 1) * STEP))
        if len(panel.times) < MIN_HISTORY:
            raise NotReady(f"needs four weeks of demand; has {len(panel.times)} windows")
        if np.isnan(panel.values[-4:]).any():
            raise NotReady("a window is missing from the last hour of demand")
        at = np.array([len(panel.times) - 1], dtype=np.int64)
        return np.stack([self._model.predict(build(panel, at, h)) for h in HORIZONS])


def create_app(connect: Callable[[], Forecaster]) -> FastAPI:
    app = FastAPI(
        title="nyc-taxi-forecast", description="Yellow taxi pickups expected per NYC zone."
    )
    forecaster, names = connect(), zones.names()

    def latest() -> _Latest:
        try:
            return forecaster.latest()
        except NotReady as e:
            raise HTTPException(503, str(e)) from e

    def describe(now: _Latest, zone: int) -> ZoneForecast:
        values = now.grid[:, zone - 1]
        return ZoneForecast(
            zone=zone,
            name=names[zone],
            next_hour=round(float(values.sum()), 1),
            windows=[
                Window(start=now.origin + h * STEP, pickups=round(float(v), 1))
                for h, v in zip(HORIZONS, values, strict=True)
            ],
        )

    def as_of(now: _Latest) -> datetime:
        end: datetime = (now.origin + STEP).to_pydatetime()  # when the last window finished
        return end

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/forecasts/busiest")
    def busiest(limit: int = Query(10, ge=1, le=263)) -> Forecast:
        now = latest()
        order = np.argsort(-now.grid.sum(axis=0), kind="stable")[:limit]
        return Forecast(as_of=as_of(now), zones=[describe(now, int(i) + 1) for i in order])

    @app.get("/v1/forecasts/{zone}")
    def one(zone: int) -> Forecast:
        if zone not in names:
            raise HTTPException(404, "no such taxi zone")
        now = latest()
        return Forecast(as_of=as_of(now), zones=[describe(now, zone)])

    return app
