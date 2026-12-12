"""Finished demand windows, in Postgres (or SQLite for a laptop run)."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime

import pandas as pd
from sqlalchemy import (
    Column,
    DateTime,
    Integer,
    MetaData,
    Table,
    bindparam,
    create_engine,
    func,
    select,
    text,
)

_meta = MetaData()
demand = Table(
    "demand",
    _meta,
    Column("window_start", DateTime, primary_key=True),
    Column("zone", Integer, primary_key=True),
    Column("pickups", Integer, nullable=False),
)
_UPSERT = text(
    "INSERT INTO demand (window_start, zone, pickups) VALUES (:window_start, :zone, :pickups) "
    "ON CONFLICT (window_start, zone) DO UPDATE SET pickups = excluded.pickups"
).bindparams(bindparam("window_start", type_=DateTime))


class Store:
    def __init__(self, url: str) -> None:
        self._engine = create_engine(url, pool_pre_ping=True)
        _meta.create_all(self._engine)

    def save(self, rows: Iterable[tuple[datetime, int, int]]) -> None:
        """Sets each count rather than adding to it, so a replayed batch changes nothing."""
        values = [{"window_start": w, "zone": int(z), "pickups": int(p)} for w, z, p in rows]
        if values:
            with self._engine.begin() as db:
                db.execute(_UPSERT, values)

    def latest(self) -> pd.Timestamp | None:
        with self._engine.connect() as db:
            when = db.execute(select(func.max(demand.c.window_start))).scalar()
        return None if when is None else pd.Timestamp(when)

    def since(self, start: pd.Timestamp) -> pd.DataFrame:
        query = select(demand).where(demand.c.window_start >= start.to_pydatetime())
        with self._engine.connect() as db:
            rows = db.execute(query).all()
        return pd.DataFrame(rows, columns=["window_start", "zone", "pickups"])

    def close(self) -> None:
        self._engine.dispose()
