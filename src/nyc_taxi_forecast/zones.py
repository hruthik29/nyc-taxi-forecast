"""Taxi zone ids and names, from the TLC's published lookup table."""

from __future__ import annotations

import csv
from importlib.resources import files

ZONE_IDS = list(range(1, 264))  # 264 and 265 mean "unknown" and "outside NYC"


def names() -> dict[int, str]:
    with files("nyc_taxi_forecast").joinpath("zones.csv").open(encoding="utf-8") as f:
        rows = {int(r["LocationID"]): f"{r['Zone']}, {r['Borough']}" for r in csv.DictReader(f)}
    return {z: rows[z] for z in ZONE_IDS}
