"""The live count must equal the batch count, whatever Kafka does to the events.

Needs a broker (TEST_KAFKA) and Linux or macOS: Spark cannot write checkpoints on plain Windows.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nyc_taxi_forecast import demand
from nyc_taxi_forecast.replay import create_topic, replay
from nyc_taxi_forecast.store import Store

BROKERS = os.environ.get("TEST_KAFKA", "")
pytestmark = pytest.mark.skipif(not BROKERS, reason="TEST_KAFKA is not set")
START = pd.Timestamp("2026-06-01 08:00")


def pickups(n: int, minutes: int) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    at = START + pd.to_timedelta(np.sort(rng.uniform(0, minutes * 60, n)), unit="s").floor("s")
    return pd.DataFrame(
        {"picked_up_at": at, "zone": rng.choice([0, 48, 161, 237, 264], n), "id": range(n)}
    ).astype({"id": str})


def disorder(events: pd.DataFrame, minutes: float) -> pd.DataFrame:
    """Duplicate one event in ten, then let everything arrive up to `minutes` late."""
    rng = np.random.default_rng(2)
    both = pd.concat([events, events.sample(frac=0.1, random_state=3)])
    arrival = both["picked_up_at"] + pd.to_timedelta(rng.uniform(0, minutes, len(both)), unit="min")
    return both.iloc[np.argsort(arrival.to_numpy(), kind="stable")]


def test_live_counts_equal_batch_counts(tmp_path: Path) -> None:
    from confluent_kafka import Producer

    spark = demand.session(kafka=True)
    topic = f"pickups-{uuid.uuid4().hex[:8]}"
    create_topic(BROKERS, topic)
    store = Store(f"sqlite:///{tmp_path / 'demand.db'}")

    def run() -> None:
        query = demand.stream(
            spark,
            brokers=BROKERS,
            topic=topic,
            checkpoint=str(tmp_path / "checkpoint"),
            save=store.save,
            batch=700,
        )
        query.processAllAvailable()
        query.stop()

    events = pickups(4000, minutes=180)
    sent = disorder(events, minutes=4)
    half = len(sent) // 2

    replay(sent[:half], brokers=BROKERS, topic=topic, speed=0)
    producer = Producer({"bootstrap.servers": BROKERS})
    now = int(START.tz_localize("UTC").timestamp() * 1000)
    from_the_future = {"id": "bad", "picked_up_at": "2031-01-01T00:00:00", "zone": 161}
    for body in (json.dumps(from_the_future), "not json", "{}"):
        producer.produce(topic, value=body, timestamp=now)
    producer.flush()
    run()
    part = len(store.since(START))

    # A second query on the same checkpoint: what happens after a crash or a deploy.
    replay(sent[half:], brokers=BROKERS, topic=topic, speed=0)
    run()

    batch = demand.count_pickups(spark.createDataFrame(events)).toPandas()
    final = events["picked_up_at"].max() - pd.Timedelta(minutes=10)
    batch = batch[batch["window_start"] + pd.Timedelta(minutes=15) <= final]
    live = store.since(START)

    assert 0 < part < len(live)
    assert set(live["zone"]) == {48, 161, 237}
    keys = ["window_start", "zone"]
    pd.testing.assert_frame_equal(
        live.sort_values(keys, ignore_index=True),
        batch.sort_values(keys, ignore_index=True),
        check_dtype=False,
    )
