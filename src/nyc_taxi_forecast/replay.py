"""Plays recorded trips into Kafka as if they were happening now."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from confluent_kafka import KafkaError, KafkaException, Producer
from confluent_kafka.admin import AdminClient, NewTopic


def trips(file: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    columns = ["tpep_pickup_datetime", "PULocationID"]
    frame = pq.read_table(file, columns=columns).to_pandas()
    frame.columns = ["picked_up_at", "zone"]
    frame["id"] = [f"{file.stem}:{i}" for i in range(len(frame))]
    inside = (frame["picked_up_at"] >= start) & (frame["picked_up_at"] < end)
    return frame[inside].sort_values("picked_up_at", ignore_index=True)


def create_topic(brokers: str, topic: str, partitions: int = 3) -> None:
    # Records carry 2026 timestamps, so time-based retention would delete them on arrival.
    spec = NewTopic(topic, partitions, 1, config={"retention.ms": "-1"})
    admin = AdminClient({"bootstrap.servers": brokers})  # must outlive the futures below
    for created in admin.create_topics([spec]).values():
        try:
            created.result(30)
        except KafkaException as e:
            if e.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                raise


def replay(events: pd.DataFrame, *, brokers: str, topic: str, speed: float) -> int:
    """`speed` is simulated seconds per real second; 0 sends as fast as possible."""
    failures: list[Any] = []

    def delivered(error: Any, _: Any) -> None:
        if error is not None:
            failures.append(error)

    producer = Producer({"bootstrap.servers": brokers, "enable.idempotence": True, "linger.ms": 20})
    began, first = time.monotonic(), None
    for row in events.itertuples(index=False):
        first = first or row.picked_up_at
        if speed:
            due = (row.picked_up_at - first).total_seconds() / speed
            time.sleep(max(0.0, due - (time.monotonic() - began)))
        body = {"id": row.id, "picked_up_at": row.picked_up_at.isoformat(), "zone": int(row.zone)}
        while True:
            try:
                # Keyed by id, not zone: Spark's watermark follows the newest event in any
                # partition, so busy zones must not leave one partition behind the others.
                producer.produce(
                    topic,
                    key=row.id,
                    value=json.dumps(body),
                    timestamp=int(row.picked_up_at.tz_localize("UTC").timestamp() * 1000),
                    on_delivery=delivered,
                )
                break
            except BufferError:
                producer.poll(0.5)
        producer.poll(0)
    if producer.flush(60) or failures:
        raise RuntimeError(f"events were not delivered: {failures[:1] or 'timed out'}")
    return len(events)
