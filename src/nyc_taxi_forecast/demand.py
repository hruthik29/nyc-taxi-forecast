"""Turning pickups into demand. The only Spark code, shared by history and the live stream.

Training reads months of files; serving reads Kafka. Both go through `count_pickups`, so a
window is counted the same way in both places.

All times are New York wall-clock time, as published in the trip records, and are carried through
Spark and Kafka as if they were UTC. Nothing here converts time zones.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from nyc_taxi_forecast.zones import ZONE_IDS

WINDOW = "15 minutes"

EVENT = "id string, picked_up_at timestamp, zone int"


def session(*, kafka: bool = False, memory: str = "2g") -> SparkSession:
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    builder = (
        SparkSession.builder.appName("nyc-taxi-forecast")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.driver.memory", memory)
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
    )
    if not os.environ.get("SPARK_REMOTE"):
        builder = builder.master(os.environ.get("SPARK_MASTER", "local[4]"))
    if kafka:
        import pyspark

        package = f"org.apache.spark:spark-sql-kafka-0-10_2.13:{pyspark.__version__}"
        builder = builder.config("spark.jars.packages", package)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def count_pickups(events: DataFrame) -> DataFrame:
    """Pickups per zone per window. Expects `picked_up_at` and `zone`."""
    return (
        events.where(F.col("zone").between(ZONE_IDS[0], ZONE_IDS[-1]))
        .groupBy(F.window("picked_up_at", WINDOW).alias("w"), "zone")
        .agg(F.count("*").alias("pickups"))
        .select(F.col("w.start").alias("window_start"), "zone", "pickups")
    )


def history(spark: SparkSession, files: Iterable[Path]) -> pd.DataFrame:
    """Counts for whole months of trip files, named `..._YYYY-MM.parquet`."""
    parts = []
    for file in sorted(files):
        month = pd.Timestamp(file.stem[-7:])
        trips = spark.read.parquet(str(file)).select(
            F.col("tpep_pickup_datetime").cast("timestamp").alias("picked_up_at"),
            F.col("PULocationID").cast("int").alias("zone"),
        )
        # Each file holds a few trips with clock errors, some of them years out.
        trips = trips.where(
            (F.col("picked_up_at") >= F.lit(str(month)))
            & (F.col("picked_up_at") < F.lit(str(month + pd.offsets.MonthBegin(1))))
        )
        parts.append(count_pickups(trips).toPandas())
    if not parts:
        raise FileNotFoundError("no trip files found")
    counts = pd.concat(parts, ignore_index=True)
    return counts.sort_values(["window_start", "zone"], ignore_index=True)


def parse(messages: DataFrame) -> DataFrame:
    """Kafka records to pickup events, dropping any that would damage the stream."""
    events = messages.select(
        F.from_json(F.col("value").cast("string"), EVENT).alias("e"),
        F.col("timestamp").alias("sent_at"),
    ).select("e.*", "sent_at")
    return events.where(
        F.col("id").isNotNull()
        & F.col("zone").isNotNull()
        & F.col("picked_up_at").isNotNull()
        # One event dated next year would push the watermark there, and every genuine event
        # after it would then be thrown away as late.
        & (F.col("picked_up_at") <= F.col("sent_at") + F.expr("INTERVAL 5 MINUTES"))
    )


def live_counts(events: DataFrame, lateness: str) -> DataFrame:
    """Counts each event id once, and emits a window only when it is final."""
    unique = events.withWatermark("picked_up_at", lateness).dropDuplicatesWithinWatermark(["id"])
    return count_pickups(unique)


def stream(
    spark: SparkSession,
    *,
    brokers: str,
    topic: str,
    checkpoint: str,
    save: Callable[[list[tuple[datetime, int, int]]], None],
    lateness: str = "10 minutes",
    batch: int = 50_000,
) -> Any:
    """Start the Kafka -> store query. `save` must be safe to repeat with the same rows."""
    messages = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", brokers)
        .option("subscribe", topic)
        .option("startingOffsets", "earliest")
        .option("maxOffsetsPerTrigger", batch)
        .load()
    )

    def write(counts: DataFrame, _: int) -> None:
        # At most 263 rows per finished window, so collecting to the driver is cheap.
        rows = [(r["window_start"], r["zone"], r["pickups"]) for r in counts.collect()]
        if rows:
            save(rows)

    return (
        live_counts(parse(messages), lateness)
        .writeStream.outputMode("append")
        .option("checkpointLocation", checkpoint)
        .foreachBatch(write)
        .start()
    )
