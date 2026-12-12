"""curbcast history | backtest | train | seed | stream | replay | serve"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

# Heavy imports (Spark, LightGBM, MLflow) stay inside the command that needs them.
DATA = Path(os.environ.get("CURBCAST_DATA", "data"))
BROKERS = os.environ.get("CURBCAST_BROKERS", "localhost:9092")
TOPIC = os.environ.get("CURBCAST_TOPIC", "pickups")
DATABASE = os.environ.get("CURBCAST_DATABASE", "sqlite:///curbcast.db")
MLFLOW = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")


def _counts() -> pd.DataFrame:
    file = DATA / "demand.parquet"
    if not file.exists():
        raise SystemExit("no history yet: run `curbcast history` first")
    return pd.read_parquet(file)


def history(_: argparse.Namespace) -> None:
    from curbcast import demand

    counts = demand.history(demand.session(), (DATA / "raw").glob("*.parquet"))
    counts.to_parquet(DATA / "demand.parquet")
    print(f"{counts['pickups'].sum():,} pickups in {len(counts):,} zone-windows")


def backtest(args: argparse.Namespace) -> None:
    from curbcast import model
    from curbcast.features import Panel

    scores = model.backtest(Panel.from_counts(_counts()), args.months, sample=args.sample)
    for by in ("month", "minutes_ahead"):
        print((model.wape(scores, by).unstack() * 100).round(2).to_string(), "\n")
    print((model.wape(scores) * 100).round(2).sort_values().to_string())


def train(args: argparse.Namespace) -> None:
    import mlflow

    from curbcast import model
    from curbcast.features import Panel

    mlflow.set_tracking_uri(MLFLOW)
    counts = _counts()
    if args.before:
        counts = counts[counts["window_start"] < args.before]
    result = model.release(Panel.from_counts(counts), args.holdout_days, sample=args.sample)
    print(f"version {result.version}: {'in service' if result.promoted else 'not promoted'}")
    print(result.reason)


def seed(args: argparse.Namespace) -> None:
    from curbcast.store import Store

    counts = _counts()
    start = args.before - pd.Timedelta(days=args.days)
    counts = counts[(counts["window_start"] >= start) & (counts["window_start"] < args.before)]
    Store(DATABASE).save(counts.itertuples(index=False, name=None))
    print(f"stored {len(counts):,} zone-windows before {args.before}")


def stream(_: argparse.Namespace) -> None:
    from curbcast import demand
    from curbcast.store import Store

    query = demand.stream(
        demand.session(kafka=True),
        brokers=BROKERS,
        topic=TOPIC,
        checkpoint=str(DATA / "checkpoint"),
        save=Store(DATABASE).save,
    )
    query.awaitTermination()


def replay(args: argparse.Namespace) -> None:
    from curbcast import replay as source

    file = DATA / "raw" / f"yellow_tripdata_{args.start:%Y-%m}.parquet"
    events = source.trips(file, args.start, args.start + pd.Timedelta(hours=args.hours))
    source.create_topic(BROKERS, TOPIC)
    sent = source.replay(events, brokers=BROKERS, topic=TOPIC, speed=args.speed)
    print(f"sent {sent:,} pickups")


def serve(args: argparse.Namespace) -> None:
    import mlflow
    import uvicorn

    from curbcast import model
    from curbcast.api import Forecaster, create_app
    from curbcast.store import Store

    mlflow.set_tracking_uri(MLFLOW)
    app = create_app(lambda: Forecaster(Store(DATABASE), model.load()))
    uvicorn.run(app, host=args.host, port=args.port)


def main() -> None:
    parser = argparse.ArgumentParser(prog="curbcast")
    commands = parser.add_subparsers(required=True)

    commands.add_parser("history", help="count pickups in data/raw").set_defaults(run=history)

    p = commands.add_parser("backtest", help="score against the baselines, month by month")
    p.add_argument("--months", type=int, default=3)
    p.add_argument("--sample", type=int, default=3000, help="origins to train on")
    p.set_defaults(run=backtest)

    p = commands.add_parser("train", help="train, register, and promote if it wins")
    p.add_argument("--before", type=pd.Timestamp, help="ignore demand from this time on")
    p.add_argument("--holdout-days", type=int, default=28)
    p.add_argument("--sample", type=int, default=3000, help="origins to train on")
    p.set_defaults(run=train)

    p = commands.add_parser("seed", help="load recent history into the store")
    p.add_argument("--before", type=pd.Timestamp, required=True)
    p.add_argument("--days", type=int, default=29)
    p.set_defaults(run=seed)

    commands.add_parser("stream", help="count pickups from Kafka").set_defaults(run=stream)

    p = commands.add_parser("replay", help="play recorded trips into Kafka")
    p.add_argument("--start", type=pd.Timestamp, required=True)
    p.add_argument("--hours", type=float, default=6)
    p.add_argument("--speed", type=float, default=60, help="0 sends as fast as possible")
    p.set_defaults(run=replay)

    p = commands.add_parser("serve", help="run the forecast API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(run=serve)

    args = parser.parse_args()
    args.run(args)
