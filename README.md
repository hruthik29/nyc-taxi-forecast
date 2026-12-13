# nyc-taxi-forecast

[![ci](https://github.com/hruthik29/nyc-taxi-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/hruthik29/nyc-taxi-forecast/actions/workflows/ci.yml)

Forecasts yellow taxi pickups for each New York taxi zone over the next hour, in 15-minute steps.
Pickups arrive through Kafka, Spark counts them, and an API serves forecasts from a LightGBM
model that had to beat simple rules to be put in service.

```
trip files ──> Spark (batch) ──> train ──> MLflow registry ──┐
                    │ same counting code                     v
trips ──> Kafka ──> Spark (stream) ──> Postgres ──────────> API
```

![Forecast and actual pickups in three zones over one day](docs/one-day.png)

Each point is the number of pickups over the following hour. The model was trained on data from before June. It follows the daily
pattern closely and misses JFK's sudden afternoon peak.

## At a glance

| | |
|---|---|
| **Problem** | Knowing where taxis will be needed in the next hour, from a stream that arrives out of order |
| **Approach** | One definition of demand for training and serving, and a model that must beat simple rules to go live |
| **Built with** | Kafka, Spark Structured Streaming, LightGBM, MLflow, Postgres, FastAPI, Docker Compose |
| **Tested on** | Three months the model had not seen, for all 263 zones |

## Results

Backtest over April, May and June 2026. For each month the model is trained only on earlier data,
then predicts every 15 minutes for all 263 zones. Error is WAPE: total absolute error divided by
total pickups.

![This model has 24.6% error against 27.1% for the best simple rule](docs/errors.png)

| | 15 min | 30 min | 45 min | 60 min | All |
|---|---|---|---|---|---|
| **This model** | **23.8%** | **24.4%** | **24.9%** | **25.2%** | **24.6%** |
| Four-week average, scaled to today | 26.7% | 27.0% | 27.2% | 27.4% | 27.1% |
| Four-week average | 28.8% | 28.8% | 28.8% | 28.8% | 28.8% |
| Last window | 29.0% | 32.1% | 34.8% | 37.6% | 33.4% |
| Same time last week | 34.5% | 34.5% | 34.5% | 34.5% | 34.5% |
| *Noise floor (estimate)* | *19.8%* | *19.8%* | *19.8%* | *19.8%* | *19.8%* |

The noise floor is what a perfect forecast would still get wrong if pickups arrive at random
(Poisson) at the rates the model predicts. The average is about 9% less error than the best simple
rule, and roughly a third of the gap between that rule and the floor.

Settings were chosen on the last two weeks of March, before the test months. Reproduce the table
with `nyc-taxi-forecast history && nyc-taxi-forecast backtest` (about five minutes on a laptop).

## Run it

Needs Docker; tested with 8 GB given to it. Download some months of
[yellow taxi trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) into
`data/raw/`; the results above use July 2025 to June 2026.

```sh
docker compose build api
docker compose run --rm cli history                       # count pickups in the files
docker compose run --rm cli train --before 2026-06-30     # train, register, promote if it wins
docker compose run --rm cli seed --before 2026-06-30      # four weeks of recent demand
docker compose up -d stream api
docker compose run --rm cli replay --start 2026-06-30 --hours 17.5 --speed 1800

curl 'localhost:8000/v1/forecasts/busiest?limit=3'
curl localhost:8000/v1/forecasts/161
```

A reply from a model trained and served on a laptop, cut to two zones:

<img src="docs/api.png" width="600" alt="The API's forecast for the two busiest zones">

In that replay, the 5,326 zone-windows the stream stored matched the batch counts exactly.

## Design

**One definition of demand.** Training and serving share `count_pickups` and `features.build`.
Tests check that serving, with only four weeks of stored rows, builds the same features as training
does from the full history, and that changing the future never changes a feature.

**Each pickup counts once.** Spark drops repeated event ids, and the store *sets* each window's
count instead of adding to it, so a batch replayed after a crash changes nothing.
`tests/test_stream.py` sends duplicated, out-of-order and malformed events through a real broker,
stops the query halfway, resumes it, and requires the batch answer.

**One bad clock cannot stop the stream.** Spark's watermark follows the newest event it has seen.
A single event dated 2031 would make every real one after it look late and be dropped, so events
dated after their own Kafka timestamp are rejected first.

**Kafka messages are keyed by event id, not zone.** The watermark is shared by all partitions.
Keying by zone would leave the busy partitions behind during a catch-up, and their events dropped.

**A new model has to win.** `train` scores the candidate, the baselines and the model in service
on the same latest four weeks. Only a winner gets the `champion` alias, and a model is never
compared on data it was trained on.

**Gaps are not zeros.** A zone with no row had no pickups. A window with no rows at all is
unknown, and the API returns 503 if one falls in the last hour. The year has one such gap: the
hour skipped by daylight saving on 8 March.

## Where things are

| Path | What it does |
|---|---|
| [`src/nyc_taxi_forecast/demand.py`](src/nyc_taxi_forecast/demand.py) | Counts pickups, in batch and from the stream |
| [`src/nyc_taxi_forecast/features.py`](src/nyc_taxi_forecast/features.py) | What the model sees |
| [`src/nyc_taxi_forecast/model.py`](src/nyc_taxi_forecast/model.py) | Training, backtesting and the rule for going live |
| [`src/nyc_taxi_forecast/store.py`](src/nyc_taxi_forecast/store.py) | Stored counts |
| [`src/nyc_taxi_forecast/api.py`](src/nyc_taxi_forecast/api.py) | The forecast API |
| [`src/nyc_taxi_forecast/replay.py`](src/nyc_taxi_forecast/replay.py) | Sends old trips through Kafka |
| [`docs/figures.py`](docs/figures.py) | Draws the charts above |

## Limits

- "Live" means replayed: the city publishes these records weeks later. A real deployment needs a
  live source of pickups.
- Pickups are trips that happened. People who wanted a taxi and found none are not in the data.
- A window is final 10 minutes of event time after it closes, so the first forecast step has
  mostly passed by then. Events later than that are not counted.
- Times are New York wall-clock time. The hour repeated each November is counted as one hour with
  twice the pickups.
- There is no weather, event or airport data, and no prediction interval.
- Rejected events are dropped without being stored or counted.
- The API has no authentication, and the Compose passwords are for local use only.

## Development

```sh
uv sync
uv run ruff check . && uv run mypy && uv run pytest
```

The stream and Postgres tests run when `TEST_KAFKA` and `TEST_POSTGRES` are set, as in CI. Spark
streaming does not run directly on Windows; use the container.

Trip data: NYC Taxi & Limousine Commission.
