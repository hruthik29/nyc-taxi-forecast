"""Training, backtesting, and the rule for replacing the model in service."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from scipy.special import gammaln

from nyc_taxi_forecast.features import (
    CATEGORICAL,
    HORIZONS,
    MIN_HISTORY,
    NAMES,
    Floats,
    Ints,
    Panel,
    build,
)

NAME = "nyc-taxi-forecast"
CHAMPION = "champion"
PARAMS: dict[str, Any] = {
    "objective": "poisson",
    "learning_rate": 0.1,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "cat_smooth": 20,
    "max_bin": 263,  # one per zone
    "verbosity": -1,
    "seed": 7,
}
TUNING_DAYS = 14
Predict = Callable[[Floats], Floats]


def _column(name: str) -> Predict:
    i = NAMES.index(name)
    return lambda x: x[:, i]


def _scaled_usual(x: Floats) -> Floats:
    """The four-week average, scaled by how busy the city is right now."""
    return _column("same_slot_4_weeks")(x) * _column("city_vs_usual")(x)


BASELINES: dict[str, Predict] = {
    "last window": _column("lag_1"),
    "same time last week": _column("same_slot_last_week"),
    "four-week average": _column("same_slot_4_weeks"),
    "four-week average, scaled to today": _scaled_usual,
}


def origins(panel: Panel, start: pd.Timestamp, end: pd.Timestamp) -> Ints:
    """Origins whose every target falls in [start, end)."""
    first = max(panel.index(start) - 1, MIN_HISTORY - 1)
    last = min(panel.index(end), len(panel.times)) - max(HORIZONS)
    return np.arange(first, last, dtype=np.int64)


def examples(panel: Panel, at: Ints, horizon: int) -> tuple[Floats, Floats]:
    x, y = build(panel, at, horizon), panel.values[at + horizon].reshape(-1)
    known = np.isfinite(y)
    return x[known], y[known]


def train(panel: Panel, end: pd.Timestamp, *, sample: int = 3000, rounds: int = 600) -> Any:
    """Fit on everything before `end`. The last two weeks of that choose when to stop."""
    tuning_start = end - pd.Timedelta(days=TUNING_DAYS)
    rng = np.random.default_rng(7)

    def dataset(at: Ints, size: int, reference: Any = None) -> Any:
        at = np.sort(rng.choice(at, min(size, len(at)), replace=False))
        parts = [examples(panel, at, h) for h in HORIZONS]
        return lgb.Dataset(
            np.concatenate([x for x, _ in parts]),
            np.concatenate([y for _, y in parts]),
            feature_name=list(NAMES),
            categorical_feature=list(CATEGORICAL),
            reference=reference,
        )

    fit = dataset(origins(panel, panel.times[0], tuning_start), sample)
    tune = dataset(origins(panel, tuning_start, end), sample // 6, fit)
    return lgb.train(
        PARAMS, fit, rounds, valid_sets=[tune], callbacks=[lgb.early_stopping(50, verbose=False)]
    )


def score(
    panel: Panel,
    start: pd.Timestamp,
    end: pd.Timestamp,
    models: dict[str, Predict],
    floor_of: str | None = None,
) -> pd.DataFrame:
    """Error on every origin in [start, end), for each model and horizon.

    WAPE is total absolute error over total pickups, so busy zones count for more. Every model
    is scored on the same rows: those where all of them can answer.
    """
    at, rows = origins(panel, start, end), []
    for horizon in HORIZONS:
        totals = {name: 0.0 for name in models}
        if floor_of:
            totals["(noise floor)"] = 0.0
        pickups, count = 0.0, 0
        for chunk in np.array_split(at, max(1, len(at) // 500)):
            x, y = examples(panel, chunk, horizon)
            guesses = {name: predict(x) for name, predict in models.items()}
            usable = np.all([np.isfinite(g) for g in guesses.values()], axis=0)
            for name, guess in guesses.items():
                totals[name] += float(np.abs(guess - y)[usable].sum())
            if floor_of:
                totals["(noise floor)"] += float(noise_floor(guesses[floor_of])[usable].sum())
            pickups += float(y[usable].sum())
            count += int(usable.sum())
        for name, error in totals.items():
            rows.append(
                {
                    "model": name,
                    "minutes_ahead": horizon * 15,
                    "absolute_error": error,
                    "pickups": pickups,
                    "rows": count,
                }
            )
    return pd.DataFrame(rows)


def wape(scores: pd.DataFrame, *by: str) -> pd.Series:
    sums = scores.groupby(["model", *by])[["absolute_error", "pickups"]].sum()
    return cast(pd.Series, sums["absolute_error"] / sums["pickups"])


def noise_floor(rate: Floats) -> Floats:
    """Expected absolute error of a perfect forecast, if pickups arrive at random (Poisson)."""
    rate = np.maximum(rate, 1e-9)
    k = np.floor(rate)
    log = -rate + (k + 1) * np.log(rate) - gammaln(k + 1)
    return cast(Floats, 2 * np.exp(log))


def backtest(panel: Panel, months: int, **options: int) -> pd.DataFrame:
    """For each of the last `months` months: train on what came before, then predict it."""
    stop = (panel.times[-1] + pd.Timedelta(minutes=15)).normalize()
    results = []
    for back in range(months, 0, -1):
        start, end = stop - pd.DateOffset(months=back), stop - pd.DateOffset(months=back - 1)
        booster = train(panel, start, **options)
        scores = score(panel, start, end, {"model": booster.predict, **BASELINES}, "model")
        results.append(scores.assign(month=f"{start:%Y-%m}"))
    return pd.concat(results, ignore_index=True)


@dataclass(frozen=True)
class Release:
    version: str
    promoted: bool
    reason: str
    wape: dict[str, float]


def release(panel: Panel, holdout_days: int = 28, **options: int) -> Release:
    """Train a candidate, and put it in service only if it wins on the latest weeks."""
    end = panel.times[-1] + pd.Timedelta(minutes=15)
    cutoff = end - pd.Timedelta(days=holdout_days)
    client = MlflowClient()
    contenders = dict(BASELINES)

    try:
        current = client.get_model_version_by_alias(NAME, CHAMPION)
    except MlflowException as e:
        if e.error_code not in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            raise
    else:
        if pd.Timestamp(current.tags["trained_before"]) > cutoff:
            raise ValueError("the model in service has already seen part of this holdout")
        contenders["champion"] = load().predict

    booster = train(panel, cutoff, **options)
    results = wape(score(panel, cutoff, end, {"candidate": booster.predict, **contenders}))
    wapes = {str(k): float(v) for k, v in results.items()}
    rival = min(contenders, key=lambda name: wapes[name])
    promoted = wapes["candidate"] < wapes[rival]
    verb = "beats" if promoted else "does not beat"
    reason = f"candidate {wapes['candidate']:.4f} {verb} {rival} {wapes[rival]:.4f}"

    mlflow.set_experiment(NAME)
    with mlflow.start_run():
        mlflow.log_params({**PARAMS, "trees": booster.best_iteration, "holdout_days": holdout_days})
        mlflow.log_metrics(
            {f"wape_{k.replace(',', '').replace(' ', '_')}": v for k, v in wapes.items()}
        )
        mlflow.set_tag("decision", reason)
        info = mlflow.lightgbm.log_model(booster, name="model", registered_model_name=NAME)
    version = str(info.registered_model_version)
    client.set_model_version_tag(NAME, version, "trained_before", str(cutoff))
    client.set_model_version_tag(NAME, version, "features", ",".join(NAMES))
    if promoted:
        client.set_registered_model_alias(NAME, CHAMPION, version)
    return Release(version, promoted, reason, wapes)


def load() -> Any:
    """The model in service. Refuses one trained on a different set of features."""
    booster = mlflow.lightgbm.load_model(f"models:/{NAME}@{CHAMPION}")
    if booster.feature_name() != list(NAMES):
        raise RuntimeError("the registered model was trained on different features")
    return booster
