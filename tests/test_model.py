from __future__ import annotations

from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import pytest

from nyc_taxi_forecast import model
from nyc_taxi_forecast.features import HORIZONS, MIN_HISTORY, Panel


@pytest.fixture(autouse=True)
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setattr(model, "TUNING_DAYS", 2)


def release(panel: Panel, **options: Any) -> model.Release:
    return model.release(panel, holdout_days=2, sample=150, **{"rounds": 60, **options})


def test_origins_keep_every_target_inside_the_period(panel: Panel) -> None:
    start, end = panel.times[MIN_HISTORY + 20], panel.times[MIN_HISTORY + 60]
    at = model.origins(panel, start, end)
    targets = panel.times[np.concatenate([at + h for h in HORIZONS])]
    assert targets.min() == start
    assert targets.max() == end - pd.Timedelta(minutes=15)


def test_wape_is_total_error_over_total_pickups(panel: Panel) -> None:
    start = panel.times[-200]
    end = panel.times[-1] + pd.Timedelta(minutes=15)
    scores = model.score(panel, start, end, {"zero": lambda x: np.zeros(len(x), np.float32)})
    assert model.wape(scores)["zero"] == pytest.approx(1.0)


def test_noise_floor_matches_simulation() -> None:
    for rate in (0.3, 4.0, 37.5):
        draws = np.random.default_rng(0).poisson(rate, 400_000)
        expected = np.abs(draws - rate).mean()
        assert model.noise_floor(np.array([rate]))[0] == pytest.approx(expected, rel=0.01)


def test_a_model_that_wins_is_put_in_service(panel: Panel) -> None:
    result = release(panel)
    assert result.promoted, result.reason
    assert model.load().feature_name()[0] == "zone"


def test_a_worse_model_does_not_replace_the_one_in_service(panel: Panel) -> None:
    first = release(panel)
    second = release(panel, rounds=1)
    assert first.promoted and not second.promoted
    current = mlflow.MlflowClient().get_model_version_by_alias(model.NAME, model.CHAMPION)
    assert str(current.version) == first.version


def test_a_champion_is_never_scored_on_data_it_was_trained_on(panel: Panel) -> None:
    release(panel)
    with pytest.raises(ValueError, match="already seen"):
        model.release(panel, holdout_days=4, sample=50, rounds=5)
