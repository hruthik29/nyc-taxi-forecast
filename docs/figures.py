"""Draws the README's charts: uv run --with matplotlib python docs/figures.py (needs data/demand.parquet)"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nyc_taxi_forecast import model, zones
from nyc_taxi_forecast.features import HORIZONS, Panel, build

INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, GREY = "#257de0", "#9a9a9a"
OUT = Path(__file__).parent
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID, "figure.dpi": 200})  # fmt: skip


def clean(ax: plt.Axes) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)


def one_day(panel: Panel, booster: object, day: pd.Timestamp) -> None:
    """The whole hour ahead, forecast every 15 minutes, against what happened."""
    names, show = (
        zones.names(),
        [237, 161, 132],
    )  # Upper East Side South, Midtown Center, JFK Airport
    first = panel.index(day)
    at = np.arange(first - 1, first + 92, dtype=np.int64)
    ahead = [booster.predict(build(panel, at, h)).reshape(len(at), -1) for h in HORIZONS]
    real = [panel.values[at + h] for h in HORIZONS]
    when = [panel.times[i] + pd.Timedelta(minutes=15) for i in at]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharex=True)
    for ax, zone in zip(axes, show, strict=True):
        ax.plot(when, sum(real)[:, zone - 1], color=GREY, lw=1.6, label="What happened")
        ax.plot(when, sum(ahead)[:, zone - 1], color=BLUE, lw=2, label="Forecast as the hour began")
        ax.set_title(names[zone], loc="left", fontsize=10, fontweight="bold")
        ax.set_ylim(0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_xticks(
            [day + pd.Timedelta(hours=h) for h in (0, 6, 12, 18)],
            ["midnight", "6 am", "noon", "6 pm"],
        )
        clean(ax)
    axes[0].set_ylabel("Pickups in the next hour")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False, fontsize=9
    )
    fig.text(0.012, 0.95, f"{day:%A, %d %B %Y}, a day the model had never seen", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "one-day.png")


def errors(scores: pd.DataFrame) -> None:
    table = model.wape(scores).mul(100).drop("(noise floor)").sort_values(ascending=False)
    floor = model.wape(scores)["(noise floor)"] * 100
    labels = {"model": "This model", "last window": "Last 15 minutes repeated"}
    fig, ax = plt.subplots(figsize=(10, 2.9))
    bars = ax.barh([labels.get(n, n[0].upper() + n[1:]) for n in table.index], table,
                   height=0.6, color=[BLUE if n == "model" else GREY for n in table.index])  # fmt: skip
    ax.bar_label(bars, [f"{v:.1f}%" for v in table], padding=6, color=INK, fontsize=10)
    ax.axvline(floor, color=INK, lw=1, ls=(0, (3, 3)))
    ax.text(
        floor,
        len(table) - 0.42,
        f"Best possible, about {floor:.1f}%",
        ha="center",
        va="bottom",
        fontsize=9,
        color=SOFT,
    )
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=10, labelcolor=INK)
    clean(ax)
    ax.spines["bottom"].set_visible(False)
    fig.text(
        0.012, 0.93, "Forecast error over April, May and June 2026 (lower is better)", fontsize=11
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "errors.png")


if __name__ == "__main__":
    panel = Panel.from_counts(pd.read_parquet("data/demand.parquet"))
    scores = model.backtest(panel, 3)
    print((model.wape(scores) * 100).round(2).to_string())
    errors(scores)
    one_day(panel, model.train(panel, pd.Timestamp("2026-06-01")), pd.Timestamp("2026-06-10"))
