"""Figures and error analysis for the evaluate step.

Outputs contain aggregated values only. With a single series, the forecast figure shows its values.
"""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .brief import Brief
from .evaluation import FittedModel, compute_metrics, forecast, series_names, times_of

{% include "common/plot_helpers.py" %}


def make_figures(model: FittedModel, test: pd.DataFrame, brief: Brief, folder: Path) -> list[Path]:
{% include "common/plots_start.py" %}
    # AGENT:EXTEND plots
    # Add figures here and return their paths. List new files in the docstrings.
    return [
        _plot_forecast(model, test, brief, folder / "forecast_vs_actual.png"),
        _plot_steps(error_analysis(model, test, brief)["by_step"], folder / "error_by_step.png"),
    ]


def _plot_forecast(model: FittedModel, test: pd.DataFrame, brief: Brief, path: Path) -> Path:
    # Use every horizon-th origin, so that each period is forecast once.
    moments = np.sort(times_of(test, "origin").unique())
    chosen = test[times_of(test, "origin").isin(moments[:: brief.horizon])]
    lines = pd.DataFrame(
        {
            "time": times_of(chosen, brief.time_column),
            "actual": chosen[brief.target_column],
            "forecast": forecast(model, chosen, brief),
        }
    )
    lines = lines.groupby("time").mean()
    figure, axes = _new_figure(
        "Forecast and actual values (test periods)", "Time", "Average over all series"
    )
    axes.plot(lines.index, lines["actual"], color=MUTED, linewidth=1.5, label="actual")
    axes.plot(lines.index, lines["forecast"], color=SERIES, linewidth=2, label="forecast")
    axes.legend(frameon=False)
    figure.autofmt_xdate()
    return _save(figure, path)


def _plot_steps(by_step: list[dict[str, Any]], path: Path) -> Path:
    figure, axes = _new_figure(
        "Error by horizon step (test periods)", "Periods ahead", "Mean absolute error"
    )
    axes.bar([row["step"] for row in by_step], [row["mae"] for row in by_step], color=SERIES)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    return _save(figure, path)


def error_analysis(model: FittedModel, test: pd.DataFrame, brief: Brief) -> dict[str, Any]:
    """Measure errors by horizon step and by series, to show where the model is weak.

    Args:
        model: Fitted model.
        test: Test data with features and target.
        brief: Project brief.

    Returns:
        All metrics for each step (`by_step`) and for each series (`by_series`).
    """
    target = test[brief.target_column].to_numpy(dtype=float)
    forecasts = forecast(model, test, brief)
    series = series_names(test, brief).to_numpy()

    def metrics_by(name: str, groups: np.ndarray) -> list[dict[str, Any]]:
        return [
            {
                name: group.item() if isinstance(group, np.generic) else group,
                "forecasts": int((groups == group).sum()),
                **compute_metrics(
                    target[groups == group],
                    forecasts[groups == group],
                    series[groups == group],
                    model.settings["mase_scale"],
                ),
            }
            for group in np.unique(groups)
        ]

    # AGENT:EXTEND error-analysis
    # Add the groups that matter for the decision in project_brief.yaml.
    return {
        "by_step": metrics_by("step", test["step"].to_numpy()),
        "by_series": metrics_by("series", series),
    }
