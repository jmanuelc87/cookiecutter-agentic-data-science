"""Figures and error analysis for the evaluate step.

Outputs contain aggregated values only, never single data rows.
"""

{% if cookiecutter.data_type != "tabular" %}
import shutil
{% endif %}
from itertools import pairwise
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

{% if cookiecutter.data_type != "tabular" %}
from . import samples
{% endif %}
from .brief import Brief
from .evaluation import FittedModel
{% if cookiecutter.data_type == "tabular" %}
from .features import feature_columns
{% endif %}

{% include "common/plot_helpers.py" %}


def make_figures(model: FittedModel, test: pd.DataFrame, brief: Brief, folder: Path) -> list[Path]:
{% include "common/plots_start.py" %}
    target = test[brief.target_column]
    predictions = model.pipeline.predict(test)
    # AGENT:EXTEND plots
    # Add figures here and return their paths. List new files in the docstrings.
    return [
        _plot_predictions(target, predictions, folder / "predicted_vs_actual.png"),
        _plot_residuals(predictions - target.to_numpy(), folder / "residuals.png"),
    ]


def _plot_predictions(target: pd.Series, predictions: np.ndarray, path: Path) -> Path:
    low, high = min(target.min(), predictions.min()), max(target.max(), predictions.max())
    figure, axes = _new_figure("Predicted and actual values (test rows)", "Actual", "Predicted")
    # Binned counts instead of points, so no single row can be read from the figure.
    axes.hexbin(target, predictions, gridsize=18, cmap="Blues", mincnt=1, linewidths=0.2)
    axes.plot([low, high], [low, high], color=MUTED, linewidth=1, linestyle="--")
    return _save(figure, path)


def _plot_residuals(residuals: np.ndarray, path: Path) -> Path:
    figure, axes = _new_figure("Errors (test rows)", "Predicted minus actual", "Rows")
    axes.hist(residuals, bins=20, color=SERIES, edgecolor="#ffffff", linewidth=2)
    axes.axvline(0, color=MUTED, linewidth=1, linestyle="--")
    return _save(figure, path)


{% include "common/segments.py" %}


def _errors_by_target_range(
    target: pd.Series, errors: pd.Series, limits: list[float]
) -> list[dict[str, Any]]:
    """Average the errors in each range of the target. A limit belongs to the range below it."""
    result = []
    edges: list[float | None] = [None, *limits, None]
    codes = np.searchsorted(limits, target, side="left")
    for position, (low, high) in enumerate(pairwise(edges)):
        chosen = errors[codes == position]
        if len(chosen) >= MINIMUM_SEGMENT_ROWS:
            result.append(
                {
                    "above": low,
                    "up_to": high,
                    "rows": len(chosen),
                    "mean_absolute_error": float(chosen.abs().mean()),
                    "mean_error": float(chosen.mean()),
                }
            )
    return result


def error_analysis(model: FittedModel, test: pd.DataFrame, brief: Brief) -> dict[str, Any]:
    """Measure errors by target range and by segment, to show where the model is weak.

    Numeric features are divided into quartiles. Ranges and segments with fewer than
    `MINIMUM_SEGMENT_ROWS` rows are left out.

    Args:
        model: Fitted model.
        test: Test data with features and target.
        brief: Project brief.

    Returns:
        `by_target_range` has the errors between the quartiles of the training target. A positive
        `mean_error` means that the model predicts too much. `by_segment` has the row count and
        mean absolute error of each segment, by feature.
    """
    target = test[brief.target_column]
    errors = pd.Series(model.pipeline.predict(test) - target.to_numpy(), index=test.index)
    return {
        "by_target_range": _errors_by_target_range(target, errors, model.settings["target_ranges"]),
        "by_segment": _segments(errors.abs(), test, brief),
    }
{% if cookiecutter.data_type != "tabular" %}


{% include "data/media/examples.py" %}
{% endif %}
