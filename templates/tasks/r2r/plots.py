"""Figures and error analysis for the evaluate step.

They contain numbers only, never inputs or outputs.
"""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .dataset import CONCEPT
from .resources import input_kind

{% include "common/plot_helpers.py" %}


def make_figures(tables: dict[str, pd.DataFrame], metric: str, folder: Path) -> list[Path]:
    """Create the figures for the last evaluation.

    Args:
        tables: Scores of each output, by name of the method.
        metric: Metric to show.
        folder: Destination folder.

    Returns:
        The files that were written.
    """
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    # AGENT:EXTEND plots
    # Add figures here and return their paths. List new files in the docstrings.
    return [
        _plot_methods(tables, metric, folder / "scores_by_method.png"),
        _plot_scores(tables, metric, folder / "score_distribution.png"),
    ]


def _plot_methods(tables: dict[str, pd.DataFrame], metric: str, path: Path) -> Path:
    label = metric.replace("_", " ")
    figure, axes = _new_figure("Model, wrong inputs and baselines (test inputs)", label, "")
    names = [name.replace("_", " ") for name in tables]
    axes.barh(names[::-1], [table[metric].mean() for table in tables.values()][::-1], color=SERIES)
    axes.grid(visible=False, axis="y")
    return _save(figure, path)


def _plot_scores(tables: dict[str, pd.DataFrame], metric: str, path: Path) -> Path:
    label = metric.replace("_", " ")
    figure, axes = _new_figure("Scores of single outputs (test inputs)", label, "Outputs")
    values = [tables["model"][metric], tables["wrong_inputs"][metric]]
    axes.hist(values, bins=12, color=[SERIES, "#c2c2c2"], label=["model", "wrong inputs"])
    axes.legend(frameon=False)
    return _save(figure, path)


MINIMUM_SEGMENT_ROWS = 5


def error_analysis(scores: pd.DataFrame, rows: pd.DataFrame, metric: str) -> dict[str, Any]:
    """Average the scores by description of the input, to show where the model is weak.

    Numbers are divided into quartiles. Segments with fewer than `MINIMUM_SEGMENT_ROWS` inputs are
    left out.

    Args:
        scores: Scores of the model, one row for each input.
        rows: Manifest row of each input, in the same order.
        metric: Metric to average.

    Returns:
        Number of inputs and mean score of each segment, by column.
    """
    # AGENT:EXTEND error-analysis
    # Add the segments that matter for the purpose in project_brief.yaml.
    columns = [f"input_{name}" for name in input_kind.NUMBERS]
    segments: dict[str, Any] = {}
    for name in (*columns, CONCEPT):
        if name not in rows:
            continue
        values = rows[name].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(values) and values.nunique() > 4:
            values = pd.qcut(values, 4, duplicates="drop").astype(str)
        groups = scores[metric].groupby(values.astype(str)).agg(["size", "mean"])
        segments[name] = [
            {"segment": str(segment), "inputs": int(row["size"]), "mean_score": float(row["mean"])}
            for segment, row in groups[groups["size"] >= MINIMUM_SEGMENT_ROWS].iterrows()
        ]
    return {"metric": metric, "by_segment": segments}
