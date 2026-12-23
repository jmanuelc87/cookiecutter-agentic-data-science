"""Figures and error analysis for the evaluate step.

Outputs contain aggregated values only, never single data rows.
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
{% if cookiecutter.task == "classification" %}
from sklearn.metrics import confusion_matrix, roc_curve
{% endif %}

from .brief import Brief
from .config import EvaluationConfig
{% if cookiecutter.task == "classification" %}
from .evaluation import predict_labels
{% endif %}
from .features import feature_columns

SERIES = "#257de0"
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
MINIMUM_SEGMENT_ROWS = 5


def _new_figure(title: str, x_label: str, y_label: str) -> tuple[Figure, Axes]:
    figure, axes = plt.subplots(figsize=(5.5, 4.5), layout="constrained")
    axes.set_title(title, color=INK, loc="left")
    axes.set_xlabel(x_label, color=MUTED)
    axes.set_ylabel(y_label, color=MUTED)
    axes.tick_params(colors=MUTED)
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color("#c2c2c2")
    axes.grid(color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    return figure, axes


def _save(figure: Figure, path: Path) -> Path:
    # Without the software version, the same data always gives the same file.
    figure.savefig(path, dpi=120, metadata={"Software": None})
    plt.close(figure)
    return path


def make_figures(
    model: Any, test: pd.DataFrame, brief: Brief, config: EvaluationConfig, folder: Path
) -> list[Path]:
    """Create the figures for the last evaluation.

    Args:
        model: Fitted pipeline.
        test: Test data with features and target.
        brief: Project brief.
        config: Evaluation settings.
        folder: Destination folder.

    Returns:
        The files that were written.
    """
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    target = test[brief.target_column]
{% if cookiecutter.task == "classification" %}
    probabilities = model.predict_proba(test)
    classes = list(model.classes_)
    labels = predict_labels(probabilities, classes, config.decision_threshold)
{% else %}
    predictions = model.predict(test)
{% endif %}
    # AGENT:EXTEND plots
    # Add figures here and return their paths. List new files in the docstrings.
{% if cookiecutter.task == "classification" %}
    files = [_plot_confusion(target, labels, classes, folder / "confusion_matrix.png")]
    if len(classes) == 2:
        files.append(_plot_roc(target == classes[1], probabilities[:, 1], folder / "roc_curve.png"))
    return files
{% else %}
    return [
        _plot_predictions(target, predictions, folder / "predicted_vs_actual.png"),
        _plot_residuals(predictions - target.to_numpy(), folder / "residuals.png"),
    ]
{% endif %}


{% if cookiecutter.task == "classification" %}
def _plot_confusion(target: pd.Series, labels: np.ndarray, classes: list[Any], path: Path) -> Path:
    counts = confusion_matrix(target, labels, labels=classes)
    figure, axes = _new_figure("Confusion matrix (test rows)", "Predicted", "Actual")
    axes.grid(visible=False)
    axes.imshow(counts, cmap="Blues", vmin=0)
    axes.set_xticks(range(len(classes)), [str(label) for label in classes])
    axes.set_yticks(range(len(classes)), [str(label) for label in classes])
    for (row, column), count in np.ndenumerate(counts):
        color = "#ffffff" if count > counts.max() / 2 else INK
        axes.text(column, row, str(count), ha="center", va="center", color=color)
    return _save(figure, path)


def _plot_roc(is_positive: pd.Series, scores: np.ndarray, path: Path) -> Path:
    false_positive, true_positive, _ = roc_curve(is_positive, scores)
    figure, axes = _new_figure("ROC curve (test rows)", "False positive rate", "True positive rate")
    axes.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
    axes.text(0.62, 0.55, "random guess", color=MUTED)
    axes.plot(false_positive, true_positive, color=SERIES, linewidth=2)
    axes.set_aspect("equal")
    return _save(figure, path)


{% else %}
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


{% endif %}
def error_analysis(
    model: Any, test: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> dict[str, list[dict[str, Any]]]:
    """Measure errors by segment, to show where the model is weak.

    Numeric features are divided into quartiles. Segments with fewer than
    `MINIMUM_SEGMENT_ROWS` rows are left out.

    Args:
        model: Fitted pipeline.
        test: Test data with features and target.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
{% if cookiecutter.task == "classification" %}
        Row count and error rate of each segment, by feature.
{% else %}
        Row count and mean absolute error of each segment, by feature.
{% endif %}
    """
{% if cookiecutter.task == "classification" %}
    probabilities = model.predict_proba(test)
    labels = predict_labels(probabilities, list(model.classes_), config.decision_threshold)
    error = pd.Series(labels != test[brief.target_column].to_numpy(), index=test.index)
{% else %}
    error = (model.predict(test) - test[brief.target_column]).abs()
{% endif %}
    # AGENT:EXTEND error-analysis
    # Add the segments that matter for the decision in project_brief.yaml.
    result = {}
    for name in feature_columns(test, brief):
        values = test[name]
        if pd.api.types.is_numeric_dtype(values) and values.nunique() > 4:
            values = pd.qcut(values, 4, duplicates="drop").astype(str)
        segments = error.groupby(values.fillna("missing").astype(str)).agg(["size", "mean"])
        segments = segments[segments["size"] >= MINIMUM_SEGMENT_ROWS]
        result[name] = [
{% if cookiecutter.task == "classification" %}
            {"segment": str(segment), "rows": int(row["size"]), "error_rate": float(row["mean"])}
{% else %}
            {"segment": str(segment), "rows": int(row["size"]), "mean_error": float(row["mean"])}
{% endif %}
            for segment, row in segments.iterrows()
        ]
    return result
