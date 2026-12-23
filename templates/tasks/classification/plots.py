"""Figures and error analysis for the evaluate step.

Outputs contain aggregated values only, never single data rows.
"""

{% if cookiecutter.data_type != "tabular" %}
import shutil
{% endif %}
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
)

{% if cookiecutter.data_type != "tabular" %}
from . import samples
{% endif %}
from .brief import Brief
from .evaluation import FittedModel, class_probabilities, predict_labels
{% if cookiecutter.data_type == "tabular" %}
from .features import feature_columns
{% endif %}

{% include "common/plot_helpers.py" %}


def make_figures(model: FittedModel, test: pd.DataFrame, brief: Brief, folder: Path) -> list[Path]:
{% include "common/plots_start.py" %}
    target = test[brief.target_column]
    probabilities, classes = class_probabilities(model, test)
    labels = predict_labels(probabilities, classes, model.settings["decision_threshold"])
    # With two classes, the curves show only the positive class.
    curves = {
        str(classes[i]): (target == classes[i], probabilities[:, i])
        for i in ([1] if len(classes) == 2 else range(len(classes)))
    }
    # AGENT:EXTEND plots
    # Add figures here and return their paths. List new files in the docstrings.
    return [
        _plot_confusion(target, labels, classes, folder / "confusion_matrix.png"),
        _plot_precision_recall(curves, folder / "precision_recall.png"),
        _plot_calibration(curves, folder / "calibration.png"),
    ]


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


Curves = dict[str, tuple[pd.Series, np.ndarray]]


def _plot_precision_recall(curves: Curves, path: Path) -> Path:
    figure, axes = _new_figure("Precision and recall (test rows)", "Recall", "Precision")
    for label, (is_class, scores) in curves.items():
        precision, recall, _ = precision_recall_curve(is_class, scores)
        [line] = axes.step(recall, precision, where="post", linewidth=2, label=f"class {label}")
        axes.axhline(is_class.mean(), color=line.get_color(), linewidth=1, linestyle="--")
    axes.plot([], [], color=MUTED, linewidth=1, linestyle="--", label="random guess")
    axes.set_ylim(0, 1.05)
    axes.legend(frameon=False)
    return _save(figure, path)


def _plot_calibration(curves: Curves, path: Path) -> Path:
    figure, axes = _new_figure(
        "Calibration (test rows)", "Mean predicted probability", "Share that is in the class"
    )
    axes.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--", label="perfect")
    for label, (is_class, scores) in curves.items():
        actual, predicted = calibration_curve(is_class, scores, n_bins=5, strategy="quantile")
        axes.plot(predicted, actual, marker="o", linewidth=2, label=f"class {label}")
    axes.set_aspect("equal")
    axes.legend(frameon=False)
    return _save(figure, path)


{% include "common/segments.py" %}


def error_analysis(model: FittedModel, test: pd.DataFrame, brief: Brief) -> dict[str, Any]:
    """Measure results by class and errors by segment, to show where the model is weak.

    Numeric features are divided into quartiles. Segments with fewer than
    `MINIMUM_SEGMENT_ROWS` rows are left out.

    Args:
        model: Fitted model.
        test: Test data with features and target.
        brief: Project brief.

    Returns:
        `by_class` has the precision, recall and F1 of each class, and `by_segment` the row count
        and error rate of each segment, by feature.
    """
    target = test[brief.target_column]
    probabilities, classes = class_probabilities(model, test)
    labels = predict_labels(probabilities, classes, model.settings["decision_threshold"])
    results = precision_recall_fscore_support(
        target, labels, labels=classes, average=None, zero_division=0
    )
    by_class = [
        {
            "class": label,
            "rows": int(rows),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }
        for label, precision, recall, f1, rows in zip(classes, *results, strict=True)
    ]
    error = pd.Series(labels != target.to_numpy(), index=test.index)
    return {"by_class": by_class, "by_segment": _segments(error, test, brief)}
{% if cookiecutter.data_type != "tabular" %}


{% include "data/media/examples.py" %}
{% endif %}
