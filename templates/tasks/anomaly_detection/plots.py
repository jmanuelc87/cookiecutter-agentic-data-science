"""Figures, error analysis and review list for the evaluate step.

Figures and error analysis contain aggregated values only. The review list has row IDs.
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

{% if cookiecutter.data_type != "tabular" %}
from . import samples
{% endif %}
from .brief import Brief
from .evaluation import FittedModel, anomaly_scores
{% if cookiecutter.data_type == "tabular" %}
from .features import feature_columns
{% endif %}

{% include "common/plot_helpers.py" %}


ALERT = "#c2410c"
REVIEW_ROWS = 20


def make_figures(model: FittedModel, test: pd.DataFrame, brief: Brief, folder: Path) -> list[Path]:
{% include "common/plots_start.py" %}
    # AGENT:EXTEND plots
    # Add figures here and return their paths. List new files in the docstrings.
    return [
        _plot_scores(model, test, folder / "score_distribution.png"),
        _plot_differences(feature_differences(model, test), folder / "flagged_differences.png"),
    ]


def _plot_scores(model: FittedModel, test: pd.DataFrame, path: Path) -> Path:
    scores, threshold = anomaly_scores(model.pipeline, test), model.settings["alert_threshold"]
    figure, axes = _new_figure("Scores (test rows)", "Score, higher is more unusual", "Rows")
    axes.hist(scores, bins=40, color=SERIES, edgecolor="#ffffff", linewidth=1)
    axes.axvline(threshold, color=ALERT, linewidth=2, linestyle="--", label="alert threshold")
    axes.legend(frameon=False)
    return _save(figure, path)


def _plot_differences(differences: list[dict[str, Any]], path: Path) -> Path:
    figure, axes = _new_figure("Flagged rows vs others", "Difference in standard deviations", "")
    shown = differences[:10][::-1]
    axes.barh([row["feature"] for row in shown], [row["difference"] for row in shown], color=SERIES)
    axes.axvline(0, color=MUTED, linewidth=1)
    return _save(figure, path)


def feature_differences(model: FittedModel, test: pd.DataFrame) -> list[dict[str, Any]]:
    """Compare the average flagged row with the average of the other rows.

    This describes the flagged rows. It does not explain why they are unusual.

    Args:
        model: Fitted model.
        test: Test data.

    Returns:
        {{ "Features" if cookiecutter.data_type == "tabular" else "Descriptions of the samples" }} and their difference in standard deviations, largest first. Empty if no row, or
        every row, is flagged.
    """
{% if cookiecutter.data_type == "tabular" %}
    preprocessor = model.pipeline.named_steps["preprocess"]
    values = np.asarray(preprocessor.transform(test), dtype=float)
{% else %}
    names = [name for name in samples.NUMBERS if name in test]
    values = test[names].to_numpy(dtype=float)
{% endif %}
    flagged = anomaly_scores(model.pipeline, test) > model.settings["alert_threshold"]
    spread = values.std(axis=0)
    if flagged.all() or not flagged.any():
        return []
{% if cookiecutter.data_type == "tabular" %}
    names = [name.split("__", 1)[1] for name in preprocessor.get_feature_names_out()]
{% endif %}
    difference = values[flagged].mean(axis=0) - values[~flagged].mean(axis=0)
    result = [
        {"feature": name, "difference": float(change / width)}
        for name, change, width in zip(names, difference, spread, strict=True)
        if width > 0
    ]
    return sorted(result, key=lambda row: -abs(row["difference"]))


{% include "common/segments.py" %}


def error_analysis(model: FittedModel, test: pd.DataFrame, brief: Brief) -> dict[str, Any]:
    """Describe the flagged rows, to show what the alerts have in common.

    Numeric features are divided into quartiles. Segments with fewer than
    `MINIMUM_SEGMENT_ROWS` rows are left out.

    Args:
        model: Fitted model.
        test: Test data with features.
        brief: Project brief.

    Returns:
        `alerts` has the number of flagged rows, and how many known anomalies are among them if
        there are labels. `feature_differences` compares flagged rows with the others, and
        `by_segment` has the row count and alert rate of each segment, by feature.
    """
    scores = anomaly_scores(model.pipeline, test)
    flagged = pd.Series(scores > model.settings["alert_threshold"], index=test.index)
    alerts = {"rows": len(test), "flagged": int(flagged.sum())}
    if brief.label_column:
        known = test[brief.label_column] == 1
        alerts |= {
            "known_anomalies": int(known.sum()),
            "flagged_known_anomalies": int((known & flagged).sum()),
        }
    return {
        "alerts": alerts,
        "feature_differences": feature_differences(model, test),
        "by_segment": _segments(flagged, test, brief),
    }


def write_review_list(
    model: FittedModel, test: pd.DataFrame, brief: Brief, destination: Path
) -> None:
    """Write the IDs of the most unusual test rows, for a person to review.

    Args:
        model: Fitted model.
        test: Test data.
        brief: Project brief.
        destination: CSV file in `data/`, because it contains row IDs.
    """
    scores = anomaly_scores(model.pipeline, test)
    rows = test[brief.id_columns].assign(
        score=scores, alert=scores > model.settings["alert_threshold"]
    )
    rows = rows.sort_values("score", ascending=False, kind="stable").head(REVIEW_ROWS)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(destination, index=False)
{% if cookiecutter.data_type != "tabular" %}


{% include "data/media/examples.py" %}
{% endif %}
