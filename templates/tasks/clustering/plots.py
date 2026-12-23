"""Figures, group profiles and error analysis for the evaluate step.

They contain aggregated values only, never data rows.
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
from sklearn.decomposition import PCA
{% if cookiecutter.data_type != "tabular" %}
from sklearn.metrics import pairwise_distances
{% endif %}

{% if cookiecutter.data_type != "tabular" %}
from . import samples
{% endif %}
from .brief import Brief
from .evaluation import FittedModel, assign_groups, transform

{% include "common/plot_helpers.py" %}


GROUPS = ["#257de0", "#c2410c", "#15803d", "#7e22ce", "#a16207", "#be185d", "#0e7490", "#4b5563"]
PROJECTION_BINS = 30


def make_figures(model: FittedModel, test: pd.DataFrame, brief: Brief, folder: Path) -> list[Path]:
{% include "common/plots_start.py" %}
    # AGENT:EXTEND plots
    # Add figures here and return their paths. List new files in the docstrings.
    values = transform(model.pipeline, test)
    groups, _ = assign_groups(model, test)
    return [
        _plot_sizes(model, groups, folder / "group_sizes.png"),
{% if cookiecutter.data_type == "tabular" %}
        _plot_profiles(model, folder / "group_profiles.png"),
{% else %}
        _plot_center_distances(model, folder / "center_distances.png"),
{% endif %}
        _plot_projection(values, groups, folder / "projection.png"),
    ]


def _plot_sizes(model: FittedModel, groups: np.ndarray, path: Path) -> Path:
    numbers = np.arange(1, len(model.settings["centers"]) + 1)
    training = [profile["share"] for profile in model.settings["profiles"]]
    test = [(groups == number).mean() for number in numbers]
    figure, axes = _new_figure("Size of each group", "Group", "Share of rows")
    axes.bar(numbers - 0.2, training, width=0.38, color="#c2c2c2", label="training rows")
    axes.bar(numbers + 0.2, test, width=0.38, color=SERIES, label="test rows")
    axes.set_xticks(numbers)
    axes.legend(frameon=False)
    return _save(figure, path)


{% if cookiecutter.data_type == "tabular" %}
def _plot_profiles(model: FittedModel, path: Path) -> Path:
    preprocessor = model.pipeline.named_steps["preprocess"]
    names = [name.split("__", 1)[1] for name in preprocessor.get_feature_names_out()]
    centers = np.array(model.settings["centers"]).T
    limit = max(float(np.abs(centers).max()), 1.0)
    figure, axes = _new_figure("Average of each group (training rows)", "Group", "")
    axes.grid(visible=False)
    image = axes.imshow(centers, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    axes.set_xticks(range(centers.shape[1]), [str(i + 1) for i in range(centers.shape[1])])
    axes.set_yticks(range(len(names)), names)
    # Categories are 0 or 1; numbers are measured in standard deviations from the mean.
    figure.colorbar(image, ax=axes, label="Scaled value")
    return _save(figure, path)
{% else %}
def _plot_center_distances(model: FittedModel, path: Path) -> Path:
    distances = pairwise_distances(np.array(model.settings["centers"]))
    figure, axes = _new_figure("Distance between group centers", "Group", "Group")
    axes.grid(visible=False)
    image = axes.imshow(distances, cmap="Blues", vmin=0)
    names = [str(i + 1) for i in range(len(distances))]
    axes.set_xticks(range(len(names)), names)
    axes.set_yticks(range(len(names)), names)
    figure.colorbar(image, ax=axes, label="Distance; similar groups are close")
    return _save(figure, path)
{% endif %}


def _plot_projection(values: np.ndarray, groups: np.ndarray, path: Path) -> Path:
    figure, axes = _new_figure(
        "Test rows in two dimensions, only for viewing", "First component", "Second component"
    )
    if min(values.shape) >= 2:
        points = PCA(n_components=2, random_state=0).fit_transform(values)
        edges = [np.histogram_bin_edges(points[:, axis], PROJECTION_BINS) for axis in (0, 1)]
        middle = [(edge[:-1] + edge[1:]) / 2 for edge in edges]
        for number in np.unique(groups):
            chosen = points[groups == number]
            # Each dot stands for all rows in one small area, so no single row is drawn.
            counts, _, _ = np.histogram2d(chosen[:, 0], chosen[:, 1], bins=edges)
            first, second = np.nonzero(counts)
            axes.scatter(
                middle[0][first],
                middle[1][second],
                s=12 + 12 * counts[first, second],
                color=GROUPS[(number - 1) % len(GROUPS)],
                alpha=0.7,
                linewidths=0,
            )
            axes.annotate(
                str(number),
                chosen.mean(axis=0),
                ha="center",
                va="center",
                fontweight="bold",
                bbox={"boxstyle": "circle", "facecolor": "#ffffff", "edgecolor": MUTED},
            )
    return _save(figure, path)


def error_analysis(model: FittedModel, test: pd.DataFrame, brief: Brief) -> dict[str, Any]:
    """Check whether the groups also describe the test rows.

    Args:
        model: Fitted model.
        test: Test data with features.
        brief: Project brief.

    Returns:
        `by_group` has the share of training and test rows in each group, and the average distance
        of the test rows to the group center. Different shares or a large distance mean that the
        group does not describe new rows well.
    """
    # AGENT:EXTEND error-analysis
    # Add other checks that matter for the purpose in the brief here.
    groups, distances = assign_groups(model, test)
    result = []
    for profile in model.settings["profiles"]:
        chosen = groups == profile["group"]
        result.append(
            {
                "group": profile["group"],
                "training_share": profile["share"],
                "test_rows": int(chosen.sum()),
                "test_share": float(chosen.mean()),
                "mean_distance": float(distances[chosen].mean()) if chosen.any() else None,
            }
        )
{% if cookiecutter.data_type == "tabular" %}
    return {"features": brief.features, "by_group": result}
{% else %}
    return {"by_group": result}
{% endif %}


def write_group_profiles(model: FittedModel, destination: Path) -> Path:
    """Write the size and the typical values of every group.

    Args:
        model: Fitted model.
        destination: Markdown file.

    Returns:
        The file that was written.
    """

    def text(value: Any) -> str:
        if value is None:
            return "too few rows"
        return f"{value:.3g}" if isinstance(value, float) else str(value)

    profiles = model.settings["profiles"]
    lines = [
        "# Group profiles",
        "",
        "Average of numbers and most common category in the training rows. Group numbers are not",
        "comparable between model versions.",
        "",
        f"| {' | '.join(profiles[0])} |",
        f"|{'---|' * len(profiles[0])}",
        *(f"| {' | '.join(text(value) for value in row.values())} |" for row in profiles),
    ]
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination
{% if cookiecutter.data_type != "tabular" %}


{% include "data/media/examples.py" %}
{% endif %}
