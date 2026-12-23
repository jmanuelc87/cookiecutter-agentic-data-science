"""Splits, leakage checks, groups, metrics, baseline and the evaluate step.

PROTECTED: do not change this file without explicit approval from the project owner.
"""

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
{% if cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" %}
from sklearn.cluster import KMeans
{% endif %}
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    pairwise_distances,
    silhouette_score,
)
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    TimeSeriesSplit,
    train_test_split,
)
from sklearn.pipeline import Pipeline

{% if cookiecutter.data_type != "tabular" %}
from . import samples
{% endif %}
from .brief import Brief, load_brief
from .config import (
    EvaluationConfig,
    Paths,
    load_evaluation_config,
    load_training_config,
    read_json,
    setup_logging,
    write_json,
)

logger = logging.getLogger(__name__)

TASK = "clustering"
MINIMUM_PROFILE_ROWS = 5

{% include "common/evaluation_rules.py" %}


METRICS = {
    "silhouette": Metric(
        True,
        "How much closer rows are to their own group than to the next one: 1 is best, 0 means "
        "that groups overlap.",
    ),
    "davies_bouldin": Metric(
        False, "How wide the groups are compared with the distance between them; 0 is best."
    ),
    "stability": Metric(
        True,
        "Agreement between groups formed again from resampled training rows (adjusted Rand "
        "index): 1 is the same groups, 0 is chance.",
    ),
    "smallest_group": Metric(True, "Share of the rows that belong to the smallest group."),
}


{% include "common/row_splits.py" %}


def transform(pipeline: Pipeline, frame: pd.DataFrame) -> np.ndarray:
    """Apply every step before the model.

    Args:
        pipeline: Fitted pipeline.
        frame: Data with features.

    Returns:
        The values that the model compares.
    """
    return np.asarray(pipeline[:-1].transform(frame), dtype=float)


def nearest_center(values: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find the closest group center of each row.

    Args:
        values: Result of `transform`.
        centers: One row per group.

    Returns:
        Position of the center, and the distance to it.
    """
    distances = pairwise_distances(values, centers)
    return distances.argmin(axis=1), distances.min(axis=1)


def group_centers(estimator: Any, values: np.ndarray) -> np.ndarray:
    """Compute the centers of the groups that a fitted model found.

    Args:
        estimator: Fitted model.
        values: The rows it was fitted on.

    Returns:
        One center per group, from the group with most rows to the one with fewest.
    """
    labels = estimator.predict(values) if hasattr(estimator, "predict") else estimator.labels_
    # Some models mark rows that fit no group with -1.
    names, sizes = np.unique(labels[labels >= 0], return_counts=True)
    if not len(names):
        raise ValueError("the model found no groups")
    order = np.argsort(-sizes, kind="stable")
    return np.array([values[labels == name].mean(axis=0) for name in names[order]])


def assign_groups(model: FittedModel, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Assign rows to the nearest group center.

    Args:
        model: Fitted model.
        frame: Data with features.

    Returns:
        Group of each row and the distance to its center. Group 1 is the largest group in the
        training data. Numbers of different model versions cannot be compared.
    """
    centers = np.array(model.settings["centers"])
    position, distance = nearest_center(transform(model.pipeline, frame), centers)
    return position + 1, distance


def group_stability(
    estimator: Any, values: np.ndarray, centers: np.ndarray, config: EvaluationConfig
) -> float:
    """Form the groups again from resampled rows and compare them.

    Args:
        estimator: Fitted model.
        values: Training rows after `transform`.
        centers: Group centers of the fitted model.
        config: Evaluation settings.

    Returns:
        Average adjusted Rand index over all resamples.
    """
    expected, _ = nearest_center(values, centers)
    rng = np.random.default_rng(config.split_seed)
    scores = []
    for _ in range(config.stability_runs):
        sample = values[rng.integers(0, len(values), len(values))]
        other = clone(estimator).fit(sample)
        groups, _ = nearest_center(values, group_centers(other, sample))
        scores.append(adjusted_rand_score(expected, groups))
    return float(np.mean(scores))


def group_profiles(
    frame: pd.DataFrame, groups: np.ndarray, features: list[str]
) -> list[dict[str, Any]]:
    """Describe the typical row of each group in the original units.

    Args:
        frame: Training rows.
        groups: Group of each row.
        features: Features to describe.

    Returns:
        Size of each group, the mean of numeric features and the most common value of the others.
        Values of groups with fewer than `MINIMUM_PROFILE_ROWS` rows are left out.
    """
    profiles = []
    for group in np.unique(groups):
        rows = frame.loc[groups == group, features]
        profile: dict[str, Any] = {
            "group": int(group),
            "rows": len(rows),
            "share": len(rows) / len(frame),
        }
        for name in features:
            present = rows[name].dropna()
            if len(present) < MINIMUM_PROFILE_ROWS:
                profile[name] = None
            elif pd.api.types.is_numeric_dtype(present):
                profile[name] = float(present.mean())
            else:
                profile[name] = str(present.mode().iloc[0])
        profiles.append(profile)
    return profiles


def finish_model(
    fit: Fit, frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> FittedModel:
    """Fit the model, then order and describe its groups, all on training rows only.

    Args:
        fit: Fits preprocessing and model on the rows it receives.
        frame: Training rows.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
        The fitted model with the settings `centers`, `stability` and `profiles`.
    """
    pipeline = fit(frame)
    values = transform(pipeline, frame)
    estimator = pipeline.named_steps["model"]
    centers = group_centers(estimator, values)
    # Moving rows to the nearest center can change the order, so sort by the final sizes.
    position, _ = nearest_center(values, centers)
    sizes = np.bincount(position, minlength=len(centers))
    centers = centers[np.argsort(-sizes, kind="stable")]
    position, _ = nearest_center(values, centers)
    return FittedModel(
        pipeline,
        {
            "centers": centers.tolist(),
            "stability": group_stability(estimator, values, centers, config),
{% if cookiecutter.data_type == "tabular" %}
            "profiles": group_profiles(frame, position + 1, brief.features),
{% else %}
            "profiles": group_profiles(frame, position + 1, samples.description_columns(frame)),
{% endif %}
        },
    )


def compute_metrics(values: np.ndarray, groups: np.ndarray, config: EvaluationConfig) -> Scores:
    """Measure how well separated the groups are.

    Args:
        values: Rows after `transform`.
        groups: Group of each row.
        config: Evaluation settings.

    Returns:
        Metric names and values. The first two are None if there are fewer than two groups, or as
        many groups as rows. The silhouette score uses a sample if there are many rows.
    """
    _, sizes = np.unique(groups, return_counts=True)
    scores: Scores = {
        "silhouette": None,
        "davies_bouldin": None,
        "smallest_group": float(sizes.min() / len(groups)),
    }
    if 2 <= len(sizes) < len(groups):
        scores["davies_bouldin"] = float(davies_bouldin_score(values, groups))
    if len(groups) > config.silhouette_rows:
        rng = np.random.default_rng(config.split_seed)
        sample = rng.choice(len(groups), config.silhouette_rows, replace=False)
        values, groups = values[sample], groups[sample]
    if 2 <= len(np.unique(groups)) < len(groups):
        scores["silhouette"] = float(silhouette_score(values, groups))
    return scores


def score_model(
    model: FittedModel, frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> Scores:
    """Evaluate the groups on rows that did not form them.

    Args:
        model: Fitted model.
        frame: Data with features.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
        Metric names and values. All are None if a group of the training data is smaller than the
        brief allows, so such a model is never chosen. The baseline is scored in any case.
    """
    groups, _ = assign_groups(model, frame)
    scores = compute_metrics(transform(model.pipeline, frame), groups, config)
    scores["stability"] = model.settings["stability"]
    smallest = min(profile["share"] for profile in model.settings["profiles"])
    if smallest < brief.minimum_group_size and "shuffle" not in model.pipeline.named_steps:
        return dict.fromkeys(scores)
    return scores


class ColumnShuffler(TransformerMixin, BaseEstimator):
    """Shuffle every column separately, which destroys groups but keeps each column's values."""

    def __init__(self, seed: int = 0) -> None:
        """Store the settings, as scikit-learn requires.

        Args:
            seed: Random seed.
        """
        self.seed = seed

    def fit(self, X: {{ "pd.DataFrame" if cookiecutter.data_type == "tabular" else "np.ndarray" }}, y: Any = None) -> Self:  # noqa: N803
        """Do nothing except to remember the number of columns.

        Args:
            X: Features.
            y: Not used.

        Returns:
            The fitted transformer.
        """
        self.n_features_in_ = X.shape[1]
        return self

{% if cookiecutter.data_type == "tabular" %}
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        """Shuffle the given rows. The same rows always give the same result.

        Args:
            X: Features.

        Returns:
            Data with the same columns and index.
        """
        rng = np.random.default_rng(self.seed)
        return pd.DataFrame(
            {name: X[name].to_numpy()[rng.permutation(len(X))] for name in X}, index=X.index
        )
{% else %}
    def transform(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        """Shuffle the given rows. The same rows always give the same result.

        Args:
            X: Features.

        Returns:
            Values of the same shape.
        """
        rng = np.random.default_rng(self.seed)
        return np.column_stack([column[rng.permutation(len(X))] for column in np.asarray(X).T])
{% endif %}


def baseline_estimators(selected: Any, brief: Brief) -> dict[str, Any]:
    """Create the baseline: the same model on data without groups.

    Args:
        selected: The model it is compared with.
        brief: Project brief.

    Returns:
        Unfitted baseline by name.
    """
{% if cookiecutter.data_type == "tabular" or cookiecutter.framework == "sklearn" %}
    steps = [("shuffle", ColumnShuffler()), ("model", clone(selected))]
    return {"baseline_shuffled": Pipeline(steps)}
{% else %}
    steps = selected.steps if isinstance(selected, Pipeline) else [("model", selected)]
    *before, (_, groups) = [(name, clone(step)) for name, step in steps]
    simple = [
        ("features", samples.simple_features(reduced=True)),
        ("model", KMeans(groups.n_clusters, n_init=10, random_state=0)),
    ]
    return {
        "baseline_shuffled": Pipeline([*before, ("shuffle", ColumnShuffler()), ("model", groups)]),
        "baseline_simple": Pipeline(simple),
    }
{% endif %}


def evidence_of_groups(metrics: dict[str, Scores], config: EvaluationConfig) -> str:
    """Judge whether the data has groups at all.

    A clustering model always returns groups, also for data that has none.

    Args:
        metrics: Test metrics of the model and the baseline.
        config: Evaluation settings.

    Returns:
        `clear` if the silhouette score is clearly better than on shuffled data, else `little`.
    """
    score = metrics["model"]["silhouette"]
    baseline = metrics["baseline_shuffled"]["silhouette"] or 0.0
    if score is None or score - baseline < config.minimum_silhouette_gain:
        return "little"
    return "clear"


{% include "common/comparison.py" %}


{% include "common/cross_validation.py" %}


{% include "common/evaluation_run.py" %}
