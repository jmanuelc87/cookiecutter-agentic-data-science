"""Splits, leakage checks, scores, thresholds, metrics, baselines and the evaluate step.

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
from sklearn.base import BaseEstimator, clone
{% if cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" %}
from sklearn.ensemble import IsolationForest
{% endif %}
from sklearn.metrics import average_precision_score
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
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

TASK = "anomaly_detection"

{% include "common/evaluation_rules.py" %}


METRICS = {
    "average_precision": Metric(
        True,
        "Area under the precision-recall curve (PR AUC). Random scores reach the share of anomalies.",
    ),
    "precision_at_budget": Metric(
        True, "Share of known anomalies among the highest scores that fit the alert budget."
    ),
    "recall_at_budget": Metric(
        True, "Share of all known anomalies among the highest scores that fit the alert budget."
    ),
    "alert_rate": Metric(
        False, "Share of rows above the saved threshold. It should be close to the alert budget."
    ),
    "seed_stability": Metric(
        True, "Rank correlation of the scores when only the random seed of the detector changes."
    ),
    "resample_stability": Metric(
        True, "Rank correlation of the scores when the detector is fitted on resampled rows."
    ),
}


def split_labels(frame: pd.DataFrame, brief: Brief) -> pd.Series:
    """Get the values that are spread evenly over the parts of a split.

    Args:
        frame: Data, with labels if there are any.
        brief: Project brief.

    Returns:
        The labels, or the same value for every row if there are none.
    """
    if brief.label_column:
        return frame[brief.label_column]
    return pd.Series(0, index=frame.index)


def check_training_labels(train: pd.DataFrame, brief: Brief) -> None:
    """Fail if the training data has known anomalies although the brief rules them out.

    Args:
        train: Training rows.
        brief: Project brief.
    """
    if brief.training_may_contain_anomalies or not brief.label_column:
        return
    if known := int(train[brief.label_column].sum()):
        raise ValueError(
            f"the training data has {known} known anomalies, but project_brief.yaml sets "
            "training_may_contain_anomalies to false"
        )


{% include "common/row_splits.py" %}


def anomaly_scores(pipeline: Pipeline, frame: pd.DataFrame) -> np.ndarray:
    """Score rows. Higher always means more unusual.

    `score_samples` of scikit-learn detectors has the opposite direction. This is the only place
    that turns it around, so every detector must follow the scikit-learn direction.

    Args:
        pipeline: Fitted preprocessing and detector.
        frame: Data with features.

    Returns:
        One score per row.
    """
    return -np.asarray(pipeline.score_samples(frame), dtype=float)


def choose_threshold(scores: np.ndarray, alert_budget: float) -> float:
    """Find the score above which a row causes an alert.

    Args:
        scores: Scores of {{ "the" if cookiecutter.data_type == "tabular" else "held-out" }} training rows.
        alert_budget: Largest share of rows that may cause an alert.

    Returns:
        The threshold. At most the budgeted share of the given scores is above it.
    """
    return float(np.quantile(scores, 1 - alert_budget))


def results_at_budget(
    is_anomaly: np.ndarray, scores: np.ndarray, alert_budget: float
) -> tuple[float, float | None]:
    """Compute precision and recall if people check the highest scores within the budget.

    Args:
        is_anomaly: Known labels.
        scores: Anomaly scores.
        alert_budget: Share of rows that people can check.

    Returns:
        Precision, and recall or None if there is no known anomaly. If equal scores cross the
        limit of the budget, the result is the average over all ways to choose among them.
    """
    checked = max(1, int(alert_budget * len(scores)))
    limit = np.sort(scores)[-checked]
    above, tied = scores > limit, scores == limit
    found = is_anomaly[above].sum() + is_anomaly[tied].mean() * (checked - above.sum())
    known = is_anomaly.sum()
    return float(found / checked), float(found / known) if known else None


def rank_correlation(first: np.ndarray, second: np.ndarray) -> float | None:
    """Compare the order of two sets of scores for the same rows.

    Args:
        first: Scores of one detector.
        second: Scores of another detector.

    Returns:
        1 for the same order, 0 for unrelated orders, None if all scores of a detector are equal.
    """
    if np.ptp(first) == 0 or np.ptp(second) == 0:
        return None
    return float(pd.Series(first).corr(pd.Series(second), method="spearman"))


def score_stability(
    pipeline: Pipeline, frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> Scores:
    """Fit the detector again with other seeds and other rows, and compare the scores.

    Stable scores are not proof that the anomalies are real.

    Args:
        pipeline: Fitted preprocessing and detector.
        frame: Training rows.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
        Average rank correlation with the scores of the given pipeline.
    """
    from .modeling.model import fit_estimator, reseed

    detector = pipeline.named_steps["model"]
    scores = anomaly_scores(pipeline, frame)
    rng = np.random.default_rng(config.split_seed)

    def compare(seed: int, rows: pd.DataFrame) -> float | None:
        other = fit_estimator(reseed(clone(detector), seed), rows, brief)
        return rank_correlation(scores, anomaly_scores(other, frame))

    runs = [
        {
            "seed_stability": compare(run + 1, frame),
            "resample_stability": compare(
                run + 1, frame.iloc[np.sort(rng.integers(0, len(frame), len(frame)))]
            ),
        }
        for run in range(config.stability_runs)
    ]
    return {name: result["mean"] for name, result in summarize(runs).items()}


{% if cookiecutter.data_type != "tabular" %}
def held_out_scores(
    fit: Fit, frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> np.ndarray:
    """Score training rows with a detector that has not seen them.

    A detector knows its own training samples, so their scores are too low for a threshold.

    Args:
        fit: Fits preprocessing and detector on the rows it receives.
        frame: Training rows. Labels are not used, not even to divide the rows.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
        Scores of the validation split.
    """
    fit_rows, held_out = holdout_indices(
        brief.split.strategy,
        pd.Series(0, index=range(len(frame))),
        split_values(frame, brief),
        test_size=config.validation_size,
        seed=config.split_seed,
    )
    return anomaly_scores(fit(frame.iloc[fit_rows]), frame.iloc[held_out])


{% endif %}
def finish_model(
    fit: Fit, frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> FittedModel:
    """Fit the detector and set the alert threshold, both on training rows only.

    Args:
        fit: Fits preprocessing and detector on the rows it receives.
        frame: Training rows. Labels are not used.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
        The fitted model with the setting `alert_threshold`. Without labels, the settings also have
        the stability of the scores.
    """
    pipeline = fit(frame)
{% if cookiecutter.data_type == "tabular" %}
    threshold = choose_threshold(anomaly_scores(pipeline, frame), brief.alert_budget)
{% else %}
    threshold = choose_threshold(held_out_scores(fit, frame, brief, config), brief.alert_budget)
{% endif %}
    settings: dict[str, Any] = {"alert_threshold": threshold}
    if not brief.label_column:
        settings |= score_stability(pipeline, frame, brief, config)
    return FittedModel(pipeline, settings)


def compute_metrics(
    is_anomaly: np.ndarray, scores: np.ndarray, threshold: float, alert_budget: float
) -> Scores:
    """Compute the metrics that need labels.

    Args:
        is_anomaly: Known labels: 1 for anomalies, otherwise 0.
        scores: Anomaly scores.
        threshold: Saved alert threshold.
        alert_budget: Share of rows that people can check.

    Returns:
        Metric names and values. They are None if the rows have no known anomaly.
    """
    precision, recall = results_at_budget(is_anomaly, scores, alert_budget)
    known = is_anomaly.sum() > 0
    return {
        "average_precision": float(average_precision_score(is_anomaly, scores)) if known else None,
        "precision_at_budget": precision if known else None,
        "recall_at_budget": recall,
        "alert_rate": float((scores > threshold).mean()),
    }


def score_model(
    model: FittedModel, frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> Scores:
    """Evaluate a fitted model.

    Args:
        model: Fitted model.
        frame: Data with features, and labels if there are any.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
        Metric names and values. Without labels, only the alert rate and the stability of the
        scores are known, because nothing shows which alerts are right.
    """
    scores = anomaly_scores(model.pipeline, frame)
    threshold = model.settings["alert_threshold"]
    if brief.label_column:
        labels = frame[brief.label_column].to_numpy()
        return compute_metrics(labels, scores, threshold, brief.alert_budget)
    return {
        "alert_rate": float((scores > threshold).mean()),
        "seed_stability": model.settings["seed_stability"],
        "resample_stability": model.settings["resample_stability"],
    }


class RobustZScore(BaseEstimator):
    """Score a row by its most extreme feature, compared with the median of that feature."""

    def fit(self, X: Any, y: Any = None) -> Self:  # noqa: N803
        """Learn the median and the spread of each feature.

        Args:
            X: Preprocessed training features.
            y: Not used.

        Returns:
            The fitted detector.
        """
        values = np.asarray(X, dtype=float)
        self.center_ = np.median(values, axis=0)
        # For normally distributed values, this equals the standard deviation.
        self.scale_ = 1.4826 * np.median(np.abs(values - self.center_), axis=0)
        return self

    def score_samples(self, X: Any) -> np.ndarray:  # noqa: N803
        """Score rows in the scikit-learn direction: lower means more unusual.

        Args:
            X: Preprocessed features. Features without spread in training are left out.

        Returns:
            One score per row.
        """
        used = self.scale_ > 0
        distance = np.abs(np.asarray(X, dtype=float) - self.center_)[:, used] / self.scale_[used]
        return -distance.max(axis=1, initial=0)


class ConstantScore(BaseEstimator):
    """Give every row the same score, which is as good as random scoring."""

    def fit(self, X: Any, y: Any = None) -> Self:  # noqa: N803
        """Do nothing, because there is nothing to learn.

        Args:
            X: Preprocessed training features.
            y: Not used.

        Returns:
            The fitted detector.
        """
        self.n_features_in_ = X.shape[1]
        return self

    def score_samples(self, X: Any) -> np.ndarray:  # noqa: N803
        """Return zeros.

        Args:
            X: Preprocessed features.

        Returns:
            One score per row.
        """
        return np.zeros(len(X))


def baseline_estimators(selected: Any, brief: Brief) -> dict[str, Any]:
    """Create the simple detectors that every result is compared with.

    With labels, the random baseline shows the share of known anomalies as its average precision.

    Args:
        selected: The model they are compared with.
        brief: Project brief.

    Returns:
        Unfitted detectors by name.
    """
{% if cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" %}

    def with_simple_features(detector: Any) -> Pipeline:
        return Pipeline([("features", samples.simple_features(reduced=True)), ("model", detector)])

    baselines: dict[str, Any] = {
        "baseline_z_score": with_simple_features(RobustZScore()),
        "baseline_simple": with_simple_features(IsolationForest(random_state=0)),
    }
{% else %}
    baselines: dict[str, Any] = {"baseline_z_score": RobustZScore()}
{% endif %}
    if brief.label_column:
        baselines["baseline_random"] = ConstantScore()
    return baselines


{% include "common/comparison.py" %}


{% include "common/cross_validation.py" %}


{% include "common/evaluation_run.py" %}
