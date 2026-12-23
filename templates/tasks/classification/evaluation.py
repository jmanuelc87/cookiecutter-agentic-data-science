"""Splits, leakage checks, metrics, baselines and the evaluate step.

PROTECTED: do not change this file without explicit approval from the project owner.
"""

import logging
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
{% if cookiecutter.framework == "pytorch" %}
from sklearn.linear_model import LogisticRegression
{% endif %}
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    roc_auc_score,
)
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

TASK = "classification"

{% include "common/evaluation_rules.py" %}


METRICS = {
    "roc_auc": Metric(True, "Chance that a random positive row is ranked above a negative one."),
    "average_precision": Metric(True, "Area under the precision-recall curve (PR AUC)."),
    "f1": Metric(True, "Balance between precision and recall at the decision threshold."),
    "accuracy": Metric(True, "Share of rows with the right class."),
    "balanced_accuracy": Metric(True, "Mean share of rows found in each class."),
    "log_loss": Metric(False, "Error of the probabilities; confident mistakes cost most."),
    "mean_cost": Metric(False, "Average cost of errors per row, with the costs in the brief."),
}


{% include "common/row_splits.py" %}


def check_class_sizes(part: pd.Series, target: pd.Series, minimum: int, where: str) -> None:
    """Fail if a class has too few rows to be split or scored.

    Args:
        part: Target values of the part to check.
        target: Target values of the complete dataset, which define the classes.
        minimum: Rows that every class needs.
        where: Name of the part, for the error message.
    """
    counts = part.value_counts().reindex(target.unique(), fill_value=0)
    small = {str(label): int(count) for label, count in counts.items() if count < minimum}
    if small:
        raise ValueError(
            f"these classes have too few rows in {where}: {small}; each needs at least {minimum}. "
            "Collect more rows, merge classes or use another split"
        )


def predict_labels(
    probabilities: np.ndarray, classes: Sequence[Any], threshold: float | None
) -> np.ndarray:
    """Turn class probabilities into labels.

    Args:
        probabilities: One column per class.
        classes: Class labels in column order. With two classes, the positive class is last.
        threshold: Probability from which the positive class is chosen, or None with more than two
            classes, where the most likely class is chosen.

    Returns:
        One label per row.
    """
    labels = np.asarray(classes)
    if threshold is None:
        return np.asarray(labels[probabilities.argmax(axis=1)])
    return np.asarray(labels[(probabilities[:, 1] >= threshold).astype(int)])


def choose_threshold(
    is_positive: np.ndarray, probabilities: np.ndarray, error_costs: dict[str, float]
) -> float:
    """Find the decision threshold with the lowest total cost of errors.

    Args:
        is_positive: Whether each row belongs to the positive class.
        probabilities: Probability of the positive class for rows that the model was not fitted on.
        error_costs: Cost of a `false_positive` and of a `false_negative`.

    Returns:
        A threshold halfway between two neighboring probabilities.
    """
    order = np.argsort(-probabilities, kind="stable")
    ranked, positive = probabilities[order], is_positive[order].astype(bool)
    # Entry i is the cost of choosing the positive class for the first i rows.
    false_positives = np.concatenate([[0], np.cumsum(~positive)])
    false_negatives = positive.sum() - np.concatenate([[0], np.cumsum(positive)])
    costs = (
        error_costs["false_positive"] * false_positives
        + error_costs["false_negative"] * false_negatives
    )
    limits = np.concatenate([[1.0], ranked, [0.0]])
    # Rows with the same probability cannot be separated.
    possible = np.flatnonzero(limits[:-1] > limits[1:])
    best = possible[costs[possible].argmin()]
    return float((limits[best] + limits[best + 1]) / 2)


def mean_cost(
    target: np.ndarray, labels: np.ndarray, classes: Sequence[Any], error_costs: dict[str, float]
) -> float:
    """Compute the average cost of errors per row, with the costs of the project brief.

    Args:
        target: True labels.
        labels: Predicted labels.
        classes: Class labels. With two classes, the positive class is last.
        error_costs: Entry `error_costs` of the brief.

    Returns:
        Cost per row.
    """
    if len(classes) == 2:
        cost_by_class = {
            classes[0]: error_costs["false_positive"],
            classes[1]: error_costs["false_negative"],
        }
    else:
        cost_by_class = {label: error_costs[str(label)] for label in classes}
    costs = np.array([cost_by_class[label] for label in target], dtype=float)
    return float((costs * (labels != target)).mean())


def compute_metrics(
    target: pd.Series,
    probabilities: np.ndarray,
    classes: Sequence[Any],
    threshold: float | None,
    error_costs: dict[str, float],
) -> Scores:
    """Compute every supported metric.

    With two classes, `roc_auc`, `average_precision` and `f1` describe the positive class. With
    more, they are averages over the classes.

    Args:
        target: True labels.
        probabilities: One column per class.
        classes: Class labels in column order. With two classes, the positive class is last.
        threshold: Decision threshold, or None with more than two classes.
        error_costs: Entry `error_costs` of the brief.

    Returns:
        Metric names and values. Ranking metrics are None if the rows have only one class.
    """
    truth = target.to_numpy()
    labels = predict_labels(probabilities, classes, threshold)
    scored = [1] if len(classes) == 2 else range(len(classes))

    def ranking(metric: Callable[..., float]) -> float | None:
        values = [
            metric(truth == classes[i], probabilities[:, i])
            for i in scored
            if 0 < (truth == classes[i]).sum() < len(truth)
        ]
        return float(np.mean(values)) if values else None

    f1 = [f1_score(truth == classes[i], labels == classes[i], zero_division=0) for i in scored]
    return {
        "roc_auc": ranking(roc_auc_score),
        "average_precision": ranking(average_precision_score),
        "f1": float(np.mean(f1)),
        "accuracy": float(accuracy_score(truth, labels)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, labels)),
        "log_loss": float(
            log_loss(
                [list(classes).index(label) for label in truth],
                probabilities,
                labels=range(len(classes)),
            )
        ),
        "mean_cost": mean_cost(truth, labels, classes, error_costs),
    }


def class_probabilities(model: FittedModel, frame: pd.DataFrame) -> tuple[np.ndarray, list[Any]]:
    """Predict the probability of every class.

    Args:
        model: Fitted model.
        frame: Data with features.

    Returns:
        One probability column per class, and the classes in the same order. With two classes, the
        positive class is last. Classes missing from the training rows have probability 0.
    """
    classes = model.settings["classes"]
    known = model.pipeline.classes_.tolist()
    predicted = model.pipeline.predict_proba(frame)
    probabilities = np.zeros((len(frame), len(classes)))
    for position, label in enumerate(known):
        probabilities[:, classes.index(label)] = predicted[:, position]
    return probabilities, classes


def _ordered_classes(pipeline: Pipeline, brief: Brief) -> list[Any]:
    if brief.classes is not None:
        return list(brief.classes)
    known = pipeline.classes_.tolist()
    if len(known) != 2:
        raise ValueError("a training part has only one class; use fewer folds or another split")
    return sorted(known, key=lambda label: label == brief.positive_class)


def _fit_folds(
    fit: Fit, frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> tuple[list[tuple[FittedModel, pd.DataFrame]], float | None]:
    """Fit one model per fold and choose one threshold from their validation rows together."""
    fitted, positive, probabilities = [], [], []
    for train, validation in fold_frames(frame, brief, config):
        pipeline = fit(train)
        model = FittedModel(pipeline, {"classes": _ordered_classes(pipeline, brief)})
        fitted.append((model, validation))
        if brief.classes is None:
            probabilities.append(class_probabilities(model, validation)[0][:, 1])
            positive.append((validation[brief.target_column] == brief.positive_class).to_numpy())
    if brief.classes is not None:
        return fitted, None
    threshold = choose_threshold(
        np.concatenate(positive), np.concatenate(probabilities), brief.error_costs
    )
    return fitted, threshold


def finish_model(
    fit: Fit, frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> FittedModel:
    """Fit the pipeline on all training rows and choose the decision threshold.

    The threshold comes from cross-validation on the training rows, never from the test set.

    Args:
        fit: Fits preprocessing and model on the rows it receives.
        frame: Training rows.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
        The fitted model, with the settings `classes` and `decision_threshold`. The threshold is
        None with more than two classes.
    """
    _, threshold = _fit_folds(fit, frame, brief, config)
    pipeline = fit(frame)
    return FittedModel(
        pipeline,
        {"classes": _ordered_classes(pipeline, brief), "decision_threshold": threshold},
    )


def score_model(
    model: FittedModel, frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> Scores:
    """Score a fitted model on labeled data.

    Args:
        model: Fitted model.
        frame: Data with features and target.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
        Metric names and values.
    """
    probabilities, classes = class_probabilities(model, frame)
    return compute_metrics(
        frame[brief.target_column],
        probabilities,
        classes,
        model.settings["decision_threshold"],
        brief.error_costs,
    )


def baseline_estimators(selected: Any, brief: Brief) -> dict[str, Any]:
    """Create the simple models that every result is compared with.

    The dummy model always predicts the class frequencies of its training rows.

    Args:
        selected: The model they are compared with.
        brief: Project brief.

    Returns:
        Unfitted estimators by name.
    """
{% if cookiecutter.framework == "sklearn" %}
    return {"baseline_dummy": DummyClassifier(strategy="prior")}
{% elif cookiecutter.data_type == "tabular" %}
    return {
        "baseline_dummy": DummyClassifier(strategy="prior"),
        "baseline_linear": LogisticRegression(max_iter=1000),
    }
{% else %}
    simple = samples.simple_features(reduced=False)
    return {
        "baseline_dummy": DummyClassifier(strategy="prior"),
        "baseline_simple": Pipeline(
            [("features", simple), ("model", LogisticRegression(max_iter=1000))]
        ),
    }
{% endif %}


{% include "common/comparison.py" %}


def cross_validate(
    fit: Fit, frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> dict[str, Scores]:
    """Cross-validate on training data, fitting everything inside each fold.

    With two classes, all folds share one decision threshold, chosen from their validation rows.
    Metrics that depend on it are therefore slightly optimistic; the test set corrects this.

    Args:
        fit: Fits preprocessing and model on the rows it receives.
        frame: Training data.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
        Mean and standard deviation of every metric.
    """
    fitted, threshold = _fit_folds(fit, frame, brief, config)
    return summarize(
        [
            score_model(
                FittedModel(model.pipeline, {**model.settings, "decision_threshold": threshold}),
                validation,
                brief,
                config,
            )
            for model, validation in fitted
        ]
    )


{% include "common/evaluation_run.py" %}
