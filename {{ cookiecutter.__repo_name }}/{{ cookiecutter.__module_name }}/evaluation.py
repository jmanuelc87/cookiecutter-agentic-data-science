"""Splits, leakage checks, metrics, baselines and the evaluate step.

PROTECTED: do not change this file without explicit approval from the project owner.
"""

import logging
{% if cookiecutter.task == "classification" %}
from collections.abc import Callable, Sequence
{% else %}
from collections.abc import Callable
{% endif %}
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
{% if cookiecutter.task == "classification" %}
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
from sklearn.preprocessing import label_binarize
{% else %}
from sklearn.dummy import DummyRegressor
{% if cookiecutter.framework == "pytorch" %}
from sklearn.linear_model import Ridge
{% endif %}
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    TimeSeriesSplit,
    train_test_split,
)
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

{% if cookiecutter.task == "classification" %}
LOWER_IS_BETTER = {"log_loss"}
{% else %}
LOWER_IS_BETTER = {"mae", "rmse"}
{% endif %}

Indices = tuple[np.ndarray, np.ndarray]


class LeakageError(ValueError):
    """Training data contains information that belongs to the evaluation data."""


def _time_values(values: pd.Series) -> pd.Series:
    if values.isna().any():
        raise ValueError(f"split column {values.name} has missing values")
    if pd.api.types.is_numeric_dtype(values):
        return values
    return pd.to_datetime(values, utc=True)


def holdout_indices(
    strategy: str,
    target: pd.Series,
    split_values: pd.Series | None,
    *,
    test_size: float,
    seed: int,
) -> Indices:
    """Split rows once, following the project's split strategy.

    Args:
        strategy: `random`, `group` or `time`.
{% if cookiecutter.task == "classification" %}
        target: Target values, used to stratify random splits.
{% else %}
        target: Target values.
{% endif %}
        split_values: Group or time of each row; not needed for `random`.
        test_size: Fraction of rows to hold out.
        seed: Random seed.

    Returns:
        Row positions of the training part and of the held-out part.
    """
    positions = np.arange(len(target))
    if strategy == "random":
{% if cookiecutter.task == "classification" %}
        train, test = train_test_split(
            positions, test_size=test_size, random_state=seed, stratify=target
        )
{% else %}
        train, test = train_test_split(positions, test_size=test_size, random_state=seed)
{% endif %}
        return np.sort(train), np.sort(test)
    if split_values is None:
        raise ValueError(f"split values are required for the {strategy} strategy")
    if strategy == "group":
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train, test = next(splitter.split(positions, target, split_values))
        return train, test
    # Rows that share the cutoff time all go to the held-out part.
    times = _time_values(split_values)
    cutoff = times.sort_values().iloc[int(len(times) * (1 - test_size))]
    is_test = (times >= cutoff).to_numpy()
    if is_test.all():
        raise ValueError("the time split leaves no training rows; use a finer time column")
    return positions[~is_test], positions[is_test]


def cv_indices(
    strategy: str,
    target: pd.Series,
    split_values: pd.Series | None,
    *,
    folds: int,
    seed: int,
) -> list[Indices]:
    """Create cross-validation folds, following the project's split strategy.

    Time folds always train on the past and validate on the future.

    Args:
        strategy: `random`, `group` or `time`.
{% if cookiecutter.task == "classification" %}
        target: Target values, used to stratify random and group folds.
{% else %}
        target: Target values.
{% endif %}
        split_values: Group or time of each row; not needed for `random`.
        folds: Number of folds.
        seed: Random seed.

    Returns:
        Training and validation row positions of every fold.
    """
    positions = np.arange(len(target))
    if strategy == "random":
{% if cookiecutter.task == "classification" %}
        splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
{% else %}
        splitter = KFold(folds, shuffle=True, random_state=seed)
{% endif %}
        return list(splitter.split(positions, target))
    if split_values is None:
        raise ValueError(f"split values are required for the {strategy} strategy")
    if strategy == "group":
{% if cookiecutter.task == "classification" %}
        group_splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
{% else %}
        group_splitter = GroupKFold(folds, shuffle=True, random_state=seed)
{% endif %}
        return list(group_splitter.split(positions, target, split_values))
    codes, _ = pd.factorize(_time_values(split_values), sort=True)
    moments = np.arange(codes.max() + 1)
    return [
        (positions[np.isin(codes, past)], positions[np.isin(codes, future)])
        for past, future in TimeSeriesSplit(folds).split(moments)
    ]


def check_no_leakage(train: pd.DataFrame, test: pd.DataFrame, brief: Brief) -> None:
    """Fail if rows, groups or future data are shared between two parts.

    Args:
        train: Rows used for fitting.
        test: Rows used for scoring.
        brief: Project brief.
    """
    if train.empty or test.empty:
        raise LeakageError("the training and evaluation parts must both have rows")
    shared = pd.MultiIndex.from_frame(train[brief.id_columns]).intersection(
        pd.MultiIndex.from_frame(test[brief.id_columns])
    )
    if len(shared):
        raise LeakageError(f"{len(shared)} row IDs appear in both training and evaluation data")
    column = brief.split.column
    if brief.split.strategy == "group" and column:
        groups = set(train[column]) & set(test[column])
        if groups:
            raise LeakageError(f"{len(groups)} groups appear in both training and evaluation data")
    if brief.split.strategy == "time" and column:
        times = _time_values(pd.concat([train[column], test[column]], ignore_index=True))
        if times.iloc[: len(train)].max() >= times.iloc[len(train) :].min():
            raise LeakageError("training data is not strictly older than evaluation data")


def split_values(frame: pd.DataFrame, brief: Brief) -> pd.Series | None:
    """Get the group or time column.

    Args:
        frame: Data with the split column.
        brief: Project brief.

    Returns:
        The split column, or None for random splits.
    """
    return frame[brief.split.column] if brief.split.column else None


def split_frame(
    frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide the dataset into training and test data and check for leakage.

    Args:
        frame: Complete dataset.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
        Training data and test data.
    """
    train_rows, test_rows = holdout_indices(
        brief.split.strategy,
        frame[brief.target_column],
        split_values(frame, brief),
        test_size=config.test_size,
        seed=config.split_seed,
    )
    train, test = frame.iloc[train_rows], frame.iloc[test_rows]
    check_no_leakage(train, test, brief)
    return train, test


{% if cookiecutter.task == "classification" %}
def predict_labels(probabilities: np.ndarray, classes: Sequence[Any], threshold: float) -> Any:
    """Turn class probabilities into labels.

    Args:
        probabilities: One column per class.
        classes: Class labels in column order.
        threshold: Probability from which the second of two classes is chosen.
            Not used with more than two classes.

    Returns:
        One label per row.
    """
    labels = np.asarray(classes)
    if len(labels) == 2:
        return labels[(probabilities[:, 1] >= threshold).astype(int)]
    return labels[probabilities.argmax(axis=1)]


def compute_metrics(
    target: pd.Series, probabilities: np.ndarray, classes: Sequence[Any], threshold: float
) -> dict[str, float]:
    """Compute every supported metric.

    With more than two classes, `roc_auc`, `average_precision` and `f1` are
    macro averages over the classes.

    Args:
        target: True labels.
        probabilities: One column per class.
        classes: Class labels in column order.
        threshold: Decision threshold for two classes.

    Returns:
        Metric names and values.
    """
    labels = predict_labels(probabilities, classes, threshold)
    if len(classes) == 2:
        truth = (target.to_numpy() == classes[1]).astype(int)
        ranking = probabilities[:, 1]
        f1 = f1_score(truth, (labels == classes[1]).astype(int), zero_division=0)
    else:
        truth = label_binarize(target, classes=classes)
        ranking = probabilities
        f1 = f1_score(target, labels, average="macro", zero_division=0)
    return {
        "roc_auc": float(roc_auc_score(truth, ranking)),
        "average_precision": float(average_precision_score(truth, ranking)),
        "f1": float(f1),
        "accuracy": float(accuracy_score(target, labels)),
        "balanced_accuracy": float(balanced_accuracy_score(target, labels)),
        "log_loss": float(log_loss(target, probabilities, labels=classes)),
    }


def score_model(
    model: Any, frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> dict[str, float]:
    """Score a fitted model on labeled data.

    Args:
        model: Fitted pipeline.
        frame: Data with features and target.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
        Metric names and values.
    """
    probabilities = model.predict_proba(frame)
    classes = list(model.classes_)
    return compute_metrics(
        frame[brief.target_column], probabilities, classes, config.decision_threshold
    )


{% else %}
def compute_metrics(target: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    """Compute every supported metric.

    Args:
        target: True values.
        predictions: Predicted values.

    Returns:
        Metric names and values.
    """
    return {
        "r2": float(r2_score(target, predictions)),
        "mae": float(mean_absolute_error(target, predictions)),
        "rmse": float(root_mean_squared_error(target, predictions)),
    }


def score_model(
    model: Any, frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> dict[str, float]:
    """Score a fitted model on labeled data.

    Args:
        model: Fitted pipeline.
        frame: Data with features and target.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
        Metric names and values.
    """
    return compute_metrics(frame[brief.target_column], model.predict(frame))


{% endif %}
def baseline_estimators() -> dict[str, Any]:
    """Create the simple models that every result is compared with.

    Returns:
        Unfitted estimators by name.
    """
{% if cookiecutter.task == "classification" %}
{% if cookiecutter.framework == "sklearn" %}
    return {"baseline_dummy": DummyClassifier(strategy="prior")}
{% else %}
    return {
        "baseline_dummy": DummyClassifier(strategy="prior"),
        "baseline_linear": LogisticRegression(max_iter=1000),
    }
{% endif %}
{% else %}
{% if cookiecutter.framework == "sklearn" %}
    return {"baseline_dummy": DummyRegressor(strategy="mean")}
{% else %}
    return {"baseline_dummy": DummyRegressor(strategy="mean"), "baseline_linear": Ridge()}
{% endif %}
{% endif %}


def cross_validate(
    fit: Callable[[pd.DataFrame], Any],
    frame: pd.DataFrame,
    brief: Brief,
    config: EvaluationConfig,
) -> dict[str, dict[str, float]]:
    """Cross-validate on training data, fitting everything inside each fold.

    Args:
        fit: Fits preprocessing and model on the rows it receives.
        frame: Training data.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
        Mean and standard deviation of every metric.
    """
    folds = cv_indices(
        brief.split.strategy,
        frame[brief.target_column],
        split_values(frame, brief),
        folds=config.cv_folds,
        seed=config.split_seed,
    )
    scores = []
    for train_rows, validation_rows in folds:
        train, validation = frame.iloc[train_rows], frame.iloc[validation_rows]
        check_no_leakage(train, validation, brief)
        scores.append(score_model(fit(train), validation, brief, config))
    table = pd.DataFrame(scores)
    return {
        str(name): {"mean": float(table[name].mean()), "std": float(table[name].std(ddof=0))}
        for name in table
    }


def is_better(metric: str, score: float, reference: float) -> bool:
    """Compare two scores of the same metric.

    Args:
        metric: Metric name.
        score: Score to judge.
        reference: Score to compare with.

    Returns:
        Whether `score` is strictly better.
    """
    return score < reference if metric in LOWER_IS_BETTER else score > reference


def meets_minimum(brief: Brief, score: float) -> bool:
    """Compare a score with the minimum acceptable score in the brief.

    Args:
        brief: Project brief.
        score: Value of the primary metric.

    Returns:
        Whether the score is acceptable.
    """
    return score == brief.minimum_score or is_better(
        brief.primary_metric, score, brief.minimum_score
    )


def run(paths: Paths) -> None:
    """Score the trained model and the baselines on the test set.

    Args:
        paths: Project paths.
    """
    # Imported here because these modules use the rules defined above.
    from . import plots, tracking
    from .modeling.model import fit_estimator, load_model

    brief = load_brief(paths)
    config = load_evaluation_config(paths)
    training = read_json(paths.training_record)
    train, test = pd.read_csv(paths.train), pd.read_csv(paths.test)
    check_no_leakage(train, test, brief)

    model = load_model(paths.model).pipeline
    metrics = {"model": score_model(model, test, brief, config)}
    for name, estimator in baseline_estimators().items():
        baseline = fit_estimator(estimator, train, brief)
        metrics[name] = score_model(baseline, test, brief, config)

    score = metrics["model"][brief.primary_metric]
    figures = plots.make_figures(model, test, brief, config, paths.figures)
    write_json(paths.error_analysis, plots.error_analysis(model, test, brief, config))

    with tracking.start_run(
        paths, brief, job="evaluate", parent_run_id=training["tracking"]["run_id"]
    ) as tracker:
        tracker.log_metrics(
            {
                f"test_{name}" if owner == "model" else f"{owner}_test_{name}": value
                for owner, values in metrics.items()
                for name, value in values.items()
            }
        )
        tracker.log_files([*figures, paths.error_analysis])
        evaluation_run_id = tracker.run_id

    write_json(paths.metrics, metrics)
    record = {
        **training,
        "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "metrics": {"cross_validation": training["metrics"], "test": metrics},
        "result": {
            "primary_metric": brief.primary_metric,
            "score": score,
            "minimum_score": brief.minimum_score,
            "meets_minimum": meets_minimum(brief, score),
            "beats_baselines": all(
                is_better(brief.primary_metric, score, values[brief.primary_metric])
                for name, values in metrics.items()
                if name != "model"
            ),
        },
        "tracking": {**training["tracking"], "evaluation_run_id": evaluation_run_id},
    }
    record["config"] = {
        "training": load_training_config(paths).model_dump(),
        "evaluation": config.model_dump(),
        "brief": brief.model_dump(),
    }
    write_json(paths.run_record, record)
    logger.info("test %s: %.4f (minimum %s)", brief.primary_metric, score, brief.minimum_score)


if __name__ == "__main__":
    setup_logging()
    run(Paths())
