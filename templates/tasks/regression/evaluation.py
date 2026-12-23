"""Splits, leakage checks, metrics, baselines and the evaluate step.

PROTECTED: do not change this file without explicit approval from the project owner.
"""

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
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

TASK = "regression"

{% include "common/evaluation_rules.py" %}


METRICS = {
    "r2": Metric(True, "Share of the variation in the target that the model explains."),
    "mae": Metric(False, "Mean absolute error, in the unit of the target."),
    "rmse": Metric(False, "Like the mean absolute error, but large errors count more."),
}


{% include "common/row_splits.py" %}


def compute_metrics(target: pd.Series, predictions: np.ndarray) -> Scores:
    """Compute every supported metric.

    Args:
        target: True values.
        predictions: Predicted values.

    Returns:
        Metric names and values. `r2` is None if the target is constant.
    """
    return {
        "r2": float(r2_score(target, predictions)) if target.nunique() > 1 else None,
        "mae": float(mean_absolute_error(target, predictions)),
        "rmse": float(root_mean_squared_error(target, predictions)),
    }


def finish_model(
    fit: Fit, frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> FittedModel:
    """Fit the pipeline and divide the target into ranges for the error analysis.

    Args:
        fit: Fits preprocessing and model on the rows it receives.
        frame: Training rows.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
        The fitted model. Its setting `target_ranges` has the inner limits of the ranges, the
        quartiles of the training target.
    """
    limits = frame[brief.target_column].quantile([0.25, 0.5, 0.75]).unique()
    return FittedModel(fit(frame), {"target_ranges": limits.tolist()})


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
    return compute_metrics(frame[brief.target_column], model.pipeline.predict(frame))


def baseline_estimators(selected: Any, brief: Brief) -> dict[str, Any]:
    """Create the simple models that every result is compared with.

    The dummy model always predicts the median of its training rows.

    Args:
        selected: The model they are compared with.
        brief: Project brief.

    Returns:
        Unfitted estimators by name.
    """
{% if cookiecutter.framework == "sklearn" %}
    return {"baseline_dummy": DummyRegressor(strategy="median")}
{% elif cookiecutter.data_type == "tabular" %}
    return {"baseline_dummy": DummyRegressor(strategy="median"), "baseline_linear": Ridge()}
{% else %}
    simple = samples.simple_features(reduced=False)
    return {
        "baseline_dummy": DummyRegressor(strategy="median"),
        "baseline_simple": Pipeline([("features", simple), ("model", Ridge())]),
    }
{% endif %}


{% include "common/comparison.py" %}


{% include "common/cross_validation.py" %}


{% include "common/evaluation_run.py" %}
