"""Time splits, leakage checks, metrics, baselines and the evaluate step.

PROTECTED: do not change this file without explicit approval from the project owner.
"""

import logging
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import Pipeline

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

TASK = "forecasting"

{% include "common/evaluation_rules.py" %}


METRICS = {
    "mae": Metric(False, "Mean absolute error, in the unit of the target."),
    "rmse": Metric(False, "Like the mean absolute error, but large errors count more."),
    "wape": Metric(False, "Sum of the absolute errors divided by the sum of the actual values."),
    "mase": Metric(
        False,
        "Mean absolute error divided by the error of a seasonal naive forecast on training data.",
    ),
}


def times_of(frame: pd.DataFrame, column: str) -> pd.Series:
    """Read a time column in UTC, whether it comes from memory or from a CSV file.

    Args:
        frame: Rows created by `build_features`.
        column: `origin` or the time column.

    Returns:
        Comparable timestamps.
    """
    return pd.to_datetime(frame[column], utc=True)


def split_at(
    frame: pd.DataFrame, brief: Brief, cutoff: pd.Timestamp, end: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide the rows at one moment that all series share, and check for leakage.

    Args:
        frame: Rows created by `build_features`.
        brief: Project brief.
        cutoff: Last period whose value may be used for training.
        end: Last period to evaluate.

    Returns:
        Rows that predict periods up to the cutoff, and complete forecasts whose origin is the
        cutoff or later. Rows that cross the cutoff are in neither part.
    """
    times, origins = times_of(frame, brief.time_column), times_of(frame, "origin")
    train = frame[times <= cutoff]
    later = frame[(origins >= cutoff) & (times <= end)]
    steps = later.groupby([*brief.series_id_columns, "origin"])["step"].transform("size")
    evaluation = later[steps == brief.horizon]
    check_no_leakage(train, evaluation, brief)
    return train, evaluation


def split_frame(
    frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out the final periods, at least one horizon long, as test data.

    Args:
        frame: Rows created by `build_features`.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
        Training data and test data.
    """
    moments = np.sort(times_of(frame, brief.time_column).unique())
    held_out = max(brief.horizon, math.ceil(config.test_size * len(moments)))
    if held_out >= len(moments):
        raise ValueError("the series are too short to hold out a test period")
    return split_at(frame, brief, moments[-held_out - 1], moments[-1])


def fold_frames(
    frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Move the forecast origin through the training data (rolling-origin backtesting).

    Every fold trains on all rows up to its cutoff and is evaluated on the periods after it. The
    cutoffs are timestamps, so all series share them.

    Args:
        frame: Training data.
        brief: Project brief.
        config: Evaluation settings.

    Yields:
        Training rows and validation rows of each fold, the oldest fold first.
    """
    moments = np.sort(times_of(frame, brief.time_column).unique())
    length = max(brief.horizon, len(moments) // (2 * config.cv_folds))
    first = len(moments) - 1 - config.cv_folds * length
    if first < brief.horizon:
        raise ValueError(
            f"the series are too short for {config.cv_folds} backtesting folds of {length} "
            "periods; use more history or a lower cv_folds"
        )
    for start in range(first, len(moments) - 1, length):
        yield split_at(frame, brief, moments[start], moments[start + length])


def check_no_leakage(train: pd.DataFrame, test: pd.DataFrame, brief: Brief) -> None:
    """Fail if any training row uses a value from after the first evaluated origin.

    Args:
        train: Rows used for fitting.
        test: Rows used for scoring.
        brief: Project brief.
    """
    if train.empty or test.empty:
        raise LeakageError("the training and evaluation parts must both have rows")
    first_origin = times_of(test, "origin").min()
    if times_of(train, brief.time_column).max() > first_origin:
        raise LeakageError("training data has values from after the first forecast origin")
    for part in (train, test):
        if (times_of(part, "origin") >= times_of(part, brief.time_column)).any():
            raise LeakageError("a forecast origin is not before the predicted period")


def series_names(frame: pd.DataFrame, brief: Brief) -> pd.Series:
    """Name the series of each row.

    Args:
        frame: Rows created by `build_features`.
        brief: Project brief.

    Returns:
        The series ID as text; `all` if there is only one series.
    """
    if not brief.series_id_columns:
        return pd.Series("all", index=frame.index)
    return frame[brief.series_id_columns].astype(str).agg(" / ".join, axis=1)


def mase_scale(values: np.ndarray, period: int) -> float | None:
    """Measure how much a series changes from one season to the next.

    Args:
        values: Training values of one series, in order.
        period: Seasonal period, or 1.

    Returns:
        Mean absolute error of the seasonal naive forecast; None if the series is too short.
    """
    if len(values) <= period:
        return None
    return float(np.abs(values[period:] - values[:-period]).mean())


def compute_metrics(
    target: np.ndarray, forecasts: np.ndarray, series: np.ndarray, scales: dict[str, float | None]
) -> Scores:
    """Compute every supported metric.

    Args:
        target: True values.
        forecasts: Predicted values.
        series: Series name of each row.
        scales: Result of `mase_scale` for each series.

    Returns:
        Metric names and values. `wape` is None if all true values are zero. `mase` is the average
        over the series; it leaves out series that were constant in training, and is None if none
        remains.
    """
    errors = np.abs(forecasts - target)
    total = np.abs(target).sum()
    scaled = [
        errors[series == name].mean() / scale
        for name in np.unique(series)
        if (scale := scales.get(str(name)))
    ]
    return {
        "mae": float(errors.mean()),
        "rmse": float(np.sqrt((errors**2).mean())),
        "wape": float(errors.sum() / total) if total else None,
        "mase": float(np.mean(scaled)) if scaled else None,
    }


{% if cookiecutter.framework == "pytorch" %}
def window_index(frame: pd.DataFrame, brief: Brief) -> pd.DataFrame:
    """Number the forecasts, so that a network can predict all steps of one together.

    Args:
        frame: Rows created by `build_features`.
        brief: Project brief.

    Returns:
        `window` numbers each combination of series and origin, `origin` counts periods, and
        `step` is the position in the horizon, starting at 0.
    """
    origins = times_of(frame, "origin")
    keys = pd.DataFrame({"series": series_names(frame, brief), "origin": origins})
    calendar = np.sort(origins.unique())
    return pd.DataFrame(
        {
            "window": keys.groupby(["series", "origin"], sort=False).ngroup().to_numpy(),
            "origin": np.searchsorted(calendar, origins),
            "step": frame["step"].to_numpy() - 1,
        }
    )


def forecast(model: FittedModel, frame: pd.DataFrame, brief: Brief) -> np.ndarray:
    """Forecast every row, in the unit of the target.

    Args:
        model: Fitted model.
        frame: Rows created by `build_features`.
        brief: Project brief.

    Returns:
        One forecast per row.
    """
    options = {}
    if not isinstance(model.pipeline.named_steps["model"], NaiveForecast):
        options["index"] = window_index(frame, brief)
    relative = model.pipeline.predict(frame, **options)
    return np.asarray(frame["level"] + frame["scale"] * relative)
{% else %}
def forecast(model: FittedModel, frame: pd.DataFrame, brief: Brief) -> np.ndarray:
    """Forecast every row, in the unit of the target.

    Args:
        model: Fitted model.
        frame: Rows created by `build_features`.
        brief: Project brief.

    Returns:
        One forecast per row.
    """
    # The model predicts values relative to the level and scale known at the origin.
    return np.asarray(frame["level"] + frame["scale"] * model.pipeline.predict(frame))
{% endif %}


def finish_model(
    fit: Fit, frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> FittedModel:
    """Fit the pipeline and measure the scale for MASE, both on training rows only.

    Args:
        fit: Fits preprocessing and model on the rows it receives.
        frame: Training rows.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
        The fitted model. Its setting `mase_scale` has one value per series.
    """
    history = frame.assign(_series=series_names(frame, brief))
    history = history.drop_duplicates(["_series", brief.time_column])
    history = history.iloc[times_of(history, brief.time_column).argsort()]
    period = brief.seasonal_period or 1
    scales = {
        str(name): mase_scale(rows[brief.target_column].to_numpy(dtype=float), period)
        for name, rows in history.groupby("_series")
    }
    return FittedModel(fit(frame), {"mase_scale": scales})


def score_model(
    model: FittedModel, frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> Scores:
    """Score a fitted model on rows with a known target.

    Args:
        model: Fitted model.
        frame: Data with features and target.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
        Metric names and values.
    """
    return compute_metrics(
        frame[brief.target_column].to_numpy(dtype=float),
        forecast(model, frame, brief),
        series_names(frame, brief).to_numpy(),
        model.settings["mase_scale"],
    )


class NaiveForecast(RegressorMixin, BaseEstimator):
    """Repeat a past value: the last one, or the last one at the same point of the season."""

    def __init__(self, column: str) -> None:
        """Choose the past value.

        Args:
            column: Feature that holds it.
        """
        self.column = column

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:  # noqa: N803
        """Do nothing, because there is nothing to learn.

        Args:
            X: Features.
            y: Not used.

        Returns:
            This object.
        """
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        """Return the past value of each row.

        Args:
            X: Features.

        Returns:
            Forecasts relative to the level and scale of the row.
        """
        return X[self.column].to_numpy(dtype=float)


def baseline_estimators(selected: Any, brief: Brief) -> dict[str, Any]:
    """Create the simple forecasts that every result is compared with.

    Args:
        selected: The model they are compared with.
        brief: Project brief. The seasonal baseline needs a seasonal period.

    Returns:
        Unfitted estimators by name.
    """
    baselines = {"baseline_last_value": NaiveForecast("lag_0")}
    if brief.seasonal_period:
        baselines["baseline_seasonal"] = NaiveForecast("seasonal_lag")
    return baselines


{% include "common/comparison.py" %}


{% include "common/cross_validation.py" %}


{% include "common/evaluation_run.py" %}
