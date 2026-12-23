"""PROTECTED: metrics and baselines, checked against values calculated by hand."""

from typing import get_args

import numpy as np
import pandas as pd
import pytest

from {{ cookiecutter.__module_name }} import brief as brief_module
from {{ cookiecutter.__module_name }} import evaluation, plots
from {{ cookiecutter.__module_name }}.brief import Brief
from {{ cookiecutter.__module_name }}.config import EvaluationConfig, Paths
from {{ cookiecutter.__module_name }}.modeling import model

{% include "common/test_metric_rules.py" %}


def test_metrics() -> None:
    target = np.array([10.0, 20.0, 1.0, 1.0])
    forecasts = np.array([12.0, 16.0, 1.0, 3.0])
    series = np.array(["a", "a", "b", "b"])
    scores = evaluation.compute_metrics(target, forecasts, series, {"a": 2.0, "b": 0.5})
    # Errors: 2, 4, 0 and 2. Scaled by series: 3 / 2 and 1 / 0.5.
    assert scores == pytest.approx(
        {"mae": 2, "rmse": 6**0.5, "wape": 8 / 32, "mase": (1.5 + 2) / 2}
    )


def test_metrics_with_zero_denominators() -> None:
    zeros = np.zeros(4)
    series = np.array(["a", "a", "b", "b"])
    forecasts = np.array([1.0, 1.0, 2.0, 2.0])
    scores = evaluation.compute_metrics(zeros, forecasts, series, {"a": 0.0, "b": 4.0})
    # The constant series a is left out of MASE.
    assert scores["wape"] is None and scores["mase"] == pytest.approx(0.5)
    scores = evaluation.compute_metrics(zeros, forecasts, series, {"a": 0.0, "b": None})
    assert scores["mase"] is None and scores["mae"] == pytest.approx(1.5)


@pytest.mark.parametrize(
    ("values", "period", "expected"),
    [([1, 2, 4, 7], 1, 2), ([1, 2, 4, 7], 2, 4), ([5, 5, 5], 1, 0), ([1, 2], 2, None)],
)
def test_mase_scale(values: list[float], period: int, expected: float | None) -> None:
    assert evaluation.mase_scale(np.array(values, dtype=float), period) == expected


def test_baselines_repeat_past_values(
    frame: pd.DataFrame, brief: Brief, evaluation_config: EvaluationConfig
) -> None:
    train, test = evaluation.split_frame(frame, brief, evaluation_config)
    baselines = evaluation.baseline_estimators(None, brief)
    # Number the periods and look up the true value of each one.
    calendar = np.sort(pd.concat([frame["origin"], frame[brief.time_column]]).unique())
    known = pd.Series(
        frame[brief.target_column].to_numpy(),
        index=[
            evaluation.series_names(frame, brief),
            np.searchsorted(calendar, frame[brief.time_column]),
        ],
    )
    known = known[~known.index.duplicated()]
    origin = np.searchsorted(calendar, test["origin"])
    periods = {"baseline_last_value": origin}
    if season := brief.seasonal_period:
        periods["baseline_seasonal"] = origin - (season - test["step"].to_numpy()) % season
    assert set(baselines) == set(periods)
    for name, period in periods.items():
        fitted = evaluation.FittedModel(model.fit_estimator(baselines[name], train, brief), {})
        expected = known.loc[list(zip(evaluation.series_names(test, brief), period, strict=True))]
        np.testing.assert_allclose(evaluation.forecast(fitted, test, brief), expected)
    without_season = brief.model_copy(update={"seasonal_period": None})
    assert set(evaluation.baseline_estimators(None, without_season)) == {"baseline_last_value"}


def test_errors_by_step_and_series(finished_run: Paths, brief: Brief) -> None:
    test = pd.read_csv(finished_run.test)
    fitted = model.load_model(finished_run.model).model
    result = plots.error_analysis(fitted, test, brief)
    assert [row["step"] for row in result["by_step"]] == list(range(1, brief.horizon + 1))
    names = set(evaluation.series_names(test, brief))
    assert {row["series"] for row in result["by_series"]} == names
    assert sum(row["forecasts"] for row in result["by_series"]) == len(test)
    for row in [*result["by_step"], *result["by_series"]]:
        assert set(evaluation.METRICS) < set(row)
