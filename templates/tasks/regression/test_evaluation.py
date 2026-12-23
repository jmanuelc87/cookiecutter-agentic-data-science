"""PROTECTED: metrics, checked against values calculated by hand."""

import logging
from typing import get_args

import numpy as np
import pandas as pd
import pytest

from {{ cookiecutter.__module_name }} import brief as brief_module
from {{ cookiecutter.__module_name }} import dataset, evaluation, plots
from {{ cookiecutter.__module_name }}.brief import Brief, ValidRange
from {{ cookiecutter.__module_name }}.config import Paths{% if cookiecutter.data_type != "tabular" %}, load_training_config{% endif %}

from {{ cookiecutter.__module_name }}.modeling import model

{% include "common/test_metric_rules.py" %}


@pytest.mark.parametrize(
    ("target", "predictions", "r2", "mae", "rmse"),
    [
        ([1, 2, 3], [1, 2, 5], -1, 2 / 3, (4 / 3) ** 0.5),
        ([1, 2, 3], [1, 2, 3], 1, 0, 0),
        # The variation of a constant target cannot be explained.
        ([4, 4, 4], [5, 3, 4], None, 2 / 3, (2 / 3) ** 0.5),
        ([0, 0, 0], [0, 0, 0], None, 0, 0),
    ],
)
def test_metrics(
    target: list[float], predictions: list[float], r2: float | None, mae: float, rmse: float
) -> None:
    scores = evaluation.compute_metrics(pd.Series(target), np.array(predictions))
    assert scores["r2"] == (None if r2 is None else pytest.approx(r2))
    assert (scores["mae"], scores["rmse"]) == pytest.approx((mae, rmse))


def test_errors_are_divided_by_target_range() -> None:
    target = pd.Series([1.0] * 5 + [2.0] * 5 + [3.0] * 5 + [9.0])
    errors = pd.Series([1.0] * 5 + [-2.0] * 5 + [0.0] * 5 + [50.0])
    result = plots._errors_by_target_range(target, errors, [1.0, 2.0, 5.0])
    # The last range has one row, too few to report.
    assert [(row["above"], row["up_to"], row["rows"]) for row in result] == [
        (None, 1.0, 5),
        (1.0, 2.0, 5),
        (2.0, 5.0, 5),
    ]
    assert [row["mean_error"] for row in result] == [1, -2, 0]
    assert [row["mean_absolute_error"] for row in result] == [1, 2, 0]


def test_values_outside_the_valid_range_are_reported(
    finished_run: Paths, brief: Brief, caplog: pytest.LogCaptureFixture
) -> None:
    brief = brief.model_copy(update={"valid_range": ValidRange(minimum=None, maximum=-1)})
    with pytest.raises(dataset.SchemaError, match="outside the valid_range"):
        dataset.validate_schema(dataset.make_synthetic_data(), brief)
{% if cookiecutter.data_type == "tabular" %}
    batch = dataset.make_scoring_data(brief)
{% else %}
    source = finished_run.root / load_training_config(finished_run).data.scoring_path
    batch = dataset.validate_schema(dataset.read_raw(source), brief, for_prediction=True)
{% endif %}
    with caplog.at_level(logging.WARNING):
        predictions = model.predict_rows(model.load_model(finished_run.model), batch, brief)
    assert len(predictions) == len(batch)
    assert "outside the valid_range" in caplog.text
