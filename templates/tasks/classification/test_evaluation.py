"""PROTECTED: metrics and thresholds, checked against values calculated by hand."""

import math
{% if cookiecutter.data_type == "tabular" %}
from functools import partial
{% endif %}
from typing import Any, get_args

import numpy as np
import pandas as pd
import pytest
{% if cookiecutter.data_type == "tabular" %}
from sklearn.linear_model import LogisticRegression
{% endif %}

from {{ cookiecutter.__module_name }} import brief as brief_module
from {{ cookiecutter.__module_name }} import dataset, evaluation{% if cookiecutter.data_type == "tabular" %}, plots{% endif %}

from {{ cookiecutter.__module_name }}.brief import Brief
{% if cookiecutter.data_type == "tabular" %}
from {{ cookiecutter.__module_name }}.config import EvaluationConfig
from {{ cookiecutter.__module_name }}.modeling import model
{% endif %}

COSTS = {"false_positive": 1.0, "false_negative": 2.0}
POSITIVE = np.array([0.1, 0.4, 0.35, 0.8])

{% include "common/test_metric_rules.py" %}


def test_metrics_for_two_classes() -> None:
    probabilities = np.column_stack([1 - POSITIVE, POSITIVE])
    target = pd.Series(["no", "no", "yes", "yes"])
    scores = evaluation.compute_metrics(target, probabilities, ["no", "yes"], 0.35, COSTS)
    # Predicted: no, yes, yes, yes. That is one false positive.
    assert scores == pytest.approx(
        {
            "roc_auc": 3 / 4,
            "average_precision": (1 + 2 / 3) / 2,
            "f1": 4 / 5,
            "accuracy": 3 / 4,
            "balanced_accuracy": 3 / 4,
            "log_loss": -sum(map(math.log, [0.9, 0.6, 0.35, 0.8])) / 4,
            "mean_cost": 1 / 4,
        }
    )


def test_metrics_for_three_classes() -> None:
    probabilities = np.array([[0.7, 0.2, 0.1], [0.5, 0.3, 0.2], [0.1, 0.1, 0.8]])
    target = pd.Series(["a", "b", "c"])
    costs = {"a": 1.0, "b": 6.0, "c": 1.0}
    scores = evaluation.compute_metrics(target, probabilities, ["a", "b", "c"], None, costs)
    # Predicted: a, a, c. Only b is missed.
    assert scores["accuracy"] == pytest.approx(2 / 3)
    assert scores["f1"] == pytest.approx((2 / 3 + 0 + 1) / 3)
    assert scores["mean_cost"] == pytest.approx(2)
    assert scores["roc_auc"] == pytest.approx(1)


def test_metrics_with_one_class_or_constant_probabilities() -> None:
    constant = np.full((4, 2), 0.5)
    only_no = pd.Series(["no"] * 4)
    scores = evaluation.compute_metrics(only_no, constant, ["no", "yes"], 0.6, COSTS)
    assert scores["roc_auc"] is None and scores["average_precision"] is None
    assert (scores["f1"], scores["accuracy"], scores["mean_cost"]) == (0, 1, 0)
    mixed = pd.Series(["no", "yes", "no", "yes"])
    scores = evaluation.compute_metrics(mixed, constant, ["no", "yes"], 0.6, COSTS)
    assert (scores["roc_auc"], scores["average_precision"]) == (0.5, 0.5)


@pytest.mark.parametrize(
    ("probabilities", "false_negative", "expected"),
    [
        # Costs of the possible cuts: 4, 2, 3, 1 and 2.
        (POSITIVE, 2.0, (0.35 + 0.1) / 2),
        # Missing a row is cheap, so only the safest row is chosen.
        (POSITIVE, 0.5, (0.8 + 0.4) / 2),
        # Equal probabilities cannot be separated: all rows or none.
        (np.full(4, 0.3), 2.0, 0.15),
    ],
)
def test_threshold_has_the_lowest_cost(
    probabilities: np.ndarray, false_negative: float, expected: float
) -> None:
    costs = {"false_positive": 1.0, "false_negative": false_negative}
    truth = np.array([False, False, True, True])
    assert evaluation.choose_threshold(truth, probabilities, costs) == pytest.approx(expected)


{% if cookiecutter.data_type == "tabular" %}
def three_classes(brief: Brief, rows: int = 150) -> tuple[pd.DataFrame, Brief]:
    rng = np.random.default_rng(0)
    signal = rng.normal(size=rows)
    kinds = pd.cut(pd.Series(signal), [-9, -0.5, 0.5, 9], labels=["low", "middle", "high"])
    frame = pd.DataFrame({"row": range(rows), "signal": signal, "kind": kinds.astype(str)})
    changes = {
        "target_column": "kind",
        "id_columns": ["row"],
        "unavailable_at_prediction": [],
        "positive_class": None,
        "classes": ["low", "middle", "high"],
        "error_costs": {"low": 1.0, "middle": 1.0, "high": 3.0},
    }
    return frame, Brief.model_validate(brief.model_dump() | changes)


def test_more_than_two_classes(brief: Brief, evaluation_config: EvaluationConfig) -> None:
    frame, brief = three_classes(brief)
    train, test = evaluation.split_frame(frame, brief, evaluation_config)
    fit = partial(model.fit_estimator, LogisticRegression(), brief=brief)
    fitted = evaluation.finish_model(fit, train, brief, evaluation_config)
    assert fitted.settings == {"classes": ["low", "middle", "high"], "decision_threshold": None}
    scores = evaluation.score_model(fitted, test, brief, evaluation_config)
    assert scores["roc_auc"] is not None and scores["roc_auc"] > 0.85
    by_class = plots.error_analysis(fitted, test, brief)["by_class"]
    assert [row["class"] for row in by_class] == ["low", "middle", "high"]
    assert sum(row["rows"] for row in by_class) == len(test)


def test_small_class_is_reported(brief: Brief, evaluation_config: EvaluationConfig) -> None:
    frame, brief = three_classes(brief)
    small = pd.concat([frame[frame["kind"] != "high"], frame[frame["kind"] == "high"].head(3)])
    with pytest.raises(ValueError, match=r"too few rows in the data: \{'high': 3\}"):
        evaluation.split_frame(small, brief, evaluation_config)


{% endif %}
@pytest.mark.parametrize("change", [{"positive_class": "other"}, {"values": 7}])
def test_target_must_match_the_brief(change: dict[str, Any], brief: Brief) -> None:
    raw = dataset.make_synthetic_data()
    if "values" in change:
        raw[brief.target_column] = 1
    else:
        brief = brief.model_copy(update=change)
    with pytest.raises(dataset.SchemaError, match="must have two classes"):
        dataset.validate_schema(raw, brief)
