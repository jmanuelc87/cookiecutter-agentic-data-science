{% if cookiecutter.task == "r2r" %}
{% include "tasks/r2r/tests/test_guardrails.py" %}
{% else %}
{% set task = cookiecutter.task %}
"""PROTECTED: leakage, test set and baseline rules. Never weaken or skip these tests."""

{% if task in ["classification", "clustering"] %}
from functools import partial
{% endif %}
from typing import Any

import numpy as np
import pandas as pd
import pytest
{% if task == "classification" %}
from sklearn.dummy import DummyClassifier
{% endif %}

from {{ cookiecutter.__module_name }} import {% if task == "forecasting" or (cookiecutter.data_type != "tabular" and task != "regression") %}dataset, {% endif %}evaluation, features{% if cookiecutter.data_type != "tabular" and task == "clustering" %}, samples{% endif %}

from {{ cookiecutter.__module_name }}.brief import Brief{% if task != "forecasting" %}, SplitBrief{% endif %}{% if task == "anomaly_detection" %}, load_brief{% endif %}

from {{ cookiecutter.__module_name }}.config import (
{% if task == "classification" or (cookiecutter.data_type != "tabular" and task == "anomaly_detection") %}
    CandidateConfig,
{% endif %}
    EvaluationConfig,
    Paths,
    TrainingConfig,
{% if task == "classification" %}
    load_training_config,
{% endif %}
    read_json,
)
from {{ cookiecutter.__module_name }}.modeling import model

{% if task == "forecasting" %}
{% include "tasks/forecasting/test_time_splits.py" %}
{% else %}
{% include "common/test_row_splits.py" %}
{% endif %}


{% include "common/test_fold_fitting.py" %}


def test_{{ {"anomaly_detection": "label", "clustering": "row"}.get(task, "target") }}_ids_and_late_columns_are_not_features(frame: pd.DataFrame, brief: Brief) -> None:
    assert not set(features.feature_columns(frame, brief)) & brief.non_feature_columns


def test_every_run_reports_baselines_and_is_complete(finished_run: Paths, brief: Brief) -> None:
    # `finished_run` hides the test set during training, so training cannot read it.
    record = read_json(finished_run.run_record)
    selected = model.load_model(finished_run.model).model.pipeline.named_steps["model"]
    expected = {"model", *evaluation.baseline_estimators(selected, brief)}
    assert len(expected) > 1
    assert record["task"] == evaluation.TASK
    assert record["primary_metric"] == brief.primary_metric
    assert record["higher_is_better"] == evaluation.METRICS[brief.primary_metric].higher_is_better
    assert set(record["metric_explanations"]) == set(record["metrics"]["test"]["model"])
    assert set(record["metrics"]["test"]) == expected
    assert expected - {"model"} <= set(record["metrics"]["cross_validation"])
    for values in record["metrics"]["test"].values():
        assert brief.primary_metric in values
    assert set(record["config"]) == {"training", "evaluation", "brief"}
    assert len(record["data"]["sha256"]) == 64
    assert record["seed"] is not None
    assert record["device"]
    assert record["tracking"]["run_id"]
    assert set(record["git"]) == {"commit", "uncommitted_changes"}
    assert set(record["result"]) >= {"score", "meets_minimum", "beats_baselines"}


{% include "tasks/" ~ task ~ "/test_guardrails.py" %}
{% endif %}
