{% set read = "pd.read_csv({})" if cookiecutter.data_type == "tabular" else "dataset.read_rows({}, finished_run)" %}
"""PROTECTED: metrics, threshold and baselines, checked against values calculated by hand."""

import shutil
from typing import get_args

import numpy as np
import pandas as pd
import pytest
import yaml

from {{ cookiecutter.__module_name }} import brief as brief_module
from {{ cookiecutter.__module_name }} import {% if cookiecutter.data_type != "tabular" %}dataset, {% endif %}evaluation, features
from {{ cookiecutter.__module_name }}.brief import Brief, load_brief
from {{ cookiecutter.__module_name }}.config import Paths, load_yaml, read_json
from {{ cookiecutter.__module_name }}.modeling import model, train

{% include "common/test_metric_rules.py" %}


LABELS = np.array([0, 1, 0, 1, 0, 0, 0, 0, 0, 0])
SCORES = np.array([1.0, 9.0, 8.0, 7.0, 2.0, 2.0, 1.0, 1.0, 0.0, 0.0])


def test_metrics() -> None:
    # Two of ten rows can be checked: one is an anomaly, and one of two anomalies is found.
    # Average precision: half the anomalies at precision 1 and half at precision 2 / 3.
    result = evaluation.compute_metrics(LABELS, SCORES, threshold=7.0, alert_budget=0.2)
    assert result == pytest.approx(
        {
            "average_precision": 0.5 + 0.5 * 2 / 3,
            "precision_at_budget": 0.5,
            "recall_at_budget": 0.5,
            # A score equal to the threshold causes no alert.
            "alert_rate": 0.2,
        }
    )


def test_constant_scores_equal_random_scoring() -> None:
    result = evaluation.compute_metrics(LABELS, np.zeros(10), threshold=0.0, alert_budget=0.2)
    assert result == pytest.approx(
        {
            "average_precision": 0.2,
            "precision_at_budget": 0.2,
            "recall_at_budget": 0.2,
            "alert_rate": 0,
        }
    )


def test_metrics_without_known_anomalies_are_undefined() -> None:
    result = evaluation.compute_metrics(np.zeros(10), SCORES, threshold=5.0, alert_budget=0.2)
    assert result == {
        "average_precision": None,
        "precision_at_budget": None,
        "recall_at_budget": None,
        "alert_rate": 0.3,
    }


def test_threshold_respects_the_alert_budget() -> None:
    scores = np.arange(100.0)
    threshold = evaluation.choose_threshold(scores, 0.05)
    assert (scores > threshold).sum() == 5
    assert not (np.zeros(10) > evaluation.choose_threshold(np.zeros(10), 0.05)).any()


def test_rank_correlation() -> None:
    scores = np.array([1.0, 2.0, 3.0])
    assert evaluation.rank_correlation(scores, scores**3) == pytest.approx(1)
    assert evaluation.rank_correlation(scores, -scores) == pytest.approx(-1)
    assert evaluation.rank_correlation(scores, np.ones(3)) is None


def test_robust_z_score() -> None:
    # The first feature has median 3 and a median distance of 1. The second one is constant.
    values = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0], [4.0, 5.0], [100.0, 5.0]])
    detector = evaluation.RobustZScore().fit(values)
    result = -detector.score_samples(np.array([[3.0, 5.0], [6.0, 9.0]]))
    assert result == pytest.approx([0, 3 / 1.4826])
    constant = evaluation.RobustZScore().fit(np.ones((3, 1)))
    assert constant.score_samples(np.array([[7.0]])) == pytest.approx([0])


@pytest.mark.skipif(load_brief(Paths()).label_column is None, reason="the project has no labels")
def test_random_baseline_shows_the_share_of_anomalies(finished_run: Paths, brief: Brief) -> None:
    test = {{ read.format("finished_run.test") }}
    recorded = read_json(finished_run.run_record)["metrics"]["test"]["baseline_random"]
    assert recorded["average_precision"] == pytest.approx(test[brief.label_column].mean())


def test_review_list_has_the_most_unusual_rows(finished_run: Paths, brief: Brief) -> None:
    rows = pd.read_csv(finished_run.review_list)
    assert list(rows.columns) == [*brief.id_columns, "score", "alert"]
    assert rows["score"].is_monotonic_decreasing
    fitted = model.load_model(finished_run.model).model
{% if cookiecutter.data_type == "tabular" %}
    scores = evaluation.anomaly_scores(fitted.pipeline, {{ read.format("finished_run.test") }})
{% else %}
    test = dataset.read_rows(finished_run.test, finished_run)
    scores = evaluation.anomaly_scores(fitted.pipeline, test)
{% endif %}
    assert rows["score"].iloc[0] == pytest.approx(scores.max())


@pytest.fixture(scope="module")
def unlabeled_project(
    finished_run: Paths, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Paths, Brief]:
    """A project whose brief names no label column."""
    paths = Paths(tmp_path_factory.mktemp("unlabeled"))
    for folder in ("configs", "data"):
        shutil.copytree(finished_run.root / folder, paths.root / folder)
    content = load_yaml(finished_run.brief)
    late = content["unavailable_at_prediction"]
    if content["label_column"]:
        late = [*late, content["label_column"]]
    content |= {
        "label_column": None,
        "unavailable_at_prediction": late,
        "primary_metric": "resample_stability",
        "minimum_score": None,
        "reviewer": "DEMO: head of {{ "payments" if cookiecutter.data_type == "tabular" else "operations" }}",
    }
    paths.brief.write_text(yaml.safe_dump(content), encoding="utf-8")
    return paths, load_brief(paths)


def test_without_labels_only_one_candidate_is_accepted(
    unlabeled_project: tuple[Paths, Brief],
) -> None:
    paths, _ = unlabeled_project
    settings = load_yaml(paths.training_config)
    first = settings["candidates"][0]
    settings["candidates"] = [first, first | {"name": "another"}]
    paths.training_config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    features.run(paths)
    with pytest.raises(ValueError, match="keep one entry in candidates"):
        train.run(paths)


def test_without_labels_nothing_is_claimed_to_be_right(
    unlabeled_project: tuple[Paths, Brief],
) -> None:
    paths, brief = unlabeled_project
    settings = load_yaml(paths.training_config)
    settings["candidates"] = settings["candidates"][:1]
{% if cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" %}
    # The stability check trains the network several times, so keep the training short.
    settings["candidates"][0]["params"]["max_epochs"] = 4
    rules = load_yaml(paths.evaluation_config) | {"stability_runs": 2}
    paths.evaluation_config.write_text(yaml.safe_dump(rules), encoding="utf-8")
{% endif %}
    paths.training_config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    features.run(paths)
    train.run(paths)
    evaluation.run(paths)
    record = read_json(paths.run_record)
    scores = record["metrics"]["test"]["model"]
    assert set(scores) == {"alert_rate", "seed_stability", "resample_stability"}
{% if cookiecutter.data_type == "tabular" or cookiecutter.framework == "sklearn" %}
    assert set(record["metrics"]["test"]) == {"model", "baseline_z_score"}
{% else %}
    baselines = {"baseline_z_score", "baseline_simple"}
    assert set(record["metrics"]["test"]) == {"model", *baselines}
{% endif %}
{% if cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" %}
    assert -1 <= scores["resample_stability"] <= 1
{% else %}
    assert 0.5 < scores["resample_stability"] <= 1
{% endif %}
    assert record["result"]["meets_minimum"] is None
    assert record["result"]["beats_baselines"] is None
    assert record["result"]["reviewer"] == brief.reviewer
    assert "known_anomalies" not in read_json(paths.error_analysis)["alerts"]
    assert len(pd.read_csv(paths.review_list)) > 0
