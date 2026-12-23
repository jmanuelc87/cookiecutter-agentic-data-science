{% set read = "pd.read_csv({})" if cookiecutter.data_type == "tabular" else "dataset.read_rows({}, finished_run)" %}
"""PROTECTED: metrics, groups and baseline, checked against values calculated by hand."""

from typing import get_args

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score

from {{ cookiecutter.__module_name }} import brief as brief_module
from {{ cookiecutter.__module_name }} import dataset, evaluation, {% if cookiecutter.data_type == "tabular" %}features, {% endif %}plots
from {{ cookiecutter.__module_name }}.brief import Brief
from {{ cookiecutter.__module_name }}.config import EvaluationConfig, Paths, {% if cookiecutter.data_type != "tabular" %}load_evaluation_config, {% endif %}read_json
from {{ cookiecutter.__module_name }}.modeling import model

{% include "common/test_metric_rules.py" %}


def test_metrics(evaluation_config: EvaluationConfig) -> None:
    values = np.array([[0.0], [2.0], [10.0], [12.0]])
    result = evaluation.compute_metrics(values, np.array([1, 1, 2, 2]), evaluation_config)
    # Silhouette of the outer rows: (11 - 2) / 11, of the inner rows: (9 - 2) / 9.
    # Davies-Bouldin: both groups have a mean distance of 1, and the centers are 10 apart.
    assert result == pytest.approx(
        {"silhouette": (9 / 11 + 7 / 9) / 2, "davies_bouldin": 0.2, "smallest_group": 0.5}
    )


@pytest.mark.parametrize("groups", [[1, 1, 1], [1, 2, 3]])
def test_undefined_metrics(groups: list[int], evaluation_config: EvaluationConfig) -> None:
    values = np.zeros((3, 1))
    result = evaluation.compute_metrics(values, np.array(groups), evaluation_config)
    assert result["silhouette"] is None and result["davies_bouldin"] is None


def test_silhouette_uses_a_sample_of_large_data(
    evaluation_config: EvaluationConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows: list[int] = []

    def record(values: np.ndarray, groups: np.ndarray) -> float:
        rows.append(len(values))
        return 0.5

    monkeypatch.setattr(evaluation, "silhouette_score", record)
    values = np.random.default_rng(0).normal(size=(500, 2))
    config = evaluation_config.model_copy(update={"silhouette_rows": 100})
    evaluation.compute_metrics(values, (values[:, 0] > 0).astype(int), config)
    assert rows == [100]


def test_groups_are_numbered_from_largest_to_smallest() -> None:
    values = np.array([[0.0]] * 2 + [[5.0]] * 4 + [[9.0]] * 3)
    centers = evaluation.group_centers(KMeans(3, n_init=5, random_state=0).fit(values), values)
    assert centers.ravel().tolist() == [5, 9, 0]
    position, distance = evaluation.nearest_center(np.array([[1.0], [8.0]]), centers)
    assert position.tolist() == [2, 1] and distance.tolist() == [1, 1]


def test_saved_groups_are_ordered_by_size(finished_run: Paths) -> None:
    profiles = model.load_model(finished_run.model).model.settings["profiles"]
    assert [profile["group"] for profile in profiles] == list(range(1, len(profiles) + 1))
    rows = [profile["rows"] for profile in profiles]
    assert rows == sorted(rows, reverse=True)
    table = finished_run.group_profiles.read_text(encoding="utf-8").splitlines()
    assert [int(line.split("|")[2]) for line in table[7:]] == rows


{% if cookiecutter.data_type == "tabular" %}
def test_true_groups_are_found(finished_run: Paths, brief: Brief) -> None:
{% else %}
def test_true_groups_are_found(finished_run: Paths, frame: pd.DataFrame) -> None:
{% endif %}
{% if cookiecutter.data_type == "tabular" %}
    raw = dataset.make_synthetic_data()
    fitted = model.load_model(finished_run.model).model
    groups, _ = evaluation.assign_groups(fitted, features.build_features(raw))
{% else %}
    fitted = model.load_model(finished_run.model).model
    groups, _ = evaluation.assign_groups(fitted, frame)
{% endif %}
    expected = dataset.synthetic_groups(dataset.DEMO_ROWS, dataset.DEMO_SEED)
    assert adjusted_rand_score(expected, groups) > 0.9
    assert read_json(finished_run.run_record)["result"]["evidence_of_groups"] == "clear"


{% if cookiecutter.data_type == "tabular" %}
def test_data_without_groups_gives_little_evidence(
    frame: pd.DataFrame, brief: Brief, evaluation_config: EvaluationConfig
) -> None:
    shuffled = evaluation.ColumnShuffler(seed=3).fit(frame).transform(frame)
    assert set(shuffled.columns) == set(frame.columns)
    for name in brief.features:
        pd.testing.assert_series_equal(
            shuffled[name].value_counts().sort_index(), frame[name].value_counts().sort_index()
        )
    selected = KMeans(4, n_init=5, random_state=0)
    baseline = evaluation.baseline_estimators(selected, brief)["baseline_shuffled"]
    metrics = {}
    for name, estimator in (("model", selected), ("baseline_shuffled", baseline)):

        def fit(rows: pd.DataFrame, estimator: object = estimator) -> evaluation.Pipeline:
            return model.fit_estimator(estimator, rows, brief)

        fitted = evaluation.finish_model(fit, shuffled, brief, evaluation_config)
        metrics[name] = evaluation.score_model(fitted, shuffled, brief, evaluation_config)
    assert evaluation.evidence_of_groups(metrics, evaluation_config) == "little"
{% else %}
def test_shuffled_values_give_little_evidence(finished_run: Paths) -> None:
    fitted = model.load_model(finished_run.model).model
    train = {{ read.format("finished_run.train") }}
    values = evaluation.transform(fitted.pipeline, train)
    shuffled = evaluation.ColumnShuffler(seed=3).fit(values).transform(values)
    np.testing.assert_array_equal(np.sort(shuffled, axis=0), np.sort(values, axis=0))
    config = load_evaluation_config(finished_run)
    metrics = {}
    for name, seed in (("model", 3), ("baseline_shuffled", 4)):
        rows = evaluation.ColumnShuffler(seed=seed).fit(values).transform(values)
        groups = KMeans(4, n_init=5, random_state=0).fit_predict(rows)
        metrics[name] = evaluation.compute_metrics(rows, groups, config)
    assert evaluation.evidence_of_groups(metrics, config) == "little"
{% endif %}


def test_groups_that_are_too_small_are_not_scored(
    finished_run: Paths, brief: Brief, evaluation_config: EvaluationConfig
) -> None:
    fitted = model.load_model(finished_run.model).model
    test = {{ read.format("finished_run.test") }}
    smallest = min(profile["share"] for profile in fitted.settings["profiles"])
    strict = brief.model_copy(update={"minimum_group_size": smallest + 0.01})
    result = evaluation.score_model(fitted, test, strict, evaluation_config)
    assert set(result) == set(evaluation.METRICS)
    assert set(result.values()) == {None}


def test_models_that_cannot_assign_new_rows_are_rejected(frame: pd.DataFrame, brief: Brief) -> None:
    with pytest.raises(ValueError, match="DBSCAN cannot assign new rows"):
        model.fit_estimator(DBSCAN(), frame, brief)
    without = brief.model_copy(update={"assign_new_rows": False})
    model.fit_estimator(DBSCAN(), frame, without)


def test_profiles_hide_groups_with_very_few_rows() -> None:
    frame = pd.DataFrame({"value": [1.0, 2.0, 3.0, 4.0, 5.0, 100.0], "kind": list("aaabbc")})
    profiles = evaluation.group_profiles(frame, np.array([1, 1, 1, 1, 1, 2]), ["value", "kind"])
    assert profiles[0]["value"] == 3 and profiles[0]["kind"] == "a"
    assert profiles[1]["value"] is None and profiles[1]["kind"] is None


def test_error_analysis_compares_training_and_test_rows(finished_run: Paths, brief: Brief) -> None:
    test = {{ read.format("finished_run.test") }}
    fitted = model.load_model(finished_run.model).model
    result = plots.error_analysis(fitted, test, brief)["by_group"]
    assert sum(row["test_rows"] for row in result) == len(test)
    assert sum(row["training_share"] for row in result) == pytest.approx(1)
