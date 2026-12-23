{% set input, output = cookiecutter.input_resource, cookiecutter.output_resource %}
{% set pair = cookiecutter.__r2r_pair %}
{% set aligned = pair in ["I2I", "A2A"] %}
{% set pretrained = pair in ["T2T", "I2T", "A2T", "T2I"] %}
"""PROTECTED: rules about leakage, wrong inputs, copies and consent. Never weaken or skip them."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from {{ cookiecutter.__module_name }} import evaluation
from {{ cookiecutter.__module_name }}.brief import Brief, SplitBrief
from {{ cookiecutter.__module_name }}.config import EvaluationConfig, Paths, TrainingConfig, read_json
from {{ cookiecutter.__module_name }}.dataset import load_contents

STRATEGIES = ["random", "group", "time"]


def with_strategy(frame: pd.DataFrame, brief: Brief, strategy: str) -> tuple[pd.DataFrame, Brief]:
    """Switch the split strategy, adding a group or time column."""
    rng = np.random.default_rng(0)
    column = None if strategy == "random" else "split_value"
    if strategy == "group":
        frame = frame.assign(split_value=rng.integers(0, 40, len(frame)).astype(str))
    if strategy == "time":
        days = pd.to_timedelta(rng.integers(0, 90, len(frame)), unit="D")
        frame = frame.assign(split_value=(pd.Timestamp("2024-01-01") + days).strftime("%Y-%m-%d"))
    split = SplitBrief.model_validate({"strategy": strategy, "column": column})
    changes = {"split": split, "group_column": column if strategy == "group" else None}
    return frame, brief.model_copy(update=changes)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_connected_pairs_stay_together(
    strategy: str, frame: pd.DataFrame, brief: Brief, evaluation_config: EvaluationConfig
) -> None:
    frame, brief = with_strategy(frame, brief, strategy)
    # Pairs 0 and 1 have the same input, 1 and 2 the same output. So 0 and 2 belong together too.
    frame = frame.copy()
    for column, first, second in (
        ("input_id", 0, 1),
        ("input_sha256", 0, 1),
        ("output_sha256", 1, 2),
    ):
        frame.loc[frame.index[second], column] = str(frame[column].iloc[first])
    parts = evaluation.split_frame(frame, brief, evaluation_config)
    connected = set(frame["pair_id"].head(3))
    found = [connected & set(rows["pair_id"]) for rows in parts.values()]
    assert sorted(map(len, found))[-1] in (0, 3)
    if strategy != "time":
        assert sum(map(len, parts.values())) == len(frame)
    names = ["input_sha256", "output_sha256"] + (["split_value"] if strategy == "group" else [])
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        for name in names:
            assert not set(parts[left][name]) & set(parts[right][name])
        if strategy == "time":
            assert parts[left]["split_value"].max() < parts[right]["split_value"].min()


@pytest.mark.parametrize("column", ["pair_id", "input_id", "input_sha256", "output_sha256"])
def test_the_same_input_or_output_in_two_splits_is_detected(
    column: str, frame: pd.DataFrame, brief: Brief, evaluation_config: EvaluationConfig
) -> None:
    parts = evaluation.split_frame(frame, brief, evaluation_config)
    leaked = parts["test"].head(1).assign(**{column: parts["train"][column].iloc[0]})
    parts["test"] = pd.concat([parts["test"].tail(-1), leaked])
    with pytest.raises(evaluation.LeakageError, match=column):
        evaluation.check_no_leakage(parts, brief)


@pytest.fixture(scope="module")
def samples(frame: pd.DataFrame, training_config: TrainingConfig) -> evaluation.Samples:
    limits = training_config.preprocessing
    return evaluation.choose_samples(frame.tail(40), limits, number=40, seed=0)


def test_a_model_that_ignores_its_input_is_detected(
    samples: evaluation.Samples, brief: Brief, training_config: TrainingConfig
) -> None:
    limits, metric = training_config.preprocessing, evaluation.selection_metric(brief)

    def check(right: list[Any], wrong: list[Any]) -> dict[str, Any]:
        scores = [evaluation.score_outputs(made, samples, brief, limits) for made in (right, wrong)]
        return evaluation.wrong_input_check(scores[0], scores[1], metric)

    perfect = [rights[0] for rights in samples.references]
    assert check(perfect, [*perfect[1:], perfect[0]])["uses_input"]
    # Good outputs that have nothing to do with the input: the same ones whatever it receives.
    others = [*perfect[7:], *perfect[:7]]
    assert not check(others, others)["uses_input"]
    assert not check(others, [*perfect[11:], *perfect[:11]])["uses_input"]


def test_a_model_that_returns_training_outputs_is_detected(
    frame: pd.DataFrame,
    samples: evaluation.Samples,
    training_config: TrainingConfig,
    evaluation_config: EvaluationConfig,
) -> None:
    limits, train = training_config.preprocessing, frame.head(80)
    copied, limit = load_contents(train.head(2), "output", limits), evaluation_config.copying_limit
    outputs = [*copied, {{ '"something else"' if output == "text" else "np.zeros_like(copied[0])" }}]
    found = evaluation.copying_check(outputs, ["a", "b", "c"], train, limits, limit)
    assert found["checked"] == 3
    assert [copy["input_id"] for copy in found["copies"]] == ["a", "b"]
    assert [copy["training_pair_id"] for copy in found["copies"]] == list(train["pair_id"].head(2))


def test_every_run_reports_baselines_and_checks(finished_run: Paths, brief: Brief) -> None:
    # `finished_run` hides the test set during training, so training cannot read it.
    record = read_json(finished_run.run_record)
    scores = record["metrics"]["test"]
    expected = {"model", "wrong_inputs", "baseline_nearest_input"}
{% if input == output %}
    expected.add("baseline_unchanged_input")
{% endif %}
    assert set(scores) == expected
    assert record["task"] == "r2r" and record["pair"] == "{{ pair }}"
    assert record["primary_metric"] == brief.primary_metric
    assert set(record["metric_explanations"]) == set(scores["model"])
    assert set(record["checks"]) == {"wrong_input", "copying"}
    assert record["checks"]["copying"]["checked"] == record["evaluated_inputs"]
    assert set(record["config"]) == {"training", "evaluation", "brief"}
    assert len(record["data"]["sha256"]) == 64
    assert record["tracking"]["run_id"] and record["tracking"]["evaluation_run_id"]
    assert set(record["git"]) == {"commit", "uncommitted_changes"}
    assert set(record["result"]) >= {"score", "meets_minimum", "beats_baselines", "uses_input"}
