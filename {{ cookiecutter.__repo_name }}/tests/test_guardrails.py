"""PROTECTED: leakage, test set and baseline rules. Never weaken or skip these tests."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from {{ cookiecutter.__module_name }} import evaluation, features
from {{ cookiecutter.__module_name }}.brief import Brief, SplitBrief
from {{ cookiecutter.__module_name }}.config import (
    EvaluationConfig,
    Paths,
    TrainingConfig,
    read_json,
)
from {{ cookiecutter.__module_name }}.modeling import model

STRATEGIES = ["random", "group", "time"]


def with_strategy(frame: pd.DataFrame, brief: Brief, strategy: str) -> tuple[pd.DataFrame, Brief]:
    """Switch the split strategy, adding a group or time column."""
    rng = np.random.default_rng(0)
    if strategy == "random":
        frame = frame.drop(columns=brief.split.column) if brief.split.column else frame
        return frame, brief.model_copy(update={"split": SplitBrief(strategy="random")})
    if strategy == "group":
        values: Any = rng.integers(0, 60, len(frame)).astype(str)
    else:
        days = pd.to_timedelta(rng.integers(0, 90, len(frame)), unit="D")
        values = (pd.Timestamp("2024-01-01") + days).strftime("%Y-%m-%d")
    split = SplitBrief.model_validate({"strategy": strategy, "column": "split_value"})
    return frame.assign(split_value=values), brief.model_copy(update={"split": split})


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_no_row_or_group_is_shared_and_time_moves_forward(
    strategy: str, frame: pd.DataFrame, brief: Brief, evaluation_config: EvaluationConfig
) -> None:
    frame, brief = with_strategy(frame, brief, strategy)
    train, test = evaluation.split_frame(frame, brief, evaluation_config)
    folds = evaluation.cv_indices(
        strategy,
        train[brief.target_column],
        evaluation.split_values(train, brief),
        folds=evaluation_config.cv_folds,
        seed=0,
    )
    pairs = [(train, test), *((train.iloc[a], train.iloc[b]) for a, b in folds)]
    assert len(train) + len(test) == len(frame)
    assert len(pairs) == evaluation_config.cv_folds + 1
    for left, right in pairs:
        ids = brief.id_columns
        assert not set(left[ids].agg(tuple, axis=1)) & set(right[ids].agg(tuple, axis=1))
        if strategy == "group":
            assert not set(left["split_value"]) & set(right["split_value"])
        if strategy == "time":
            assert left["split_value"].max() < right["split_value"].min()


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_introduced_leakage_is_detected(
    strategy: str, frame: pd.DataFrame, brief: Brief, evaluation_config: EvaluationConfig
) -> None:
    frame, brief = with_strategy(frame, brief, strategy)
    train, test = evaluation.split_frame(frame, brief, evaluation_config)
    leaked = test.head(1)
    if strategy == "group":
        leaked = leaked.assign(**{name: "new" for name in brief.id_columns})
    if strategy == "time":
        leaked = leaked.assign(
            split_value="2099-01-01", **{name: "new" for name in brief.id_columns}
        )
    with pytest.raises(evaluation.LeakageError):
        evaluation.check_no_leakage(pd.concat([train, leaked]), test, brief)


def test_preprocessing_and_model_see_only_the_training_rows_of_each_fold(
    frame: pd.DataFrame,
    brief: Brief,
    evaluation_config: EvaluationConfig,
    training_config: TrainingConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fitted: list[set[int]] = []
    scored: list[set[int]] = []
    build, score = model.build_preprocessor, evaluation.score_model

    def recording_preprocessor(inputs: pd.DataFrame) -> Any:
        preprocessor: Any = build(inputs)
        fit_transform = preprocessor.fit_transform

        def record(rows: pd.DataFrame, *arguments: Any, **options: Any) -> Any:
            fitted.append(set(rows.index))
            return fit_transform(rows, *arguments, **options)

        preprocessor.fit_transform = record
        return preprocessor

    def recording_score(fold_model: Any, rows: pd.DataFrame, *arguments: Any) -> dict[str, float]:
        scored.append(set(rows.index))
        return score(fold_model, rows, *arguments)

    monkeypatch.setattr(model, "build_preprocessor", recording_preprocessor)
    monkeypatch.setattr(evaluation, "score_model", recording_score)

    def fit(rows: pd.DataFrame) -> Any:
        estimator = model.build_estimator(training_config.candidates[0], training_config)
        return model.fit_estimator(estimator, rows, brief)

    train, test = evaluation.split_frame(frame, brief, evaluation_config)
    evaluation.cross_validate(fit, train, brief, evaluation_config)
    assert len(fitted) == len(scored) == evaluation_config.cv_folds
    for fit_rows, validation_rows in zip(fitted, scored, strict=True):
        assert fit_rows and validation_rows
        assert not fit_rows & validation_rows
        assert not (fit_rows | validation_rows) & set(test.index)


def test_target_ids_and_late_columns_are_not_features(frame: pd.DataFrame, brief: Brief) -> None:
    assert not set(features.feature_columns(frame, brief)) & brief.non_feature_columns


def test_every_run_reports_baselines_and_is_complete(finished_run: Paths, brief: Brief) -> None:
    # `finished_run` hides the test set during training, so training cannot read it.
    record = read_json(finished_run.run_record)
    expected = {"model", *evaluation.baseline_estimators()}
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
