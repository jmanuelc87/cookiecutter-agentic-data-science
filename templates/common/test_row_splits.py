STRATEGIES = ["random", "group", "time"]


def with_strategy(frame: pd.DataFrame, brief: Brief, strategy: str) -> tuple[pd.DataFrame, Brief]:
    """Switch the split strategy, adding a group or time column."""
    rng = np.random.default_rng(0)
    if strategy == "random":
{% if cookiecutter.data_type == "tabular" %}
        frame = frame.drop(columns=brief.split.column) if brief.split.column else frame
        return frame, brief.model_copy(update={"split": SplitBrief(strategy="random")})
{% else %}
        changes: dict[str, Any] = {"split": SplitBrief(strategy="random"), "group_column": None}
        return frame, brief.model_copy(update=changes)
{% endif %}
    if strategy == "group":
        values: Any = rng.integers(0, 60, len(frame)).astype(str)
    else:
        days = pd.to_timedelta(rng.integers(0, 90, len(frame)), unit="D")
        values = (pd.Timestamp("2024-01-01") + days).strftime("%Y-%m-%d")
    split = SplitBrief.model_validate({"strategy": strategy, "column": "split_value"})
{% if cookiecutter.data_type == "tabular" %}
    return frame.assign(split_value=values), brief.model_copy(update={"split": split})
{% else %}
    # With a time split, a group column would need groups that end before the others start.
    changes = {"split": split, "group_column": "split_value" if strategy == "group" else None}
    return frame.assign(split_value=values), brief.model_copy(update=changes)
{% endif %}


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_no_row_or_group_is_shared_and_time_moves_forward(
    strategy: str, frame: pd.DataFrame, brief: Brief, evaluation_config: EvaluationConfig
) -> None:
    frame, brief = with_strategy(frame, brief, strategy)
    train, test = evaluation.split_frame(frame, brief, evaluation_config)
    pairs = [(train, test), *evaluation.fold_frames(train, brief, evaluation_config)]
    assert len(train) + len(test) == len(frame)
{% if cookiecutter.data_type == "tabular" %}
    assert len(pairs) == evaluation_config.cv_folds + 1
{% else %}
    assert len(pairs) == 2
{% endif %}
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
{% if cookiecutter.data_type != "tabular" %}


def test_cross_validation_can_be_used_for_small_datasets(
    frame: pd.DataFrame, brief: Brief, evaluation_config: EvaluationConfig
) -> None:
    config = evaluation_config.model_copy(update={"model_selection": "cross_validation"})
    folds = list(evaluation.fold_frames(frame, brief, config))
    assert len(folds) == config.cv_folds
    held_out = pd.concat([validation for _, validation in folds])
    assert sorted(held_out["sample_id"]) == sorted(frame["sample_id"])


@pytest.mark.parametrize("column", ["content_sha256", "group"])
def test_the_same_content_or_group_in_two_splits_is_detected(
    column: str, frame: pd.DataFrame, brief: Brief, evaluation_config: EvaluationConfig
) -> None:
    train, test = evaluation.split_frame(frame, brief, evaluation_config)
    evaluation.check_no_leakage(train, test, brief)
    if column == "group":
        column = str(brief.group_column or "session")
        brief = brief.model_copy(update={"group_column": column})
        train, test = train.assign(**{column: "a"}), test.assign(**{column: "b"})
    copied = train[column].iloc[0]
    leaked = test.head(1).assign(sample_id="new", **{column: copied})
    with pytest.raises(evaluation.LeakageError):
        evaluation.check_no_leakage(train, pd.concat([test, leaked]), brief)


def test_near_duplicates_in_two_splits_cause_a_warning(
    frame: pd.DataFrame, brief: Brief, caplog: pytest.LogCaptureFixture
) -> None:
    train = frame.head(3).assign(fingerprint=["f0" * 8, "3c" * 8, ""])
    test = frame.tail(4).assign(fingerprint=["55" * 8, "f0" * 8, "f0" * 8, ""])
    assert evaluation.warn_about_near_duplicates(train, test) == 2
    assert "2 test samples are near-duplicates" in caplog.text
{% endif %}
