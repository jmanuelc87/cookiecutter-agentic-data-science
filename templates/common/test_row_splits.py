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
    pairs = [(train, test), *evaluation.fold_frames(train, brief, evaluation_config)]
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
