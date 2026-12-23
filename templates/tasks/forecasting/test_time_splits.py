
def raw_series(brief: Brief, count: int) -> pd.DataFrame:
    """Validated synthetic data of the first series."""
    raw = dataset.validate_schema(dataset.make_synthetic_data(), brief)
    names = evaluation.series_names(raw, brief)
    return raw[names.isin(names.unique()[:count])].reset_index(drop=True)


def labeled_rows(raw: pd.DataFrame, brief: Brief) -> pd.DataFrame:
    return features.build_features(raw, brief).dropna(subset=brief.target_column)


@pytest.mark.parametrize("count", [1, 3])
def test_all_series_share_every_cutoff(
    count: int, brief: Brief, evaluation_config: EvaluationConfig
) -> None:
    clean = raw_series(brief, count)
    # One series starts later, so row numbers and times do not match.
    frame = labeled_rows(clean.drop(index=range(25)), brief)
    train, test = evaluation.split_frame(frame, brief, evaluation_config)
    folds = list(evaluation.fold_frames(train, brief, evaluation_config))
    assert len(folds) == evaluation_config.cv_folds
    cutoffs = []
    for past, future in [*folds, (train, test)]:
        names = evaluation.series_names(past, brief), evaluation.series_names(future, brief)
        last = evaluation.times_of(past, brief.time_column).groupby(names[0]).max()
        first = evaluation.times_of(future, "origin").groupby(names[1]).min()
        assert set(last) == set(first) and len(set(last)) == 1
        assert set(last.index) == set(first.index)
        assert set(future.groupby([names[1], "origin"]).size()) == {brief.horizon}
        cutoffs.append(last.iloc[0])
    assert cutoffs == sorted(set(cutoffs))


def test_test_set_has_at_least_one_horizon(
    frame: pd.DataFrame, brief: Brief, evaluation_config: EvaluationConfig
) -> None:
    config = evaluation_config.model_copy(update={"test_size": 0.001})
    _, test = evaluation.split_frame(frame, brief, config)
    assert set(test["step"]) == set(range(1, brief.horizon + 1))
    assert test[brief.time_column].max() == frame[brief.time_column].max()


def test_short_series_cannot_be_backtested(
    brief: Brief, evaluation_config: EvaluationConfig
) -> None:
    periods = features.history_needed(brief) + 3 * brief.horizon
    frame = labeled_rows(raw_series(brief, 1).tail(periods), brief)
    train, _ = evaluation.split_frame(frame, brief, evaluation_config)
    with pytest.raises(ValueError, match="the series are too short for"):
        list(evaluation.fold_frames(train, brief, evaluation_config))


@pytest.mark.parametrize("leak", ["test rows", "different cutoffs", "origin after target"])
def test_introduced_leakage_is_detected(
    leak: str, frame: pd.DataFrame, brief: Brief, evaluation_config: EvaluationConfig
) -> None:
    train, test = evaluation.split_frame(frame, brief, evaluation_config)
    if leak == "test rows":
        train = pd.concat([train, test.head(1)])
    elif leak == "different cutoffs":
        # One series is trained for more periods than the others.
        names, times = evaluation.series_names(frame, brief), frame[brief.time_column]
        later = np.sort(times[times > train[brief.time_column].max()].unique())[:3]
        train = pd.concat([train, frame[(names == names.iloc[0]) & times.isin(later)]])
    else:
        train = train.assign(origin=train[brief.time_column])
    with pytest.raises(evaluation.LeakageError):
        evaluation.check_no_leakage(train, test, brief)
