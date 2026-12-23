def first_series(brief: Brief, count: int = 1) -> pd.DataFrame:
    """Synthetic raw data of the first series, sorted by time."""
    raw = dataset.make_synthetic_data()
    names = evaluation.series_names(raw, brief)
    return raw[names.isin(names.unique()[:count])].reset_index(drop=True)


def test_every_series_gets_one_row_per_origin_and_step(brief: Brief) -> None:
    clean = dataset.validate_schema(dataset.make_synthetic_data(), brief)
    rows = features.build_features(clean, brief)
    periods = evaluation.series_names(clean, brief).value_counts()
    expected = (periods - features.history_needed(brief) + 1) * brief.horizon
    actual = evaluation.series_names(rows, brief).value_counts()
    assert actual.to_dict() == expected.to_dict()


def test_one_series_without_an_id_gives_the_same_rows(brief: Brief) -> None:
    raw = first_series(brief)
    single = brief.model_copy(update={"series_id_columns": []})
    alone = features.build_features(dataset.validate_schema(raw, single), single)
    named = features.build_features(dataset.validate_schema(raw, brief), brief)
    pd.testing.assert_frame_equal(
        alone[named.columns.drop(brief.series_id_columns)],
        named.drop(columns=brief.series_id_columns),
    )


def test_features_match_values_calculated_by_hand(brief: Brief) -> None:
    raw = first_series(brief)
    values = np.arange(len(raw), dtype=float) ** 1.1
    rows = features.build_features(raw.assign(**{brief.target_column: values}), brief)
    origin, step = features.history_needed(brief) + 6, min(3, brief.horizon)
    times = dataset.parse_times(raw[brief.time_column], brief)
    row = rows[(rows["origin"] == times[origin]) & (rows["step"] == step)].iloc[0]
    window = values[origin - features.WINDOW + 1 : origin + 1]
    assert row["level"] == pytest.approx(window.mean())
    assert row["scale"] == pytest.approx(window.std())

    def actual(name: str) -> float:
        return float(row[name] * row["scale"] + row["level"])

    assert actual("lag_0") == pytest.approx(values[origin])
    assert actual(f"lag_{features.WINDOW - 1}") == pytest.approx(window[0])
    if season := brief.seasonal_period:
        # The latest known period at the same point of the season.
        same_point = [i for i in range(origin + 1) if (origin + step - i) % season == 0]
        assert actual("seasonal_lag") == pytest.approx(values[same_point[-1]])
    assert row[brief.target_column] == pytest.approx(values[origin + step])
    assert row[brief.time_column] == times[origin + step]
    for name in brief.known_in_advance:
        assert row[f"{name}_at_target"] == raw[name][origin + step]


def test_constant_series_can_be_forecast(brief: Brief) -> None:
    raw = first_series(brief).assign(**{brief.target_column: 0.0})
    rows = features.build_features(raw, brief)
    assert (rows["scale"] == 1).all()
    assert (rows[[f"lag_{i}" for i in range(features.WINDOW)]] == 0).all().all()


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("gap", "1 series have 2 missing periods"),
        ("duplicate", "duplicate"),
        ("same time in another time zone", "1 duplicate timestamps"),
        ("irregular", "1 timestamps do not fit the frequency"),
        ("not a time", "values that are not times"),
    ],
)
def test_problems_in_time_are_reported(problem: str, message: str, brief: Brief) -> None:
    raw, time = first_series(brief, count=2), brief.time_column
    times = dataset.parse_times(raw[time], brief)
    raw[time] = [moment.isoformat() for moment in times]
    if problem == "gap":
        raw = raw.drop(index=[20, 21])
    elif problem == "duplicate":
        raw = pd.concat([raw, raw.iloc[[20]]])
    elif problem == "same time in another time zone":
        elsewhere = times[20].tz_convert("Etc/GMT+11").isoformat()
        raw = pd.concat([raw, raw.iloc[[20]].assign(**{time: elsewhere})])
    elif problem == "irregular":
        raw.loc[20, time] = (times[20] + pd.Timedelta(seconds=7)).isoformat()
    else:
        raw.loc[20, time] = "someday"
    with pytest.raises(dataset.SchemaError, match=message) as caught:
        dataset.validate_schema(raw, brief)
    assert "someday" not in str(caught.value)


def test_series_that_is_too_short_is_reported(brief: Brief) -> None:
    raw = dataset.make_synthetic_data()
    names = evaluation.series_names(raw, brief)
    is_first = names == names.iloc[0]
    # The series starts late. That is allowed, but too little history remains.
    recent = is_first[is_first].index[-(features.history_needed(brief) - 1) :]
    clean = dataset.validate_schema(raw[~is_first | raw.index.isin(recent)], brief)
    with pytest.raises(ValueError, match="1 series have too little history"):
        features.build_features(clean, brief)


def test_prediction_needs_complete_input(brief: Brief) -> None:
    batch = dataset.make_scoring_data(brief)
    dataset.validate_schema(batch, brief, for_prediction=True)
    future = dataset.is_future(batch, brief)
    for name in brief.known_in_advance:
        with pytest.raises(dataset.SchemaError, match="lack rows for the next"):
            dataset.validate_schema(batch[~future], brief, for_prediction=True)
        unknown = batch.assign(**{name: batch[name].mask(future)})
        with pytest.raises(dataset.SchemaError, match=f"{name} has [0-9]+ missing"):
            dataset.validate_schema(unknown, brief, for_prediction=True)


def test_every_series_must_reach_the_last_period(brief: Brief) -> None:
    raw = dataset.make_synthetic_data()
    names = evaluation.series_names(raw, brief)
    if names.nunique() == 1:
        pytest.skip("the project has one series")
    last_row = names[names == names.iloc[0]].index[-1]
    batch = raw.drop(index=last_row).drop(columns=brief.unavailable_at_prediction)
    without_plans = brief.model_copy(update={"known_in_advance": []})
    with pytest.raises(dataset.SchemaError, match="1 series end before the last period"):
        dataset.validate_schema(batch, without_plans, for_prediction=True)


def test_clock_changes(brief: Brief) -> None:
    madrid = brief.model_copy(update={"time_zone": "Europe/Madrid", "frequency": "h"})
    hours = pd.date_range("2024-10-26", "2024-10-28", freq="h", tz="Europe/Madrid")
    with_offset = pd.Series([hour.isoformat() for hour in hours])
    assert list(dataset.parse_times(with_offset, madrid)) == list(hours)
    without_offset = pd.Series(hours.tz_localize(None).astype(str))
    with pytest.raises(dataset.SchemaError, match="UTC offset"):
        dataset.parse_times(without_offset, madrid)
