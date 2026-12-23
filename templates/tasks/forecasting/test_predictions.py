def test_prediction_from_raw_rows_matches_the_evaluated_rows(
    finished_run: Paths, brief: Brief
) -> None:
    bundle = model.load_model(finished_run.model)
    test = pd.read_csv(finished_run.test)
    origins = evaluation.times_of(test, "origin")
    last = test[origins == origins.max()].reset_index(drop=True)
    # Hide the final periods, as if they were still unknown.
    raw = dataset.make_synthetic_data().drop(columns=brief.unavailable_at_prediction)
    unknown = dataset.parse_times(raw[brief.time_column], brief) > origins.max()
    raw[brief.target_column] = raw[brief.target_column].mask(unknown)
    if not brief.known_in_advance:
        raw = raw[~unknown]
    batch = dataset.validate_schema(raw, brief, for_prediction=True)
    actual = model.predict_rows(bundle, batch, brief)
    np.testing.assert_allclose(actual["prediction"], evaluation.forecast(bundle.model, last, brief))


def test_predict_step_continues_every_series(finished_run: Paths, brief: Brief) -> None:
    predict.run(finished_run)
    result = pd.read_csv(finished_run.predictions)
    ids, time = brief.series_id_columns, brief.time_column
    assert list(result.columns) == [*ids, "origin", time, "step", "prediction"]
    batch = dataset.make_scoring_data(brief)
    known = batch[~dataset.is_future(batch, brief)]
    last = dataset.parse_times(known[time], brief).max()
    expected = pd.date_range(last, periods=brief.horizon + 1, freq=brief.frequency)[1:]
    names = evaluation.series_names(result, brief)
    assert set(names) == set(evaluation.series_names(batch, brief))
    for _, series in result.groupby(names):
        assert list(series["step"]) == list(range(1, brief.horizon + 1))
        assert set(evaluation.times_of(series, "origin")) == {last}
        assert list(evaluation.times_of(series, time)) == list(expected)
    assert result["prediction"].notna().all()


def test_prediction_fails_with_too_little_history(finished_run: Paths, brief: Brief) -> None:
    batch = dataset.make_scoring_data(brief)
    times = dataset.parse_times(batch[brief.time_column], brief)
    known = np.sort(times[~dataset.is_future(batch, brief)].unique())
    recent = batch[times >= known[-5]]
    clean = dataset.validate_schema(recent, brief, for_prediction=True)
    with pytest.raises(ValueError, match="series have too little history"):
        model.predict_rows(model.load_model(finished_run.model), clean, brief)
