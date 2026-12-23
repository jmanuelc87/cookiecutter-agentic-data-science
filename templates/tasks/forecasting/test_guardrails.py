@pytest.mark.parametrize("use_plans", [True, False])
def test_features_use_nothing_from_after_the_origin(use_plans: bool, brief: Brief) -> None:
    known = brief.known_in_advance if use_plans else []
    brief = brief.model_copy(update={"known_in_advance": known})
    raw = raw_series(brief, 2)
    times = dataset.parse_times(raw[brief.time_column], brief)
    origin = np.sort(times.unique())[-3 * brief.horizon]
    later = times > origin
    changed = raw.copy()
    # Everything that is unknown at the origin gets another value.
    for name in raw.columns.drop([*brief.id_columns, *known]):
        is_number = pd.api.types.is_numeric_dtype(raw[name])
        other = raw[name] * 3 + 100 if is_number else raw[name].astype(str) + "?"
        changed[name] = raw[name].where(~later, other)

    def inputs(data: pd.DataFrame) -> pd.DataFrame:
        rows = features.build_features(data, brief)
        return rows[rows["origin"] <= origin].drop(columns=brief.target_column)

    assert not changed.equals(raw)
    assert (inputs(raw)["origin"] == origin).any()
    pd.testing.assert_frame_equal(inputs(raw), inputs(changed))


def test_columns_not_known_in_advance_are_taken_at_the_origin(brief: Brief) -> None:
    unknown = brief.model_copy(update={"known_in_advance": []})
    rows = features.build_features(raw_series(brief, 1), unknown)
    assert not [name for name in rows if str(name).endswith("_at_target")]
    for name in brief.known_in_advance:
        assert (rows.groupby("origin")[f"{name}_at_origin"].nunique() <= 1).all()


def test_scale_for_mase_uses_training_rows_only(
    finished_run: Paths, brief: Brief, evaluation_config: EvaluationConfig
) -> None:
    fitted = model.load_model(finished_run.model).model
    # The evaluate step must use the saved scale, not measure it again on the test set.
    recorded = read_json(finished_run.run_record)["metrics"]["test"]["model"]
    test = pd.read_csv(finished_run.test)
    assert recorded == pytest.approx(evaluation.score_model(fitted, test, brief, evaluation_config))
    scales = fitted.settings["mase_scale"]
    train, raw = pd.read_csv(finished_run.train), dataset.make_synthetic_data()
    raw["time"] = dataset.parse_times(raw[brief.time_column], brief)
    season = brief.seasonal_period or 1
    assert set(scales) == set(evaluation.series_names(raw, brief))
    for name, scale in scales.items():
        rows = train[evaluation.series_names(train, brief) == name]
        times = evaluation.times_of(rows, brief.time_column)
        series = raw[evaluation.series_names(raw, brief) == name].sort_values("time")
        chosen = series["time"].between(times.min(), times.max())
        values = series.loc[chosen, brief.target_column].to_numpy()
        assert scale == pytest.approx(np.abs(values[season:] - values[:-season]).mean())
