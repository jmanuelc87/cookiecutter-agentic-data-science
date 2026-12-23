{% set read = "pd.read_csv({})" if cookiecutter.data_type == "tabular" else "dataset.read_rows({}, finished_run)" %}
{% if cookiecutter.data_type == "tabular" %}
def test_an_id_is_never_accepted_as_a_feature(frame: pd.DataFrame, brief: Brief) -> None:
    changed = brief.model_copy(update={"features": [*brief.features, *brief.id_columns]})
    with pytest.raises(ValueError, match="must not be features"):
        features.feature_columns(frame, changed)


{% endif %}
def test_only_training_rows_decide_the_number_of_groups(
    finished_run: Paths,
    brief: Brief,
    evaluation_config: EvaluationConfig,
    training_config: TrainingConfig,
) -> None:
    train = {{ read.format("finished_run.train") }}
    record = read_json(finished_run.run_record)
    scores = {
        name: evaluation.cross_validate(
            partial(model.fit_candidate, candidate, training_config, brief),
            train,
            brief,
            evaluation_config,
        )
        for name, candidate in model.candidate_models(training_config, brief).items()
    }
    limits = brief.number_of_groups
    assert len(scores) == limits.maximum - limits.minimum + 1
    metric = brief.primary_metric
    for name, values in scores.items():
        recorded = record["metrics"]["cross_validation"][name][metric]["mean"]
        assert recorded == pytest.approx(values[metric]["mean"])
    assert record["selected_model"] == evaluation.choose_best(metric, scores)


def test_centers_and_profiles_come_from_training_rows_only(
    finished_run: Paths, brief: Brief
) -> None:
    fitted = model.load_model(finished_run.model).model
    train = {{ read.format("finished_run.train") }}
    groups, _ = evaluation.assign_groups(fitted, train)
    values = evaluation.transform(fitted.pipeline, train)
    for number, center in enumerate(fitted.settings["centers"], start=1):
        np.testing.assert_allclose(values[groups == number].mean(axis=0), center, atol=0.01)
    expected = evaluation.group_profiles(train, groups, {{ "brief.features" if cookiecutter.data_type == "tabular" else "samples.description_columns(train)" }})
    for profile, other in zip(fitted.settings["profiles"], expected, strict=True):
        assert profile == pytest.approx(other)
