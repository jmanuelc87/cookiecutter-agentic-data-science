{% set read = "pd.read_csv({})" if cookiecutter.data_type == "tabular" else "dataset.read_rows({}, finished_run)" %}
def test_threshold_comes_from_training_rows_only(
    finished_run: Paths, brief: Brief, evaluation_config: EvaluationConfig
) -> None:
    bundle = model.load_model(finished_run.model)
    config = load_training_config(finished_run)
    chosen = CandidateConfig.model_validate(bundle.metadata["model"])
{% if cookiecutter.data_type == "tabular" %}
    train, test = {{ read.format("finished_run.train") }}, {{ read.format("finished_run.test") }}
{% else %}
    train = dataset.read_rows(finished_run.train, finished_run)
    test = dataset.read_rows(finished_run.test, finished_run)
{% endif %}
    fit = partial(model.fit_candidate, chosen, config, brief)
    expected = evaluation.finish_model(fit, train, brief, evaluation_config).settings
    assert bundle.model.settings["decision_threshold"] == pytest.approx(
        expected["decision_threshold"]
    )
    # The evaluate step must use the saved threshold, not choose a new one.
    recorded = read_json(finished_run.run_record)["metrics"]["test"]["model"]
    assert recorded == pytest.approx(
        evaluation.score_model(bundle.model, test, brief, evaluation_config)
    )


def test_threshold_is_chosen_on_rows_that_the_model_was_not_fitted_on(
    frame: pd.DataFrame,
    brief: Brief,
    evaluation_config: EvaluationConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train, _ = evaluation.split_frame(frame, brief, evaluation_config)
    fitted: list[Any] = []
    scored: list[Any] = []
    predict = evaluation.class_probabilities

    def fit(rows: pd.DataFrame) -> Any:
        fitted.append(set(rows.index))
        return model.fit_estimator(DummyClassifier(strategy="prior"), rows, brief)

    def record(fitted_model: Any, rows: pd.DataFrame) -> Any:
        scored.append(set(rows.index))
        return predict(fitted_model, rows)

    monkeypatch.setattr(evaluation, "class_probabilities", record)
    evaluation.finish_model(fit, train, brief, evaluation_config)
    assert fitted.pop() == set(train.index)
{% if cookiecutter.data_type == "tabular" %}
    assert set().union(*scored) == set(train.index)
{% else %}
    assert set().union(*scored) < set(train.index)
{% endif %}
    for fit_rows, threshold_rows in zip(fitted, scored, strict=True):
        assert not fit_rows & threshold_rows
