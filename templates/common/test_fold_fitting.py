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

    def recording_score(fold_model: Any, rows: pd.DataFrame, *arguments: Any) -> evaluation.Scores:
        scored.append(set(rows.index))
        return score(fold_model, rows, *arguments)

    monkeypatch.setattr(model, "build_preprocessor", recording_preprocessor)
    monkeypatch.setattr(evaluation, "score_model", recording_score)

    def fit(rows: pd.DataFrame) -> Any:
        estimator = model.build_estimator(training_config.candidates[0], training_config)
        return model.fit_estimator(estimator, rows, brief)

    train, test = evaluation.split_frame(frame, brief, evaluation_config)
    evaluation.cross_validate(fit, train, brief, evaluation_config)
{% if cookiecutter.task == "anomaly_detection" %}
    # Without labels, each fold is followed by refits that measure the stability of the scores.
    fitted = fitted[:: len(fitted) // len(scored)]
{% endif %}
{% if cookiecutter.data_type == "tabular" %}
    assert len(fitted) == len(scored) == evaluation_config.cv_folds
{% else %}
    assert len(fitted) == len(scored) == 1
{% endif %}
    for fit_rows, validation_rows in zip(fitted, scored, strict=True):
        assert fit_rows and validation_rows
        assert not fit_rows & validation_rows
        assert not (fit_rows | validation_rows) & set(test.index)
