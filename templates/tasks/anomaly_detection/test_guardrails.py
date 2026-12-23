{% set read = "pd.read_csv({})" if cookiecutter.data_type == "tabular" else "dataset.read_rows({}, finished_run)" %}
needs_labels = pytest.mark.skipif(
    load_brief(Paths()).label_column is None, reason="the project has no labels"
)


@needs_labels
def test_labels_do_not_influence_the_model(
    frame: pd.DataFrame,
    brief: Brief,
    evaluation_config: EvaluationConfig,
    training_config: TrainingConfig,
) -> None:
    train, test = evaluation.split_frame(frame, brief, evaluation_config)

    def fit(rows: pd.DataFrame) -> Any:
        estimator = model.build_estimator(training_config.candidates[0], training_config)
        return model.fit_estimator(estimator, rows, brief)

    label = str(brief.label_column)
    results = []
    for labels in (train[label], 1 - train[label]):
        rows = train.assign(**{label: labels})
        fitted = evaluation.finish_model(fit, rows, brief, evaluation_config)
        scores = evaluation.anomaly_scores(fitted.pipeline, test.assign(**{label: 0}))
        results.append((scores, fitted.settings["alert_threshold"]))
    np.testing.assert_array_equal(results[0][0], results[1][0])
    assert results[0][1] == results[1][1]


{% if cookiecutter.data_type == "tabular" %}
def test_higher_scores_are_more_unusual_for_every_detector(
    frame: pd.DataFrame, brief: Brief, training_config: TrainingConfig
) -> None:
    names = features.feature_columns(frame, brief)
    numbers = frame[names].select_dtypes("number").columns
    usual, largest = frame[numbers].median(), frame[numbers].max()
    rows = pd.concat([frame.head(1)] * 2, ignore_index=True)
    rows[numbers] = pd.DataFrame([usual, 50 * largest + 50], index=rows.index)
    detectors = [model.build_estimator(c, training_config) for c in training_config.candidates]
    detectors.append(evaluation.baseline_estimators(None, brief)["baseline_z_score"])
    for detector in detectors:
        pipeline = model.fit_estimator(detector, frame, brief)
        low, high = evaluation.anomaly_scores(pipeline, rows)
        assert high > low


{% else %}
@needs_labels
def test_higher_scores_are_more_unusual(finished_run: Paths, brief: Brief) -> None:
    test = {{ read.format("finished_run.test") }}
    unusual = (test[str(brief.label_column)] == 1).to_numpy()
    fitted = model.load_model(finished_run.model).model
    scores = evaluation.anomaly_scores(fitted.pipeline, test)
    assert np.median(scores[unusual]) > np.median(scores[~unusual])


{% endif %}
{% if cookiecutter.data_type == "tabular" %}
def test_threshold_comes_from_training_rows_only(finished_run: Paths, brief: Brief) -> None:
    fitted = model.load_model(finished_run.model).model
{% else %}
def test_threshold_comes_from_held_out_training_rows(
    finished_run: Paths,
    brief: Brief,
    evaluation_config: EvaluationConfig,
    training_config: TrainingConfig,
) -> None:
    bundle = model.load_model(finished_run.model)
    fitted = bundle.model
    chosen = CandidateConfig.model_validate(bundle.metadata["model"])
{% endif %}
{% if cookiecutter.data_type == "tabular" %}
    train, test = {{ read.format("finished_run.train") }}, {{ read.format("finished_run.test") }}
{% else %}
    train = dataset.read_rows(finished_run.train, finished_run)
    test = dataset.read_rows(finished_run.test, finished_run)
{% endif %}
{% if cookiecutter.data_type == "tabular" %}
    scores = evaluation.anomaly_scores(fitted.pipeline, train)
    expected = evaluation.choose_threshold(scores, brief.alert_budget)
{% else %}
    fitted_rows = []

    def fit(rows: pd.DataFrame) -> Any:
        fitted_rows.append(set(rows["sample_id"]))
        return model.fit_candidate(chosen, training_config, brief, rows)

    scores = evaluation.held_out_scores(fit, train, brief, evaluation_config)
    expected = evaluation.choose_threshold(scores, brief.alert_budget)
    assert fitted_rows[0] < set(train["sample_id"])
{% endif %}
    assert fitted.settings["alert_threshold"] == pytest.approx(expected)
    # The evaluate step must use the saved threshold, not choose a new one.
    alerts = evaluation.anomaly_scores(fitted.pipeline, test) > expected
    recorded = read_json(finished_run.run_record)["metrics"]["test"]["model"]
    assert recorded["alert_rate"] == pytest.approx(alerts.mean())


@needs_labels
def test_training_data_without_anomalies_is_checked(
    frame: pd.DataFrame, brief: Brief, evaluation_config: EvaluationConfig
) -> None:
    clean = brief.model_copy(update={"training_may_contain_anomalies": False})
    with pytest.raises(ValueError, match="training_may_contain_anomalies"):
        evaluation.split_frame(frame, clean, evaluation_config)
