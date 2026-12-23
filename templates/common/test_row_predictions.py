{% set read = "pd.read_csv({})" if cookiecutter.data_type == "tabular" else "dataset.read_rows({}, finished_run)" %}
{% set columns = {
  "regression": "\"prediction\"",
  "anomaly_detection": "\"score\", \"alert\"",
  "clustering": "\"group\", \"distance\"",
}.get(cookiecutter.task) %}
def test_prediction_from_raw_rows_matches_the_evaluated_rows(
    finished_run: Paths, brief: Brief
) -> None:
    bundle = model.load_model(finished_run.model)
    test = {{ read.format("finished_run.test") }}
    raw = dataset.read_raw(
        finished_run.root / read_json(finished_run.run_record)["data"]["raw_path"]
    )
    raw = raw.set_index(brief.id_columns).loc[test.set_index(brief.id_columns).index].reset_index()
{% if cookiecutter.task == "clustering" %}
    late = brief.unavailable_at_prediction
{% else %}
    late = [*brief.outcome_columns, *brief.unavailable_at_prediction]
{% endif %}
    batch = dataset.validate_schema(raw.drop(columns=late), brief, for_prediction=True)
    pd.testing.assert_frame_equal(
        model.predict_rows(bundle, batch, brief), model.predict_rows(bundle, test, brief)
    )


def test_predict_step_writes_ids_and_predictions(finished_run: Paths, brief: Brief) -> None:
    predict.run(finished_run)
    result = pd.read_csv(finished_run.predictions)
    assert len(result) == len(dataset.make_scoring_data(brief))
{% if cookiecutter.task == "classification" %}
    classes = model.load_model(finished_run.model).model.pipeline.classes_
    probabilities = [f"probability_{name}" for name in classes]
    assert list(result.columns) == [*brief.id_columns, "prediction", *probabilities]
{% else %}
    assert list(result.columns) == [*brief.id_columns, {{ columns }}]
{% endif %}
