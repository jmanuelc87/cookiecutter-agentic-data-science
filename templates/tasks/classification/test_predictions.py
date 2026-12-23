{% set read = "pd.read_csv({})" if cookiecutter.data_type == "tabular" else "dataset.read_rows({}, finished_run)" %}
{% include "common/test_row_predictions.py" %}


def test_predicted_class_follows_the_saved_threshold(finished_run: Paths, brief: Brief) -> None:
    bundle = model.load_model(finished_run.model)
    threshold = bundle.model.settings["decision_threshold"]
    result = model.predict_rows(bundle, {{ read.format("finished_run.test") }}, brief)
    assert ((result["prediction"] == 1) == (result["probability_1"] >= threshold)).all()
    assert result[["probability_0", "probability_1"]].sum(axis=1).to_numpy() == pytest.approx(1)
