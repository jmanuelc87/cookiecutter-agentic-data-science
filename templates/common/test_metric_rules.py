
def test_every_metric_is_explained_and_can_be_chosen() -> None:
{% if cookiecutter.task == "anomaly_detection" %}
    assert set(get_args(brief_module.Metric)) == set(evaluation.METRICS) - {"alert_rate"}
{% elif cookiecutter.task == "clustering" %}
    assert set(get_args(brief_module.Metric)) < set(evaluation.METRICS)
{% else %}
    assert set(get_args(brief_module.Metric)) == set(evaluation.METRICS)
{% endif %}
    assert all(metric.explanation.endswith(".") for metric in evaluation.METRICS.values())


def test_undefined_scores_never_win() -> None:
    for name, metric in evaluation.METRICS.items():
        good, bad = (2.0, 1.0) if metric.higher_is_better else (1.0, 2.0)
        assert evaluation.is_better(name, good, bad)
        assert not evaluation.is_better(name, bad, good)
        assert not evaluation.is_better(name, good, good)
        assert evaluation.is_better(name, bad, None)
        assert not evaluation.is_better(name, None, bad)
        empty: dict[str, dict[str, evaluation.Scores]] = {
            "a": {name: {"mean": None}},
            "b": {name: {"mean": bad}},
        }
        assert evaluation.choose_best(name, empty) == "b"
        with pytest.raises(ValueError, match="undefined for every candidate"):
            evaluation.choose_best(name, {"a": {name: {"mean": None}}})


def test_summary_leaves_out_undefined_folds() -> None:
    folds: list[evaluation.Scores] = [{"x": 1.0, "y": None}, {"x": 3.0, "y": None}]
    assert evaluation.summarize(folds) == {
        "x": {"mean": 2.0, "std": 1.0},
        "y": {"mean": None, "std": None},
    }
    assert evaluation.summarize([{"x": 4.0}, {"x": None}]) == {"x": {"mean": 4.0, "std": 0.0}}
