def test_dummy_baseline_predicts_the_training_median(frame: pd.DataFrame, brief: Brief) -> None:
    baseline = evaluation.baseline_estimators(None, brief)["baseline_dummy"]
    train, test = frame.head(101), frame.tail(50)
    predictions = model.fit_estimator(baseline, train, brief).predict(test)
    assert set(predictions) == {train[brief.target_column].median()}
