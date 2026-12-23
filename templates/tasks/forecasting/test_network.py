HORIZON = 3


def make_data(origins: int = 60) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Two series whose target is a feature of the origin plus a feature of the step."""
    rng = np.random.default_rng(0)
    count = 2 * origins
    index = pd.DataFrame(
        {
            "window": np.repeat(np.arange(count), HORIZON),
            "origin": np.repeat(np.tile(np.arange(origins), 2), HORIZON),
            "step": np.tile(np.arange(HORIZON), count),
        }
    )
    level = np.repeat(rng.normal(size=count), HORIZON)
    planned = rng.normal(size=len(index))
    return np.column_stack([level, planned]), level + planned, index


def make_estimator(**settings: Any) -> network.WindowForecaster:
    defaults: dict[str, Any] = {"device": "cpu", "max_epochs": 5, "seed": 1}
    return network.WindowForecaster(**(defaults | settings))


def test_same_seed_gives_same_model() -> None:
    features, target, index = make_data()
    first = make_estimator().fit(features, target, index).predict(features, index)
    second = make_estimator().fit(features, target, index).predict(features, index)
    np.testing.assert_array_equal(first, second)


def test_reloaded_network_gives_the_same_predictions(tmp_path: Path) -> None:
    features, target, index = make_data()
    estimator = make_estimator().fit(features, target, index)
    estimator.save(tmp_path)
    copy = network.WindowForecaster.load(tmp_path)
    np.testing.assert_array_equal(copy.predict(features, index), estimator.predict(features, index))
    assert {value.device.type for value in copy.network_.state_dict().values()} == {"cpu"}


def test_one_input_holds_the_whole_forecast() -> None:
    features, target, index = make_data()
    estimator = make_estimator(max_epochs=100, dropout=0.0).fit(features, target, index)
    # The first feature is the same for every step, the second one has a value for each step.
    assert estimator.n_features_in_ == 1 + HORIZON
    assert estimator.n_outputs_ == HORIZON
    predictions = estimator.predict(features, index)
    assert np.corrcoef(predictions, target)[0, 1] > 0.95
    # The order of the rows does not matter.
    order = np.random.default_rng(1).permutation(len(index))
    shuffled = estimator.predict(features[order], index.iloc[order])
    np.testing.assert_allclose(shuffled, predictions[order])


def test_incomplete_forecasts() -> None:
    features, target, index = make_data()
    complete = make_estimator().fit(features[:-HORIZON], target[:-HORIZON], index[:-HORIZON])
    partial = make_estimator().fit(features[:-1], target[:-1], index[:-1])
    first = complete.predict(features, index)
    np.testing.assert_array_equal(first, partial.predict(features, index))
    with pytest.raises(ValueError, match="every step"):
        partial.predict(features[:-1], index[:-1])


def test_early_stopping_uses_the_latest_forecasts(monkeypatch: pytest.MonkeyPatch) -> None:
    features, _, index = make_data()
    # Use the origin as the target, so the parts show which periods they contain.
    target = index["origin"].to_numpy(dtype=float)
    parts: list[Any] = []

    def record(self: Any, net: Any, loss: Any, training: Any, validation: Any) -> None:
        parts.extend([training[1].numpy(), validation[1].numpy()])

    monkeypatch.setattr(network.WindowForecaster, "_train", record)
    make_estimator().fit(features, target, index)
    training, validation = parts
    # The last period that a training forecast reaches is not after the first validation origin.
    assert training.max() + HORIZON <= validation.min()
    assert validation.max() == target.max()


def test_early_stopping_ends_training() -> None:
    features, target, index = make_data()
    estimator = make_estimator(max_epochs=500, patience=2, learning_rate=0.05)
    assert estimator.fit(features, target, index).n_epochs_ < 500
