from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from {{ cookiecutter.__module_name }}.evaluation import holdout_indices
from {{ cookiecutter.__module_name }}.modeling import network


def make_data(rows: int = 120) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    features = rng.normal(size=(rows, 3))
{% if cookiecutter.task == "classification" %}
    return features, np.where(features[:, 0] > 0, "yes", "no")
{% else %}
    return features, 100 + 10 * features[:, 0]
{% endif %}


def make_estimator(**settings: Any) -> network.TabularEstimator:
    defaults: dict[str, Any] = {"device": "cpu", "max_epochs": 5, "seed": 1}
    return network.TabularEstimator(**(defaults | settings))


def test_same_seed_gives_same_model() -> None:
    features, target = make_data()
    first = make_estimator().fit(features, target)._outputs(features)
    second = make_estimator().fit(features, target)._outputs(features)
    assert torch.equal(first, second)


def test_reloaded_network_gives_the_same_predictions(tmp_path: Path) -> None:
    features, target = make_data()
    estimator = make_estimator().fit(features, target)
    estimator.save(tmp_path)
    copy = network.TabularEstimator.load(tmp_path)
    assert torch.equal(copy._outputs(features), estimator._outputs(features))
    np.testing.assert_array_equal(copy.predict(features), estimator.predict(features))
    assert {value.device.type for value in copy.network_.state_dict().values()} == {"cpu"}


@pytest.mark.parametrize("strategy", ["random", "group", "time"])
def test_early_stopping_follows_the_split_strategy(
    strategy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    features, target = make_data()
    values = None if strategy == "random" else pd.Series(np.arange(len(target)) // 10)
    calls = []

    def spy(used_strategy: str, y: Any, split_values: Any, **options: Any) -> Any:
        fit_rows, held_out = holdout_indices(used_strategy, y, split_values, **options)
        calls.append((used_strategy, fit_rows, held_out))
        return fit_rows, held_out

    monkeypatch.setattr(network, "holdout_indices", spy)
    make_estimator(split_strategy=strategy, max_epochs=1).fit(features, target, values)
    [(used_strategy, fit_rows, held_out)] = calls
    assert used_strategy == strategy
    assert not set(fit_rows) & set(held_out)
    if values is not None:
        assert not set(values[fit_rows]) & set(values[held_out])
    if strategy == "time" and values is not None:
        assert values[fit_rows].max() < values[held_out].min()


def test_early_stopping_ends_training() -> None:
    features, target = make_data()
    estimator = make_estimator(max_epochs=500, patience=2, learning_rate=0.05)
    assert estimator.fit(features, target).n_epochs_ < 500


def test_device_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert network.choose_device().type == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert network.choose_device().type == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert network.choose_device().type == "cpu"
    with pytest.raises(RuntimeError, match="not available"):
        network.choose_device("cuda")


def test_gpu_check_explains_missing_cuda(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert network.gpu_check() == 1
    assert "driver" in capsys.readouterr().err
