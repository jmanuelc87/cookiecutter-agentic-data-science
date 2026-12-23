{% set task = cookiecutter.task %}
{% set name = {"anomaly_detection": "AutoencoderDetector", "clustering": "SampleEmbedder"}.get(task, "SampleEstimator") %}
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from {{ cookiecutter.__module_name }} import config, samples
from {{ cookiecutter.__module_name }}.config import TrainingConfig
from {{ cookiecutter.__module_name }}.evaluation import holdout_indices
from {{ cookiecutter.__module_name }}.modeling import encoder, model, network

ROWS = 24


@pytest.fixture(scope="module")
def data(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """A few samples and a target."""
    values = samples.SelectContent().fit(frame).transform(frame.head(ROWS))
{% if task == "classification" %}
    return values, np.where(np.arange(ROWS) % 2, "yes", "no")
{% elif task == "regression" %}
    return values, 100 + np.arange(ROWS, dtype=float)
{% else %}
    return values, np.zeros(ROWS)
{% endif %}


@pytest.fixture
def options(training_config: TrainingConfig) -> dict[str, Any]:
    small: dict[str, Any] = {"width": 4, "embedding_size": 4, "batch_size": 8, "max_epochs": 2}
    return {**model.network_options(training_config), "pretrained": None, **small}


def weights(estimator: Any) -> torch.Tensor:
    return torch.cat([value.flatten() for value in estimator.network_.state_dict().values()])


def test_same_seed_gives_same_model(data: Any, options: dict[str, Any]) -> None:
    first, second = (network.{{ name }}(**options).fit(*data) for _ in range(2))
    assert torch.equal(weights(first), weights(second))


def test_interrupted_training_continues(
    data: Any, options: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    options |= {"max_epochs": 3, "patience": 3}
    expected = network.{{ name }}(**options).fit(*data)
    save = network.{{ name }}._save_state
    saved: list[Path] = []

    def interrupt(self: Any, checkpoint: Path, *arguments: Any) -> None:
        save(self, checkpoint, *arguments)
        saved.append(checkpoint)
        if len(saved) == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(network.{{ name }}, "_save_state", interrupt)
    with pytest.raises(KeyboardInterrupt):
        network.{{ name }}(**options).fit(*data)
    assert saved[0].exists()
    # Other settings never use this checkpoint.
    others: dict[str, Any] = options | {"seed": 5, "max_epochs": 0}
    network.{{ name }}(**others).fit(*data)
    assert saved[0].exists()
    continued = network.{{ name }}(**options).fit(*data)
    # Only the last epoch was trained again, and the checkpoint is gone.
    assert len(saved) == 3
    assert torch.equal(weights(continued), weights(expected))
    assert not list(config.CHECKPOINT_FOLDER.glob("*"))


def test_only_fitted_rows_are_augmented_and_teach_the_inputs(
    data: Any, options: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    changed, learned = [], []
    augment, fit = encoder.augment, encoder.Inputs.fit

    def recording_augment(*arguments: Any) -> np.ndarray:
        changed.append(1)
        return augment(*arguments)

    def recording_fit(self: encoder.Inputs, values: np.ndarray) -> encoder.Inputs:
        learned.append(len(values))
        return fit(self, values)

    monkeypatch.setattr(encoder, "augment", recording_augment)
    monkeypatch.setattr(encoder.Inputs, "fit", recording_fit)
    estimator = network.{{ name }}(**options).fit(*data)
    held_out = round(ROWS * estimator.validation_fraction)
    assert learned == [ROWS - held_out]
    assert len(changed) == estimator.n_epochs_ * (ROWS - held_out)
    changed.clear()
{% if task == "anomaly_detection" %}
    first, second = (estimator.score_samples(data[0]) for _ in range(2))
{% elif task == "clustering" %}
    first, second = (estimator.transform(data[0]) for _ in range(2))
{% else %}
    first, second = (estimator._outputs(data[0]).numpy() for _ in range(2))
{% endif %}
    np.testing.assert_array_equal(first, second)
    assert not changed


@pytest.mark.parametrize("strategy", ["random", "group", "time"])
def test_early_stopping_follows_the_split_strategy(
    strategy: str, data: Any, options: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    values = None if strategy == "random" else pd.Series(np.arange(ROWS) // 3)
    calls = []

    def spy(used_strategy: str, y: Any, split_values: Any, **settings: Any) -> Any:
        fit_rows, held_out = holdout_indices(used_strategy, y, split_values, **settings)
        calls.append((used_strategy, fit_rows, held_out))
        return fit_rows, held_out

    monkeypatch.setattr(network, "holdout_indices", spy)
    options |= {"split_strategy": strategy, "max_epochs": 0}
    network.{{ name }}(**options).fit(data[0], data[1], values)
    [(used_strategy, fit_rows, held_out)] = calls
    assert used_strategy == strategy
    assert not set(fit_rows) & set(held_out)
    if values is not None:
        assert not set(values[fit_rows]) & set(values[held_out])


def test_worker_processes_can_load_the_samples(data: Any, options: dict[str, Any]) -> None:
    inputs = encoder.Inputs(options["preprocessing"], options["augmentation"]).fit(data[0][:, 0])
    training = network.TrainingSamples(inputs, data[0][:, 0], data[1], seed=1)
    # New processes on macOS and Windows get a pickled copy.
    copied = pickle.loads(pickle.dumps(training.collate))
    np.testing.assert_array_equal(copied.__self__[3][0], training[3][0])


{% include "common/test_network_device.py" %}
