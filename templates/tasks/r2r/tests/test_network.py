{% set input, output = cookiecutter.input_resource, cookiecutter.output_resource %}
{% set pair = cookiecutter.__r2r_pair %}
{% set aligned = pair in ["I2I", "A2A"] %}
{% set pretrained = pair in ["T2T", "I2T", "A2T", "T2I"] %}
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from {{ cookiecutter.__module_name }} import config
from {{ cookiecutter.__module_name }}.config import TrainingConfig
from {{ cookiecutter.__module_name }}.dataset import load_contents, values
from {{ cookiecutter.__module_name }}.modeling import model, network


def weights(trained: model.R2RModel) -> torch.Tensor:
    return torch.cat([weight.flatten() for weight in trained.trained_weights().values()])


def no_score(generate: Any) -> float:
    return 0.0


def test_loss_and_generated_output(
    frame: pd.DataFrame, training_config: TrainingConfig, tmp_path: Path
) -> None:
    """The network learns from one batch, creates the right kind of output and can be reloaded."""
    limits, untrained = training_config.preprocessing, model.R2RModel(training_config)
    batch = frame.head(4)
    loss = untrained.network.loss(values(batch, "input"), values(batch, "output"))
    loss.backward()
    assert torch.isfinite(loss) and loss > 0
    assert all(weight.grad is not None for weight in untrained.trained_weights().values())

    inputs = load_contents(batch, "input", limits)
    first, second, other = (untrained.generate(inputs, seed=seed) for seed in (0, 0, 1))
    assert len(first) == 4
{% if output == "text" %}
    assert all(isinstance(text, str) for text in first)
    assert all(len(text) <= limits.output.maximum_characters for text in first)
    assert first == second and other
{% else %}
{% if output == "image" %}
    assert first[0].dtype == np.uint8
    assert first[0].shape == (3, limits.output.height, limits.output.width)
{% else %}
    assert first[0].shape == (limits.output.samples,)
    assert np.isfinite(first[0]).all() and abs(first[0]).max() <= 1
{% endif %}
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)
{% endif %}

    untrained.save(tmp_path, {})
    copy = model.R2RModel.load(tmp_path)
    np.testing.assert_array_equal(copy.generate(inputs, seed=0), first)


def test_interrupted_training_continues(
    frame: pd.DataFrame, training_config: TrainingConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = model.R2RModel(training_config).fit(frame, no_score)
    save = model.R2RModel._save_checkpoint
    saved: list[Path] = []

    def interrupt(self: Any, checkpoint: Path, content: dict[str, Any]) -> None:
        save(self, checkpoint, content)
        saved.append(checkpoint)
        if len(saved) == 1:
            raise KeyboardInterrupt

    monkeypatch.setattr(model.R2RModel, "_save_checkpoint", interrupt)
    with pytest.raises(KeyboardInterrupt):
        model.R2RModel(training_config).fit(frame, no_score)
    assert saved[0].exists()
    continued = model.R2RModel(training_config).fit(frame, no_score)
    # Only the second half was trained again, and the checkpoint is gone.
    assert len(saved) == 2
    assert torch.equal(weights(continued), weights(expected))
    assert not list(config.CHECKPOINT_FOLDER.glob("*"))


def test_best_generated_outputs_choose_the_checkpoint(
    frame: pd.DataFrame, training_config: TrainingConfig
) -> None:
    scores = iter([0.9, 0.2])
    trained = model.R2RModel(training_config).fit(frame, lambda generate: next(scores))
    assert trained.best == {"score": 0.9, "step": 2}
    assert [entry["step"] for entry in trained.history] == [2, 4]


def test_training_stops_if_the_loss_is_not_a_number(
    frame: pd.DataFrame, training_config: TrainingConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = model.R2RModel(training_config)
    monkeypatch.setattr(broken.network, "loss", lambda *given: torch.tensor(float("nan")))
    with pytest.raises(model.TrainingError, match="not a number at step 1"):
        broken.fit(frame, no_score)


def test_parameters_and_pairs_are_shown_before_training(
    frame: pd.DataFrame, training_config: TrainingConfig, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    model.R2RModel(training_config).fit(frame, no_score)
    assert "trainable parameters" in caplog.messages[0]
    assert f"training pairs: {len(frame)}" in caplog.messages[1]
{% if not pretrained %}


def test_pretrained_models_are_rejected(training_config: TrainingConfig) -> None:
    content = training_config.model_dump()
    content["model"]["source"] = "pretrained"
    with pytest.raises(ValueError, match=r"not available for {{ pair }}.*CUSTOMIZE\.md"):
        TrainingConfig.model_validate(content)
{% endif %}


def test_device_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert model.choose_device().type == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert model.choose_device().type == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert model.choose_device().type == "cpu"
    with pytest.raises(RuntimeError, match="not available"):
        model.choose_device("cuda")


def test_gpu_check_explains_missing_cuda(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert network.gpu_check() == 1
    assert "driver" in capsys.readouterr().err
