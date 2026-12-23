{% set type = cookiecutter.data_type %}
{% set task = cookiecutter.task %}
{% set name = {"anomaly_detection": "AutoencoderDetector", "clustering": "SampleEmbedder"}.get(task, "SampleEstimator") %}
{% set modes = ["head", "fine_tune"] if task in ["classification", "regression"] else ["head"] %}
"""Pretrained models, tested with a tiny random model. Nothing is downloaded and nothing trained."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from pydantic import ValidationError
{% if type == "image" %}
from transformers import ViTConfig, ViTImageProcessor, ViTModel
{% elif type == "text" %}
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
{% else %}
from transformers import ASTConfig, ASTFeatureExtractor, ASTModel
{% endif %}

from {{ cookiecutter.__module_name }} import samples
from {{ cookiecutter.__module_name }}.config import (
    ModelConfig,
    Paths,
    TrainingConfig,
    load_training_config,
    write_json,
)
from {{ cookiecutter.__module_name }}.modeling import model, network, pretrained

REVISION = "0123456789abcdef0123456789abcdef01234567"
SETTINGS: dict[str, Any] = {
    "model_id": "example/tiny",
    "revision": REVISION,
    "mode": "head",
    "learning_rate": 0.0001,
}


@pytest.fixture(scope="module")
def tiny_model() -> Path:
    """Write a tiny model with random weights where `make fetch-model` would put it."""
    folder = pretrained.model_folder(SETTINGS)
    folder.mkdir(parents=True)
    torch.manual_seed(0)
    small: dict[str, Any] = {"hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2}
{% if type == "image" %}
    settings = ViTConfig(**small, intermediate_size=8, image_size=16, patch_size=8)
    ViTModel(settings).save_pretrained(folder)
    ViTImageProcessor(size={"height": 16, "width": 16}).save_pretrained(folder)
{% elif type == "text" %}
    words = ["[PAD]", "[UNK]", "la", "sopa", "the", "soup"]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]"
    ).save_pretrained(folder)
    settings = BertConfig(
        **small, intermediate_size=8, vocab_size=len(words), max_position_embeddings=12
    )
    BertModel(settings).save_pretrained(folder)
{% else %}
    ASTFeatureExtractor(num_mel_bins=16, max_length=24).save_pretrained(folder)
    ASTModel(
        ASTConfig(**small, intermediate_size=8, num_mel_bins=16, max_length=24, patch_size=8)
    ).save_pretrained(folder)
{% endif %}
    write_json(
        folder / pretrained.SOURCE,
        {"model_id": "example/tiny", "revision": REVISION, "license": "example", "size": 1},
    )
    return folder


@pytest.mark.parametrize("mode", {{ modes | tojson }})
def test_pretrained_model_predicts_offline_and_can_be_reloaded(
    mode: str,
    tiny_model: Path,
    frame: pd.DataFrame,
    training_config: TrainingConfig,
    tmp_path: Path,
) -> None:
    values = samples.SelectContent().fit(frame).transform(frame.head(12))
    options = model.network_options(training_config)
    options |= {"pretrained": SETTINGS | {"mode": mode}, "max_epochs": 0}
    estimator = network.{{ name }}(**options).fit(values, np.arange(12) % 2)
    estimator.save(tmp_path)
    copy = network.{{ name }}.load(tmp_path)
{% if task == "anomaly_detection" %}
    expected = estimator.score_samples(values)
    np.testing.assert_array_equal(copy.score_samples(values), expected)
{% elif task == "clustering" %}
    expected = estimator.transform(values)
    np.testing.assert_array_equal(copy.transform(values), expected)
    assert expected.shape == (12, 8)
{% else %}
    expected = estimator._outputs(values)
    assert torch.equal(copy._outputs(values), expected)
{% endif %}
    assert len(expected) == 12 and np.isfinite(np.asarray(expected)).all()


def test_missing_models_are_explained() -> None:
    with pytest.raises(FileNotFoundError, match="make fetch-model"):
        pretrained.require_model(SETTINGS | {"model_id": "example/other"})


def test_model_facts_are_recorded(tiny_model: Path) -> None:
    config = ModelConfig.model_validate({"source": "pretrained", "pretrained": SETTINGS})
    assert pretrained.describe_model(config) == {
        "model_id": "example/tiny",
        "revision": REVISION,
        "license": "example",
        "mode": "head",
    }
    assert pretrained.describe_model(ModelConfig()) is None


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"revision": "main"}, "full commit hash"),
        ({"revision": None}, "needs pretrained.model_id"),
        ({"model_id": "../secret"}, "Hugging Face model ID"),
{% if task in ["anomaly_detection", "clustering"] %}
        ({"mode": "fine_tune"}, "use head"),
{% endif %}
    ],
)
def test_unsafe_settings_are_rejected(changes: dict[str, Any], message: str) -> None:
    content = {"source": "pretrained", "pretrained": SETTINGS | changes}
    with pytest.raises(ValidationError, match=message):
        ModelConfig.model_validate(content)


def test_download_needs_permission(monkeypatch: pytest.MonkeyPatch) -> None:
    class File:
        def __init__(self, name: str, size: int) -> None:
            self.rfilename, self.size = name, size

    class Info:
        sha = REVISION
        card_data = None
        siblings = [File("model.safetensors", 3_000_000), File("model.bin", 9), File("code.py", 9)]  # noqa: RUF012

    class Api:
        def model_info(self, *arguments: Any, **options: Any) -> Info:
            return Info()

    downloads: list[Any] = []
    questions: list[str] = []
    monkeypatch.setattr(pretrained, "HfApi", Api)
    monkeypatch.setattr(pretrained, "snapshot_download", lambda *a, **k: downloads.append(k))
    settings = SETTINGS | {"model_id": "example/large"}

    def refuse(question: str) -> bool:
        questions.append(question)
        return False

    assert pretrained.fetch_model(settings, refuse) is None and not downloads
    assert "3 MB" in questions[0] and "License: unknown" in questions[0]
    pretrained.fetch_model(settings, lambda question: True)
    [options] = downloads
    # Only weights and settings, never code or files that can run code.
    assert options["allow_patterns"] == ["model.safetensors"]
    assert options["revision"] == REVISION


def test_model_card_names_the_pretrained_model() -> None:
    settings = load_training_config(Paths()).model
    if settings.source == "pretrained":
        card = (Paths().reports / "model-card.md").read_text(encoding="utf-8")
        assert str(settings.pretrained.model_id) in card
        assert str(settings.pretrained.revision) in card
{% if type == "text" %}


def test_texts_that_the_model_cuts_off_are_counted(tiny_model: Path) -> None:
    inputs = pretrained.PretrainedInputs(SETTINGS, {}{% if task in ["classification", "regression"] %}, {}{% endif %})
    assert inputs.report_cut_off(np.array(["la sopa", "la " * 50], dtype=object)) == 1
{% endif %}
