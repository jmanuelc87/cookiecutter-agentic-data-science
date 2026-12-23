{% set input, output = cookiecutter.input_resource, cookiecutter.output_resource %}
{% set pair = cookiecutter.__r2r_pair %}
{% set aligned = pair in ["I2I", "A2A"] %}
{% set pretrained = pair in ["T2T", "I2T", "A2T", "T2I"] %}
"""Shared fixtures. Tests use synthetic pairs in a temporary folder, never real data."""

import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from {{ cookiecutter.__module_name }} import config as settings
from {{ cookiecutter.__module_name }} import dataset, evaluation, features
from {{ cookiecutter.__module_name }}.brief import Brief, load_brief
from {{ cookiecutter.__module_name }}.config import (
    EvaluationConfig,
    Paths,
    TrainingConfig,
    load_evaluation_config,
    load_training_config,
    load_yaml,
)
from {{ cookiecutter.__module_name }}.modeling import train

PAIRS = 120


@pytest.fixture(scope="session", autouse=True)
def _temporary_folders(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    folder = tmp_path_factory.mktemp("work")
    with pytest.MonkeyPatch.context() as patch:
{% if pair != "T2T" %}
        patch.setattr(settings, "CACHE_FOLDER", folder / "cache")
{% endif %}
        patch.setattr(settings, "CHECKPOINT_FOLDER", folder / "checkpoints")
{% if pretrained %}
        patch.setattr(settings, "PRETRAINED_FOLDER", folder / "pretrained")
{% endif %}
{% if cookiecutter.tracking == "wandb" %}
        patch.setenv("WANDB_MODE", "offline")
        patch.setenv("WANDB_SILENT", "true")
{% endif %}
        yield
{% if cookiecutter.tracking == "mlflow" %}


@pytest.fixture(autouse=True)
def _local_tracking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
{% endif %}


@pytest.fixture(scope="session")
def brief() -> Brief:
    return load_brief(Paths())


def settings_for_tests(paths: Paths) -> dict[str, Any]:
    """Tests always use the CPU, a tiny network and a few steps, whatever the config says."""
    content: dict[str, Any] = {**load_yaml(paths.training_config), "device": "cpu"}
    content["model"] |= {"source": "scratch", "width": 32, "encoder_layers": 1, "decoder_layers": 1}
    content["training"] |= {
        "steps": 4,
        "batch_size": 4,
        "gradient_accumulation": 1,
        "checkpoint_interval": 2,
        "validation_samples": 4,
    }
{% if output != "text" %}
    content["generation"]["steps"] = 2
{% endif %}
    return content


@pytest.fixture(scope="session")
def training_config() -> TrainingConfig:
    return TrainingConfig.model_validate(settings_for_tests(Paths()))


@pytest.fixture(scope="session")
def evaluation_config() -> EvaluationConfig:
    return load_evaluation_config(Paths())


@pytest.fixture(scope="session")
def frame(
    tmp_path_factory: pytest.TempPathFactory, brief: Brief, training_config: TrainingConfig
) -> pd.DataFrame:
    """Synthetic pairs, checked and ready to be split."""
    path = tmp_path_factory.mktemp("raw") / "manifest.csv"
    limits, seed = training_config.preprocessing, dataset.DEMO_SEED
    dataset.write_pairs(dataset.make_synthetic_data(PAIRS), path, limits, seed=seed)
    rows = dataset.validate_schema(dataset.read_raw(path), brief)
    return dataset.inspect_pairs(rows, limits)[0]


def make_project(root: Path) -> Paths:
    """Copy the project settings to `root` and add synthetic raw data."""
    source, paths = Paths(), Paths(root)
    shutil.copytree(source.root / "configs", root / "configs")
    shutil.copy(source.brief, paths.brief)
    paths.training_config.write_text(yaml.safe_dump(settings_for_tests(paths)), encoding="utf-8")
    config, seed = load_training_config(paths), dataset.DEMO_SEED
    pairs, inputs = dataset.make_synthetic_data(PAIRS), dataset.make_scoring_data(4)
    raw, scoring = root / config.data.raw_path, root / config.data.scoring_path
    dataset.write_pairs(pairs, raw, config.preprocessing, seed=seed)
    dataset.write_pairs(inputs, scoring, config.preprocessing, seed=seed + 1)
    return paths


@pytest.fixture(scope="session")
def finished_run(tmp_path_factory: pytest.TempPathFactory) -> Paths:
    """A project folder in which every pipeline step has run once."""
    with pytest.MonkeyPatch.context() as patch:
{% if cookiecutter.tracking == "mlflow" %}
        patch.delenv("MLFLOW_TRACKING_URI", raising=False)
{% else %}
        patch.setenv("WANDB_MODE", "offline")
{% endif %}
        paths = make_project(tmp_path_factory.mktemp("project"))
        dataset.run(paths)
        features.run(paths)
        # Training must work without the test set.
        hidden = paths.test.rename(paths.test.with_suffix(".hidden"))
        train.run(paths)
        hidden.rename(paths.test)
        evaluation.run(paths)
    return paths
