{% if cookiecutter.task == "r2r" %}
{% include "tasks/r2r/tests/conftest.py" %}
{% else %}
"""Shared fixtures. Tests use synthetic data in a temporary folder, never real data."""

import shutil
{% if cookiecutter.data_type in ["image", "audio"] or (cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch") %}
from collections.abc import Iterator
{% endif %}
from pathlib import Path
{% if cookiecutter.framework == "pytorch" and cookiecutter.data_type != "tabular" %}
from typing import Any
{% endif %}

import pandas as pd
import pytest
{% if cookiecutter.framework == "pytorch" %}
import yaml
{% endif %}

{% if cookiecutter.data_type in ["image", "audio"] or (cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch") %}
from {{ cookiecutter.__module_name }} import config as settings
{% endif %}
from {{ cookiecutter.__module_name }} import (
    dataset,
    evaluation,
    features,
    tracking,
)
from {{ cookiecutter.__module_name }}.brief import Brief, load_brief
from {{ cookiecutter.__module_name }}.config import (
    EvaluationConfig,
    Paths,
    TrainingConfig,
    load_evaluation_config,
    load_training_config,
{% if cookiecutter.framework == "pytorch" %}
    load_yaml,
{% endif %}
)
from {{ cookiecutter.__module_name }}.modeling import train


{% if cookiecutter.data_type in ["image", "audio"] or (cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch") %}
@pytest.fixture(scope="session", autouse=True)
def _temporary_folders(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    folder = tmp_path_factory.mktemp("work")
    with pytest.MonkeyPatch.context() as patch:
{% if cookiecutter.data_type != "text" %}
        patch.setattr(settings, "CACHE_FOLDER", folder / "cache")
{% endif %}
{% if cookiecutter.framework == "pytorch" %}
        patch.setattr(settings, "CHECKPOINT_FOLDER", folder / "checkpoints")
        patch.setattr(settings, "PRETRAINED_FOLDER", folder / "pretrained")
{% endif %}
        yield


{% endif %}
@pytest.fixture(autouse=True)
def _local_tracking(monkeypatch: pytest.MonkeyPatch) -> None:
{% if cookiecutter.tracking == "mlflow" %}
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
{% else %}
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
{% endif %}


@pytest.fixture(scope="session")
def brief() -> Brief:
    return load_brief(Paths())


{% if cookiecutter.framework == "pytorch" and cookiecutter.data_type != "tabular" %}
def settings_for_tests(paths: Paths) -> dict[str, Any]:
    """Tests always use the CPU and train for a short time, whatever the project config says."""
    content: dict[str, Any] = {**load_yaml(paths.training_config), "device": "cpu"}
    for candidate in content["candidates"]:
        candidate["params"]["max_epochs"] = min(candidate["params"]["max_epochs"], 6)
    return content


{% endif %}
@pytest.fixture(scope="session")
def training_config() -> TrainingConfig:
{% if cookiecutter.framework == "sklearn" %}
    return load_training_config(Paths())
{% elif cookiecutter.data_type == "tabular" %}
    # Tests always use the CPU, whatever the project config says.
    return load_training_config(Paths()).model_copy(update={"device": "cpu"})
{% else %}
    return TrainingConfig.model_validate(settings_for_tests(Paths()))
{% endif %}


@pytest.fixture(scope="session")
def evaluation_config() -> EvaluationConfig:
    return load_evaluation_config(Paths())


@pytest.fixture(scope="session")
{% if cookiecutter.data_type == "tabular" %}
def frame(brief: Brief) -> pd.DataFrame:
    """Synthetic data with features, ready to be split."""
    raw = dataset.make_synthetic_data()
{% else %}
def manifest(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Synthetic samples in a temporary folder."""
    path = tmp_path_factory.mktemp("raw") / "manifest.csv"
    dataset.write_samples(dataset.make_synthetic_data(), path, seed=dataset.DEMO_SEED)
    return path


@pytest.fixture(scope="session")
def frame(manifest: Path, brief: Brief, training_config: TrainingConfig) -> pd.DataFrame:
    """Synthetic samples, checked and ready to be split."""
    rows = dataset.validate_schema(dataset.read_raw(manifest), brief)
    rows, _ = dataset.inspect_samples(rows, training_config.preprocessing)
{% endif %}
{% if cookiecutter.task == "forecasting" %}
    rows = features.build_features(dataset.validate_schema(raw, brief), brief)
    return rows.dropna(subset=brief.target_column).reset_index(drop=True)
{% elif cookiecutter.data_type == "tabular" %}
    return features.build_features(dataset.validate_schema(raw, brief))
{% elif cookiecutter.data_type == "text" %}
    return features.build_features(rows, training_config.preprocessing)
{% else %}
    return features.build_features(rows)
{% endif %}


def make_project(root: Path) -> Paths:
    """Copy the project settings to `root` and add synthetic raw data."""
    source = Paths()
    paths = Paths(root)
    shutil.copytree(source.root / "configs", root / "configs")
    shutil.copy(source.brief, paths.brief)
{% if cookiecutter.framework == "pytorch" %}
{% if cookiecutter.data_type == "tabular" %}
    settings = load_yaml(paths.training_config) | {"device": "cpu"}
    paths.training_config.write_text(yaml.safe_dump(settings), encoding="utf-8")
{% else %}
    paths.training_config.write_text(yaml.safe_dump(settings_for_tests(paths)), encoding="utf-8")
{% endif %}
{% endif %}
    config = load_training_config(paths)
    raw = root / config.data.raw_path
    raw.parent.mkdir(parents=True, exist_ok=True)
{% if cookiecutter.data_type == "tabular" %}
    dataset.make_synthetic_data().to_csv(raw, index=False)
    scoring = dataset.make_scoring_data(load_brief(paths))
    scoring.to_csv(root / config.data.scoring_path, index=False)
{% else %}
    dataset.write_samples(dataset.make_synthetic_data(), raw, seed=dataset.DEMO_SEED)
    scoring = dataset.make_scoring_data(load_brief(paths))
    new = root / config.data.scoring_path
    dataset.write_samples(scoring, new, seed=dataset.DEMO_SEED + 1)
{% endif %}
    return paths


@pytest.fixture(scope="session")
def finished_run(tmp_path_factory: pytest.TempPathFactory) -> Paths:
    """A project folder in which every pipeline step has run once."""
    with pytest.MonkeyPatch.context() as patch:
{% if cookiecutter.tracking == "mlflow" %}
        patch.delenv("MLFLOW_TRACKING_URI", raising=False)
{% else %}
        patch.setenv("WANDB_MODE", "offline")
        patch.delenv("WANDB_API_KEY", raising=False)
{% endif %}
        paths = make_project(tmp_path_factory.mktemp("project"))
        dataset.run(paths)
        features.run(paths)
        # Training must work without the test set.
        hidden = paths.test.rename(paths.test.with_suffix(".hidden"))
        train.run(paths)
        hidden.rename(paths.test)
        evaluation.run(paths)
    assert tracking.TOOL
    return paths
{% endif %}
