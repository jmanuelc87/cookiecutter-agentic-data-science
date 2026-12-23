"""Shared fixtures. Tests use synthetic data in a temporary folder, never real data."""

import shutil
from pathlib import Path

import pandas as pd
import pytest
{% if cookiecutter.framework == "pytorch" %}
import yaml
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


@pytest.fixture(scope="session")
def training_config() -> TrainingConfig:
{% if cookiecutter.framework == "sklearn" %}
    return load_training_config(Paths())
{% else %}
    # Tests always use the CPU, whatever the project config says.
    return load_training_config(Paths()).model_copy(update={"device": "cpu"})
{% endif %}


@pytest.fixture(scope="session")
def evaluation_config() -> EvaluationConfig:
    return load_evaluation_config(Paths())


@pytest.fixture(scope="session")
def frame(brief: Brief) -> pd.DataFrame:
    """Synthetic data with features, ready to be split."""
    raw = dataset.make_synthetic_data()
{% if cookiecutter.task == "forecasting" %}
    rows = features.build_features(dataset.validate_schema(raw, brief), brief)
    return rows.dropna(subset=brief.target_column).reset_index(drop=True)
{% else %}
    return features.build_features(dataset.validate_schema(raw, brief))
{% endif %}


def make_project(root: Path) -> Paths:
    """Copy the project settings to `root` and add synthetic raw data."""
    source = Paths()
    paths = Paths(root)
    shutil.copytree(source.root / "configs", root / "configs")
    shutil.copy(source.brief, paths.brief)
{% if cookiecutter.framework == "pytorch" %}
    settings = load_yaml(paths.training_config) | {"device": "cpu"}
    paths.training_config.write_text(yaml.safe_dump(settings), encoding="utf-8")
{% endif %}
    config = load_training_config(paths)
    raw = root / config.data.raw_path
    raw.parent.mkdir(parents=True, exist_ok=True)
    dataset.make_synthetic_data().to_csv(raw, index=False)
    scoring = dataset.make_scoring_data(load_brief(paths))
    scoring.to_csv(root / config.data.scoring_path, index=False)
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
