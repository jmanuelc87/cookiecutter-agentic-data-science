{% if cookiecutter.task == "r2r" %}
{% include "tasks/r2r/tests/test_pipeline.py" %}
{% else %}
import subprocess
from pathlib import Path

{% if cookiecutter.task == "forecasting" %}
import numpy as np
{% endif %}
import pandas as pd
import pytest

from {{ cookiecutter.__module_name }} import dataset, {% if cookiecutter.task == "forecasting" %}evaluation, {% endif %}tracking
from {{ cookiecutter.__module_name }}.brief import Brief, load_brief
from {{ cookiecutter.__module_name }}.config import (
    Paths,
    load_training_config,
    read_json,
    write_json,
)
from {{ cookiecutter.__module_name }}.modeling import (
    model,
    predict,
    train,
)


def test_pipeline_leaves_raw_data_unchanged(finished_run: Paths) -> None:
    record = read_json(finished_run.run_record)
    raw = finished_run.root / record["data"]["raw_path"]
    assert dataset.hash_data(raw) == record["data"]["sha256"]


{% include "tasks/" ~ cookiecutter.task ~ "/test_predictions.py" %}


def test_saved_model_is_identical_after_loading(finished_run: Paths, tmp_path: Path) -> None:
    bundle = model.load_model(finished_run.model)
    model.save_model(bundle, tmp_path / "copy")
    copy = model.load_model(tmp_path / "copy")
    assert copy.model.settings == bundle.model.settings
    assert copy.metadata == bundle.metadata
    source = finished_run.root / load_training_config(finished_run).data.scoring_path
    brief = load_brief(finished_run)
    batch = dataset.validate_schema(dataset.read_raw(source), brief, for_prediction=True)
    pd.testing.assert_frame_equal(
        model.predict_rows(copy, batch, brief), model.predict_rows(bundle, batch, brief)
    )


def test_git_state_without_repository_or_commits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert train.git_state(tmp_path) == {"commit": None, "uncommitted_changes": None}
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    assert train.git_state(tmp_path) == {"commit": None, "uncommitted_changes": False}


{% if cookiecutter.tracking == "mlflow" %}
def test_promotion_requires_a_current_evaluation(
    finished_run: Paths, brief: Brief, tmp_path: Path
) -> None:
{% else %}
def test_promotion_requires_a_current_evaluation(
    finished_run: Paths, brief: Brief, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WANDB_MODE", "online")
    services = brief.external_services.model_copy(update={"run_data_allowed": True})
    brief = brief.model_copy(update={"external_services": services})
{% endif %}
    with pytest.raises(tracking.TrackingError, match="make pipeline"):
        tracking.check_promotion(Paths(tmp_path), brief)
    stale = Paths(tmp_path)
    record = read_json(finished_run.run_record)
    write_json(stale.run_record, record)
    write_json(stale.training_record, record | {"tracking": {"run_id": "newer"}})
    with pytest.raises(tracking.TrackingError, match="make evaluate"):
        tracking.check_promotion(stale, brief)
{% endif %}
