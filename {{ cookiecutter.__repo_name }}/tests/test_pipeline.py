import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from {{ cookiecutter.__module_name }} import dataset, features, tracking
from {{ cookiecutter.__module_name }}.brief import Brief
from {{ cookiecutter.__module_name }}.config import (
    Paths,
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


def test_prediction_matches_the_evaluated_model(finished_run: Paths, brief: Brief) -> None:
    bundle = model.load_model(finished_run.model)
    test = pd.read_csv(finished_run.test)
    raw = dataset.read_raw(
        finished_run.root / read_json(finished_run.run_record)["data"]["raw_path"]
    )
    raw = raw.set_index(brief.id_columns).loc[test.set_index(brief.id_columns).index].reset_index()
    late = [brief.target_column, *brief.unavailable_at_prediction]
    batch = dataset.validate_schema(raw.drop(columns=late), brief, for_prediction=True)
    actual = predict.predict_frame(bundle, features.build_features(batch))
    pd.testing.assert_frame_equal(actual, predict.predict_frame(bundle, test))


def test_predict_step_writes_ids_and_predictions(finished_run: Paths, brief: Brief) -> None:
    predict.run(finished_run)
    result = pd.read_csv(finished_run.predictions)
    assert len(result) == 20
    assert {*brief.id_columns, "prediction"} <= set(result.columns)
    assert brief.target_column not in result


def test_saved_model_gives_the_same_predictions(finished_run: Paths, tmp_path: Path) -> None:
    bundle = model.load_model(finished_run.model)
    test = pd.read_csv(finished_run.test)
    model.save_model(bundle, tmp_path / "copy")
    copy = model.load_model(tmp_path / "copy")
    np.testing.assert_allclose(
        predict.predict_frame(copy, test).select_dtypes("number"),
        predict.predict_frame(bundle, test).select_dtypes("number"),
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
