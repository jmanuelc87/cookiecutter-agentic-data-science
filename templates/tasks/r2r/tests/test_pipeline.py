{% set input, output = cookiecutter.input_resource, cookiecutter.output_resource %}
{% set pair = cookiecutter.__r2r_pair %}
{% set aligned = pair in ["I2I", "A2A"] %}
{% set pretrained = pair in ["T2T", "I2T", "A2T", "T2I"] %}
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from {{ cookiecutter.__module_name }} import dataset, tracking
from {{ cookiecutter.__module_name }}.brief import Brief
from {{ cookiecutter.__module_name }}.config import Paths, load_training_config, read_json, write_json
from {{ cookiecutter.__module_name }}.modeling import predict, train
{% if output != "text" %}
from {{ cookiecutter.__module_name }}.resources import output_kind
{% endif %}


def test_pipeline_leaves_raw_data_unchanged(finished_run: Paths) -> None:
    record = read_json(finished_run.run_record)
    raw = finished_run.root / record["data"]["raw_path"]
    assert dataset.hash_data(raw) == record["data"]["sha256"]


def test_generated_files_are_marked_and_never_used_for_training(
    finished_run: Paths, brief: Brief
) -> None:
    raw = finished_run.root / load_training_config(finished_run).data.raw_path
    before = dataset.hash_data(raw)
    folder = predict.run(finished_run)
    assert folder.parent == finished_run.generated and predict.run(finished_run) == folder
    assert dataset.hash_data(raw) == before
    made = pd.read_csv(folder / "manifest.csv", dtype=str, keep_default_na=False)
    assert set(made["synthetic"]) == {"true"} and set(made["pair"]) == {"{{ pair }}"}
    columns = {"input_id", "model_run", "model_version", "seed", "generation_settings"}
    assert columns < set(made.columns)
    assert len(made) == 4

    # Someone copies an output into the training data without saying where it comes from.
    rows = dataset.read_rows(finished_run.dataset, finished_run)
    assert not dataset.find_generated(rows, finished_run)
{% if output == "text" %}
    if made["output_sha256"].iloc[0]:
        first = {name: made[name].iloc[0] for name in ("input_id", "output_sha256")}
        copied = rows.head(1).assign(**first)
        assert dataset.find_generated(copied, finished_run) == [copied["pair_id"].iloc[0]]
{% else %}
    file = folder / made["output_path"].iloc[0]
    assert output_kind.is_marked(file)
    assert not output_kind.is_marked(Path(rows["output_path"].iloc[0]))
    copied = rows.head(1).assign(output_path=str(file))
    assert dataset.find_generated(copied, finished_run) == [copied["pair_id"].iloc[0]]
{% endif %}


def test_git_state_without_repository_or_commits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert train.git_state(tmp_path) == {"commit": None, "uncommitted_changes": None}
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    assert train.git_state(tmp_path) == {"commit": None, "uncommitted_changes": False}


def test_promotion_requires_a_current_evaluation(
    finished_run: Paths, brief: Brief, tmp_path: Path{% if cookiecutter.tracking == "wandb" %}, monkeypatch: pytest.MonkeyPatch{% endif %}

) -> None:
{% if cookiecutter.tracking == "wandb" %}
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
