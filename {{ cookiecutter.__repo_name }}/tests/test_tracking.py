{% if cookiecutter.tracking == "mlflow" %}
import pytest
from mlflow import MlflowClient

from {{ cookiecutter.__module_name }} import tracking
from {{ cookiecutter.__module_name }}.brief import Brief
from {{ cookiecutter.__module_name }}.config import Paths


def test_candidate_is_registered_and_promotion_sets_champion(
    finished_run: Paths, brief: Brief
) -> None:
    record = tracking.check_promotion(finished_run, brief)
    version = record["tracking"]["model_version"]
    uri = tracking.tracking_uri(finished_run)
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    aliases = client.get_registered_model(tracking.PROJECT).aliases
    assert {name: str(value) for name, value in aliases.items()} == {tracking.CANDIDATE: version}
    tracking.promote(finished_run, brief, record)
    champion = client.get_model_version_by_alias(tracking.PROJECT, tracking.CHAMPION)
    assert str(champion.version) == version


def test_remote_server_needs_permission(
    finished_run: Paths, brief: Brief, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.com")
    services = brief.external_services.model_copy(update={"run_data_allowed": False})
    closed = brief.model_copy(update={"external_services": services})
    with (
        pytest.raises(tracking.TrackingError, match="run_data_allowed"),
        tracking.start_run(finished_run, closed, job="train"),
    ):
        pass
{% else %}
from typing import Any

import pytest

from {{ cookiecutter.__module_name }} import tracking
from {{ cookiecutter.__module_name }}.brief import Brief
from {{ cookiecutter.__module_name }}.config import Paths, read_json


def with_permission(brief: Brief, allowed: bool) -> Brief:
    services = brief.external_services.model_copy(update={"run_data_allowed": allowed})
    return brief.model_copy(update={"external_services": services})


def test_runs_stay_offline_without_an_api_key(finished_run: Paths) -> None:
    record = read_json(finished_run.run_record)["tracking"]
    assert record["model_version"].endswith(f":run-{record['run_id']}")
    runs = list((finished_run.root / ".tracking" / "wandb").glob("offline-run-*"))
    assert len(runs) == 2


def test_source_code_and_data_are_not_logged(finished_run: Paths) -> None:
    files = (finished_run.root / ".tracking" / "wandb").rglob("*")
    assert not [file for file in files if file.suffix in {".py", ".csv", ".patch"}]


def test_offline_promotion_explains_what_to_do(finished_run: Paths, brief: Brief) -> None:
    with pytest.raises(tracking.TrackingError, match="needs online mode"):
        tracking.check_promotion(finished_run, brief)


def test_online_mode_needs_permission(
    finished_run: Paths, brief: Brief, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WANDB_MODE", "online")
    with (
        pytest.raises(tracking.TrackingError, match="run_data_allowed"),
        tracking.start_run(finished_run, with_permission(brief, False), job="train"),
    ):
        pass


def test_promotion_links_the_evaluated_model(
    finished_run: Paths, brief: Brief, monkeypatch: pytest.MonkeyPatch
) -> None:
    links: list[Any] = []

    class FakeArtifact:
        def link(self, target: str, aliases: list[str]) -> None:
            links.append((target, aliases))

    class FakeApi:
        def artifact(self, name: str, type: str) -> FakeArtifact:
            links.append((name, type))
            return FakeArtifact()

    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.setattr(tracking.wandb, "Api", FakeApi)
    allowed = with_permission(brief, True)
    record = tracking.check_promotion(finished_run, allowed)
    tracking.promote(finished_run, allowed, record)
    name = f"{tracking.PROJECT}/{record['tracking']['model_version']}"
    assert links == [(name, "model"), (tracking.REGISTRY, [tracking.CHAMPION])]
{% endif %}
