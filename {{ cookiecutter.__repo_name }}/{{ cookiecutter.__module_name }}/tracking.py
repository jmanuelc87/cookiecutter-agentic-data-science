{% if cookiecutter.tracking == "mlflow" %}
"""Experiment tracking. The only module that knows about MLflow."""

import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

# Nothing leaves the machine unless MLFLOW_TRACKING_URI points to a server.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from .brief import Brief, load_brief
from .config import Paths, read_json
{% if cookiecutter.task == "r2r" and cookiecutter.output_resource != "text" %}
from .review import ReviewError, summarize_review
{% endif %}

TOOL = "mlflow"
PROJECT = "{{ cookiecutter.__repo_name }}"
CANDIDATE = "candidate"
CHAMPION = "champion"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class TrackingError(RuntimeError):
    """Tracking or promotion is not possible; the message explains why."""


def tracking_uri(paths: Paths) -> str:
    """Find the tracking store, a local SQLite file unless configured otherwise.

    Args:
        paths: Project paths.

    Returns:
        MLflow tracking URI.
    """
    default = f"sqlite:///{(paths.root / '.tracking' / 'mlflow.db').as_posix()}"
    return os.environ.get("MLFLOW_TRACKING_URI") or default


def _connect(paths: Paths, brief: Brief) -> MlflowClient:
    uri = tracking_uri(paths)
    location = urlparse(uri)
    is_local = location.scheme in {"", "file", "sqlite"} or location.hostname in LOCAL_HOSTS
    if not is_local and not brief.external_services.run_data_allowed:
        raise TrackingError(
            "MLFLOW_TRACKING_URI points to another machine, but project_brief.yaml sets "
            "external_services.run_data_allowed to false"
        )
    (paths.root / ".tracking").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient()
    if client.get_experiment_by_name(PROJECT) is None:
        artifacts = (paths.root / ".tracking" / "artifacts").as_uri()
        client.create_experiment(
            PROJECT, artifact_location=artifacts if location.scheme == "sqlite" else None
        )
    return client


class Run:
    """An open tracking run."""

    def __init__(self, client: MlflowClient, run_id: str) -> None:
        """Wrap an active run.

        Args:
            client: Connected MLflow client.
            run_id: ID of the active run.
        """
        self._client = client
        self.run_id = run_id

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Log settings of the run.

        Args:
            params: Names and values.
        """
        mlflow.log_params(dict(params))

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        """Log results of the run.

        Args:
            metrics: Names and values.
        """
        mlflow.log_metrics(dict(metrics))

    def log_files(self, files: Sequence[Path]) -> None:
        """Log report files. Never pass files that contain data rows.

        Args:
            files: Files to copy to the tracking store.
        """
        for file in files:
            mlflow.log_artifact(str(file), artifact_path="reports")

    def register_candidate(self, folder: Path) -> str:
        """Register a model folder as the new candidate.

        Args:
            folder: Folder written by `save_model`.

        Returns:
            Version of the registered model.
        """
        mlflow.log_artifacts(str(folder), artifact_path="model")
        try:
            self._client.create_registered_model(PROJECT)
        except MlflowException as error:
            if error.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
        source = mlflow.get_artifact_uri("model")
        version = self._client.create_model_version(PROJECT, source, self.run_id)
        self._client.set_registered_model_alias(PROJECT, CANDIDATE, version.version)
        return str(version.version)


@contextmanager
def start_run(
    paths: Paths, brief: Brief, *, job: str, parent_run_id: str | None = None
) -> Iterator[Run]:
    """Open a tracking run and close it at the end of the `with` block.

    Args:
        paths: Project paths.
        brief: Project brief, which decides what may leave the machine.
        job: Pipeline step, for example `train`.
        parent_run_id: Training run that an evaluation belongs to.

    Yields:
        The open run.
    """
    client = _connect(paths, brief)
    mlflow.set_experiment(PROJECT)
    with mlflow.start_run(run_id=parent_run_id, run_name=None if parent_run_id else job) as active:
        yield Run(client, active.info.run_id)


{% else %}
"""Experiment tracking. The only module that knows about Weights & Biases (W&B)."""

import os
import sys
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# Do not send error reports about the library itself.
os.environ.setdefault("WANDB_ERROR_REPORTING", "false")

import wandb

from .brief import Brief, load_brief
from .config import Paths, read_json
{% if cookiecutter.task == "r2r" and cookiecutter.output_resource != "text" %}
from .review import ReviewError, summarize_review
{% endif %}

TOOL = "wandb"
PROJECT = "{{ cookiecutter.__repo_name }}"
MODEL_ARTIFACT = f"{PROJECT}-model"
REGISTRY = f"wandb-registry-model/{PROJECT}"
CANDIDATE = "candidate"
CHAMPION = "champion"


class TrackingError(RuntimeError):
    """Tracking or promotion is not possible; the message explains why."""


def tracking_mode() -> str:
    """Read the W&B mode, `offline` unless WANDB_MODE says otherwise.

    Returns:
        Value for the `mode` argument of `wandb.init`.
    """
    return os.environ.get("WANDB_MODE") or "offline"


def _check_permission(brief: Brief) -> None:
    is_local = tracking_mode() in {"offline", "disabled"}
    if not is_local and not brief.external_services.run_data_allowed:
        raise TrackingError(
            f"WANDB_MODE is {tracking_mode()}, but project_brief.yaml sets "
            "external_services.run_data_allowed to false"
        )


class Run:
    """An open tracking run."""

    def __init__(self, run: wandb.Run) -> None:
        """Wrap an active run.

        Args:
            run: Active W&B run.
        """
        self._run = run
        self.run_id = str(run.id)

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Log settings of the run.

        Args:
            params: Names and values.
        """
        self._run.config.update(dict(params))

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        """Log results of the run.

        Args:
            metrics: Names and values.
        """
        self._run.log(dict(metrics))

    def log_files(self, files: Sequence[Path]) -> None:
        """Log report files. Never pass files that contain data rows.

        Args:
            files: Files to copy to the run; PNG files are shown as images.
        """
        images = {file.stem: wandb.Image(str(file)) for file in files if file.suffix == ".png"}
        if images:
            self._run.log(images)
        for file in files:
            if file.suffix != ".png":
                self._run.save(str(file), base_path=str(file.parent), policy="now")

    def register_candidate(self, folder: Path) -> str:
        """Register a model folder as the new candidate.

        Args:
            folder: Folder written by `save_model`.

        Returns:
            Name and alias that identify this version of the model.
        """
        alias = f"run-{self.run_id}"
        artifact = wandb.Artifact(MODEL_ARTIFACT, type="model")
        artifact.add_dir(str(folder))
        logged = self._run.log_artifact(artifact, aliases=[CANDIDATE, alias])
        if not self._run.offline and not self._run.disabled:
            logged.wait()
        return f"{MODEL_ARTIFACT}:{alias}"


@contextmanager
def start_run(
    paths: Paths, brief: Brief, *, job: str, parent_run_id: str | None = None
) -> Iterator[Run]:
    """Open a tracking run and close it at the end of the `with` block.

    An offline run cannot be reopened, so an evaluation gets its own run in the
    same group as its training run.

    Args:
        paths: Project paths.
        brief: Project brief, which decides what may leave the machine.
        job: Pipeline step, for example `train`.
        parent_run_id: Training run that an evaluation belongs to.

    Yields:
        The open run.
    """
    _check_permission(brief)
    folder = paths.root / ".tracking"
    folder.mkdir(exist_ok=True)
    # Keep staged and cached model files inside the project.
    os.environ.setdefault("WANDB_DATA_DIR", str(folder / "data"))
    os.environ.setdefault("WANDB_CACHE_DIR", str(folder / "cache"))
    run_id = uuid.uuid4().hex[:8]
    # Source code, Git patches and console output are never uploaded.
    settings = wandb.Settings(
        console="off", disable_code=True, disable_git=True, save_code=False, silent=True
    )
    with wandb.init(
        project=PROJECT,
        id=run_id,
        name=f"{job}-{run_id}",
        group=parent_run_id or run_id,
        job_type=job,
        dir=str(folder),
        mode=tracking_mode(),  # type: ignore[arg-type]
        settings=settings,
    ) as active:
        yield Run(active)


{% endif %}
def check_promotion(paths: Paths, brief: Brief) -> dict[str, Any]:
    """Check that the last evaluated candidate can be promoted.

    Args:
        paths: Project paths.
        brief: Project brief.

    Returns:
        Content of `reports/run.json`.
    """
{% if cookiecutter.tracking == "wandb" %}
    if tracking_mode() != "online":
        raise TrackingError(
            f"WANDB_MODE is {tracking_mode()}. Linking a model to the registry needs online mode. "
            "Log in with `uv run --no-sync wandb login`, upload the offline runs with "
            "`uv run --no-sync wandb sync .tracking/wandb/offline-run-*`, set WANDB_MODE=online "
            "in .env and try again"
        )
    _check_permission(brief)
{% endif %}
    if not paths.run_record.exists() or not paths.training_record.exists():
        raise TrackingError("there is no evaluated model yet; run `make pipeline` first")
    record = read_json(paths.run_record)
    if read_json(paths.training_record)["tracking"] != {
        key: value for key, value in record["tracking"].items() if key != "evaluation_run_id"
    }:
        raise TrackingError("the model was trained after the last evaluation; run `make evaluate`")
    if record["tracking"]["model_version"] is None:
        raise TrackingError("the model was not registered; set register_candidate and train again")
{% if cookiecutter.task == "r2r" and cookiecutter.output_resource != "text" %}
    try:
        record["result"]["human_review"] = summarize_review(paths, record["tracking"]["run_id"])
    except ReviewError as error:
        # Numbers cannot show whether {{ "images" if cookiecutter.output_resource == "image" else "sounds" }} are good, so a person must look at a real project.
        if brief.status == "ready":
            raise TrackingError(str(error)) from error
{% endif %}
    return dict(record)


{% if cookiecutter.tracking == "mlflow" %}
def promote(paths: Paths, brief: Brief, record: Mapping[str, Any]) -> str:
    """Give the evaluated candidate the `champion` alias.

    Args:
        paths: Project paths.
        brief: Project brief.
        record: Result of `check_promotion`.

    Returns:
        Description of the promoted model.
    """
    version = record["tracking"]["model_version"]
    try:
        _connect(paths, brief).set_registered_model_alias(PROJECT, CHAMPION, version)
    except MlflowException as error:
        raise TrackingError(f"MLflow could not promote version {version}: {error}") from error
    return f"{PROJECT} version {version}"


{% else %}
def promote(paths: Paths, brief: Brief, record: Mapping[str, Any]) -> str:
    """Link the evaluated candidate to the registry with the `champion` alias.

    Args:
        paths: Project paths.
        brief: Project brief.
        record: Result of `check_promotion`.

    Returns:
        Description of the promoted model.
    """
    version = record["tracking"]["model_version"]
    try:
        artifact = wandb.Api().artifact(f"{PROJECT}/{version}", type="model")
        artifact.link(REGISTRY, aliases=[CHAMPION])
    except (wandb.Error, ValueError, RuntimeError) as error:
        raise TrackingError(
            f"W&B could not link {version} to {REGISTRY}: {error}. If the run was logged offline, "
            "upload it first with `uv run --no-sync wandb sync`"
        ) from error
    return f"{version} in {REGISTRY}"


{% endif %}
def main() -> int:
    """Promote the evaluated candidate after a person confirms it.

    Returns:
        Process exit code.
    """
    paths = Paths()
    try:
        brief = load_brief(paths)
        record = check_promotion(paths, brief)
        print(f"Model: {record['selected_model']}, version {record['tracking']['model_version']}")
        for name, value in record["result"].items():
            print(f"{name.replace('_', ' ').capitalize()}: {value}")
        if not sys.stdin.isatty():
            raise TrackingError("promotion needs a person to confirm it in an interactive terminal")
        if input(f"Type '{CHAMPION}' to promote this model: ").strip() != CHAMPION:
            print("Nothing was changed.")
            return 1
        print(f"Promoted {promote(paths, brief, record)} to {CHAMPION}.")
    except (TrackingError, ValueError) as error:
        print(f"Cannot promote: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
