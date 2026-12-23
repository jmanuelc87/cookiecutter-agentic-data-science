"""Typed settings, project paths and environment loading."""

{% set r2r = cookiecutter.task == "r2r" %}
{% set pretrained = cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" and (not r2r or cookiecutter.__r2r_pair in ["T2T", "I2T", "A2T", "T2I"]) %}
import json
import logging
{% if pretrained %}
import re
{% endif %}
from dataclasses import dataclass
from pathlib import Path
{% if cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" %}
from typing import Any, Literal, Self
{% elif cookiecutter.framework == "pytorch" or cookiecutter.data_type != "tabular" %}
from typing import Any, Literal
{% else %}
from typing import Any
{% endif %}

import yaml
from dotenv import load_dotenv
{% if cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" %}
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
{% else %}
from pydantic import BaseModel, ConfigDict, Field, field_validator
{% endif %}

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Real environment variables win over values in .env.
load_dotenv(PROJECT_ROOT / ".env", override=False)
{% if cookiecutter.data_type in ["image", "audio"] or (r2r and cookiecutter.__r2r_pair != "T2T") %}

# Preprocessed files. Their names depend on the content and the settings, so they are never outdated.
CACHE_FOLDER = PROJECT_ROOT / "data" / "interim" / "cache"
{% endif %}
{% if cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" %}
{% if cookiecutter.data_type == "text" or cookiecutter.__r2r_pair == "T2T" %}

{% endif %}
{% if pretrained %}
# State of unfinished training runs, and models downloaded by `make fetch-model`.
{% else %}
# State of unfinished training runs.
{% endif %}
CHECKPOINT_FOLDER = PROJECT_ROOT / "models" / "checkpoints"
{% if pretrained %}
PRETRAINED_FOLDER = PROJECT_ROOT / "models" / "pretrained"
{% endif %}
{% endif %}


class StrictModel(BaseModel):
    """Base for all settings: unknown keys are errors, values are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(StrictModel):
    """Locations of the input files, relative to the project root."""

    raw_path: str
    scoring_path: str

    @field_validator("raw_path", "scoring_path")
    @classmethod
    def _inside_data_folder(cls, value: str) -> str:
        path = Path(value)
        if path.is_absolute() or ".." in path.parts or path.parts[:1] != ("data",):
            raise ValueError("must be a relative path inside data/")
        return value


{% if r2r %}
{% include "tasks/r2r/config.py" %}
{% else %}
class CandidateConfig(StrictModel):
    """One model that takes part in cross-validated model selection."""

    name: str
    kind: str
    params: dict[str, Any] = Field(default_factory=dict)


{% if cookiecutter.data_type != "tabular" %}
{% include "data/" ~ cookiecutter.data_type ~ "/config.py" %}


{% if cookiecutter.framework == "pytorch" %}
{% include "data/media/config_network.py" %}


{% endif %}
{% endif %}
class TrainingConfig(StrictModel):
    """Contents of `configs/training.yaml`."""

    seed: int = Field(ge=0)
    data: DataConfig
{% if cookiecutter.data_type != "tabular" %}
    preprocessing: PreprocessingConfig
{% endif %}
    candidates: list[CandidateConfig] = Field(min_length=1)
{% if cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" %}
    model: ModelConfig
    training: LoopConfig
    augmentation: AugmentationConfig
{% endif %}
{% if cookiecutter.framework == "pytorch" %}
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
{% endif %}
    register_candidate: bool = True

    @field_validator("candidates")
    @classmethod
    def _unique_names(cls, value: list[CandidateConfig]) -> list[CandidateConfig]:
        if len({candidate.name for candidate in value}) != len(value):
            raise ValueError("candidate names must be unique")
        return value


class EvaluationConfig(StrictModel):
    """Contents of `configs/evaluation.yaml`, which is protected."""

    split_seed: int = Field(ge=0)
    test_size: float = Field(gt=0, lt=1)
    cv_folds: int = Field(ge=2)
{% if cookiecutter.data_type != "tabular" %}
    model_selection: Literal["validation_split", "cross_validation"]
    validation_size: float = Field(gt=0, lt=1)
{% endif %}
{% if cookiecutter.task == "anomaly_detection" %}
    stability_runs: int = Field(ge=2)
{% elif cookiecutter.task == "clustering" %}
    stability_runs: int = Field(ge=2)
    silhouette_rows: int = Field(ge=100)
    minimum_silhouette_gain: float = Field(gt=0)
{% endif %}
{% endif %}


@dataclass(frozen=True)
class Paths:
    """Every file the pipeline reads or writes, derived from one root folder."""

    root: Path = PROJECT_ROOT

    @property
    def brief(self) -> Path:
        """Project brief."""
        return self.root / "project_brief.yaml"

    @property
    def training_config(self) -> Path:
        """Training settings."""
        return self.root / "configs" / "training.yaml"

    @property
    def evaluation_config(self) -> Path:
        """Evaluation settings."""
        return self.root / "configs" / "evaluation.yaml"

    @property
    def dataset(self) -> Path:
        """Validated dataset."""
        return self.root / "data" / "interim" / "dataset.csv"

    @property
    def train(self) -> Path:
        """Training {{ "pairs" if r2r else "rows with features" }}."""
        return self.root / "data" / "processed" / "train.csv"
{% if r2r %}

    @property
    def validation(self) -> Path:
        """Pairs that choose the best checkpoint."""
        return self.root / "data" / "processed" / "validation.csv"
{% endif %}

    @property
    def test(self) -> Path:
        """Test {{ "pairs" if r2r else "rows with features" }}. Only the evaluate step reads this file."""
        return self.root / "data" / "processed" / "test.csv"

{% if r2r %}
    @property
    def generated(self) -> Path:
        """Everything that `make predict` created, in one folder for each run."""
        return self.root / "data" / "generated"

    @property
    def evaluated(self) -> Path:
        """Outputs of the last evaluation that a person can review. Never shared."""
        return self.root / "data" / "processed" / "evaluation"

    @property
    def review(self) -> Path:
        """Page and scores of the human review. Never shared."""
        return self.reports / "review"
{% else %}
    @property
    def predictions(self) -> Path:
        """Default output of the predict step."""
        return self.root / "data" / "processed" / "predictions.csv"
{% endif %}

    @property
    def model(self) -> Path:
        """Folder with the trained model and its preprocessing."""
        return self.root / "models" / "model"

    @property
    def reports(self) -> Path:
        """Reports folder."""
        return self.root / "reports"

    @property
    def figures(self) -> Path:
        """Figures folder."""
        return self.reports / "figures"

    @property
    def training_record(self) -> Path:
        """What the train step did, used by the evaluate step."""
        return self.reports / "training.json"

    @property
    def metrics(self) -> Path:
        """Test metrics as plain numbers."""
        return self.reports / "metrics.json"

{% if cookiecutter.data_type != "tabular" %}
    @property
    def data_report(self) -> Path:
        """Counts and {{ "" if r2r else "sample " }}IDs of everything that `make data` noticed."""
        return self.reports / "data_report.json"

    @property
    def unlisted_files(self) -> Path:
        """Names of files that are not in the manifest. File names can be private."""
        return self.root / "data" / "interim" / "unlisted_files.txt"

{% if not r2r %}
    @property
    def examples(self) -> Path:
        """Samples for a person to look at, only if the brief allows them. Never shared."""
        return self.reports / "examples"

{% endif %}
{% endif %}
    @property
    def error_analysis(self) -> Path:
        """Errors aggregated by segment."""
        return self.reports / "error_analysis.json"

{% if cookiecutter.task == "anomaly_detection" %}
    @property
    def review_list(self) -> Path:
        """IDs of the most unusual test rows, for a person to review."""
        return self.root / "data" / "processed" / "review.csv"

{% elif cookiecutter.task == "clustering" %}
    @property
    def group_profiles(self) -> Path:
        """Size and typical values of every group."""
        return self.reports / "group_profiles.md"

{% endif %}
    @property
    def run_record(self) -> Path:
        """Complete record of the last evaluated run."""
        return self.reports / "run.json"


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file whose top level is a mapping.

    Args:
        path: File to read.

    Returns:
        The parsed mapping.
    """
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError(f"{path.name} must contain a YAML mapping")
    return content


def load_training_config(paths: Paths) -> TrainingConfig:
    """Load and validate `configs/training.yaml`.

    Args:
        paths: Project paths.

    Returns:
        The training settings.
    """
    return TrainingConfig.model_validate(load_yaml(paths.training_config))


def load_evaluation_config(paths: Paths) -> EvaluationConfig:
    """Load and validate `configs/evaluation.yaml`.

    Args:
        paths: Project paths.

    Returns:
        The evaluation settings.
    """
    return EvaluationConfig.model_validate(load_yaml(paths.evaluation_config))


def write_json(path: Path, content: Any) -> None:
    """Write strict, readable JSON, creating the folder if needed.

    Args:
        path: File to write.
        content: JSON-serializable content without NaN or infinity.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    """Read a JSON file.

    Args:
        path: File to read.

    Returns:
        The parsed content.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def setup_logging() -> None:
    """Configure readable log output for the command-line entry points."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
