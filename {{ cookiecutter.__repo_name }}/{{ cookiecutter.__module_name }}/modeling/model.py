"""Build, fit, save and load the chosen model."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
{% if cookiecutter.framework == "sklearn" %}
{% if cookiecutter.task == "classification" %}
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
{% else %}
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
{% endif %}
{% endif %}
from sklearn.pipeline import Pipeline

from ..brief import Brief
from ..config import CandidateConfig, TrainingConfig, read_json, write_json
{% if cookiecutter.framework == "pytorch" %}
from ..evaluation import split_values
{% endif %}
from ..features import build_preprocessor, feature_columns
{% if cookiecutter.framework == "pytorch" %}
from .network import TabularEstimator
{% endif %}

FORMAT_VERSION = 1


@dataclass(frozen=True)
class ModelBundle:
    """A fitted pipeline and the facts needed to use it safely.

    Attributes:
        pipeline: Fitted preprocessing and model.
        metadata: Feature names, settings and origin of the model.
    """

    pipeline: Pipeline
    metadata: dict[str, Any]


def build_estimator(candidate: CandidateConfig, config: TrainingConfig) -> Any:
    """Create the unfitted estimator for one candidate.

    Args:
        candidate: Entry of `candidates` in `configs/training.yaml`.
        config: Training settings.

    Returns:
        An estimator with the scikit-learn interface.
    """
{% if cookiecutter.framework == "sklearn" %}
    # AGENT:EXTEND model
    # Add a branch for each new `kind` used in configs/training.yaml.
{% if cookiecutter.task == "classification" %}
    if candidate.kind == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=config.seed, **candidate.params)
{% else %}
    if candidate.kind == "ridge":
        return Ridge(random_state=config.seed, **candidate.params)
{% endif %}
    if candidate.kind == "gradient_boosting":
        # Built-in early stopping would ignore the project's split strategy.
{% if cookiecutter.task == "classification" %}
        return HistGradientBoostingClassifier(
{% else %}
        return HistGradientBoostingRegressor(
{% endif %}
            early_stopping=False, random_state=config.seed, **candidate.params
        )
{% else %}
    if candidate.kind == "mlp":
        return TabularEstimator(seed=config.seed, device=config.device, **candidate.params)
{% endif %}
    raise ValueError(f"unknown model kind in configs/training.yaml: {candidate.kind}")


def fit_estimator(estimator: Any, frame: pd.DataFrame, brief: Brief) -> Pipeline:
    """Fit preprocessing and estimator together, on the given rows only.

    Args:
        estimator: Unfitted estimator.
        frame: Training data with features and target.
        brief: Project brief.

    Returns:
        The fitted pipeline.
    """
    features = frame[feature_columns(frame, brief)]
    pipeline = Pipeline([("preprocess", build_preprocessor(features)), ("model", estimator)])
{% if cookiecutter.framework == "pytorch" %}
    if isinstance(estimator, TabularEstimator):
        # Early stopping holds out training rows with the project's split strategy.
        estimator.set_params(split_strategy=brief.split.strategy)
        return pipeline.fit(
            features, frame[brief.target_column], model__split_values=split_values(frame, brief)
        )
{% endif %}
    return pipeline.fit(features, frame[brief.target_column])


def used_device(pipeline: Pipeline) -> str:
    """Tell where the model was trained.

    Args:
        pipeline: Fitted pipeline.

    Returns:
        Device name.
    """
    return str(getattr(pipeline.named_steps["model"], "device_", "cpu"))


def save_model(bundle: ModelBundle, folder: Path) -> None:
    """Write preprocessing, model and metadata to one folder.

    Args:
        bundle: Fitted model.
        folder: Destination; files from an earlier model are replaced.
    """
    folder.mkdir(parents=True, exist_ok=True)
{% if cookiecutter.framework == "sklearn" %}
    joblib.dump(bundle.pipeline, folder / "pipeline.joblib")
{% else %}
    joblib.dump(bundle.pipeline.named_steps["preprocess"], folder / "preprocessor.joblib")
    bundle.pipeline.named_steps["model"].save(folder)
{% endif %}
    write_json(folder / "metadata.json", {"format_version": FORMAT_VERSION, **bundle.metadata})


def load_model(folder: Path) -> ModelBundle:
    """Load a model folder written by `save_model`.

    Joblib files can run code when loaded, so only load models you trust.

    Args:
        folder: Model folder.

    Returns:
        The fitted model.
    """
    metadata = read_json(folder / "metadata.json")
    if metadata["format_version"] != FORMAT_VERSION:
        raise ValueError(f"unsupported model format {metadata['format_version']}; train again")
{% if cookiecutter.framework == "sklearn" %}
    return ModelBundle(joblib.load(folder / "pipeline.joblib"), metadata)
{% else %}
    pipeline = Pipeline(
        [
            ("preprocess", joblib.load(folder / "preprocessor.joblib")),
            ("model", TabularEstimator.load(folder)),
        ]
    )
    return ModelBundle(pipeline, metadata)
{% endif %}
