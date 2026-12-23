"""Build, fit, save and load the chosen detector, and score new rows."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
{% if cookiecutter.framework == "sklearn" %}
from sklearn.ensemble import IsolationForest
{% endif %}
from sklearn.pipeline import Pipeline

from ..brief import Brief
{% if cookiecutter.data_type == "text" %}
from ..config import (
    CandidateConfig,
    PreprocessingConfig,
    TrainingConfig,
    read_json,
    write_json,
)
{% else %}
from ..config import CandidateConfig, TrainingConfig, read_json, write_json
{% endif %}
{% if cookiecutter.framework == "pytorch" %}
from ..evaluation import FittedModel, anomaly_scores, split_values
{% else %}
from ..evaluation import FittedModel, anomaly_scores
{% endif %}
from ..features import build_features, build_preprocessor, feature_columns
{% if cookiecutter.framework == "pytorch" %}
from .network import AutoencoderDetector
{% endif %}

{% include "common/model_bundle.py" %}


def candidate_models(config: TrainingConfig, brief: Brief) -> dict[str, CandidateConfig]:
    """List the detectors that take part in model selection.

    Args:
        config: Training settings.
        brief: Project brief.

    Returns:
        Candidates by name, in the order of `configs/training.yaml`.
    """
    if not brief.label_column and len(config.candidates) > 1:
        raise ValueError(
            "without labels nothing shows which detector is better; keep one entry in candidates "
            "in configs/training.yaml and explain its settings in the model card"
        )
    return {candidate.name: candidate for candidate in config.candidates}


{% if cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" %}
{% include "common/model_network_options.py" %}


{% endif %}
def build_estimator(candidate: CandidateConfig, config: TrainingConfig) -> Any:
    """Create the unfitted detector for one candidate.

    Args:
        candidate: Entry returned by `candidate_models`.
        config: Training settings.

    Returns:
        A detector with `score_samples`, where lower means more unusual, as in scikit-learn.
    """
{% if cookiecutter.framework == "sklearn" %}
    # AGENT:EXTEND model
    # Add a branch for each new `kind` used in configs/training.yaml.
    if candidate.kind == "isolation_forest":
        return IsolationForest(random_state=config.seed, **candidate.params)
{% else %}
    if candidate.kind == "autoencoder":
{% if cookiecutter.data_type == "tabular" %}
        return AutoencoderDetector(seed=config.seed, device=config.device, **candidate.params)
{% else %}
        return AutoencoderDetector(**network_options(config), **candidate.params)
{% endif %}
{% endif %}
    raise ValueError(f"unknown model kind in configs/training.yaml: {candidate.kind}")


def reseed(estimator: Any, seed: int) -> Any:
    """Change the random seed of a detector, if it has one.

    Args:
        estimator: Unfitted detector.
        seed: New seed.

    Returns:
        The same detector.
    """
    name = "{{ "seed" if cookiecutter.framework == "pytorch" else "random_state" }}"
    return estimator.set_params(**{name: seed}) if name in estimator.get_params() else estimator


def fit_estimator(estimator: Any, frame: pd.DataFrame, brief: Brief) -> Pipeline:
    """Fit preprocessing and detector together, on the given rows only and without labels.

    Args:
        estimator: Unfitted detector.
        frame: Training data with features.
        brief: Project brief.

    Returns:
        The fitted pipeline.
    """
    features = frame[feature_columns(frame, brief)]
    pipeline = Pipeline([("preprocess", build_preprocessor(features)), ("model", estimator)])
{% if cookiecutter.framework == "pytorch" %}
    if isinstance(estimator, AutoencoderDetector):
        # Early stopping holds out training rows with the project's split strategy.
        estimator.set_params(split_strategy=brief.split.strategy)
        return pipeline.fit(features, model__split_values=split_values(frame, brief))
{% endif %}
    return pipeline.fit(features)


{% include "common/model_fit_candidate.py" %}


{% include "common/model_store.py" %}


def predict_rows(bundle: ModelBundle, frame: pd.DataFrame, brief: Brief) -> pd.DataFrame:
    """Score validated raw rows.

    Args:
        bundle: Trained model.
        frame: Result of `validate_schema`.
        brief: Project brief.

    Returns:
        The row IDs, the anomaly score, where higher means more unusual, and whether the score is
        above the saved alert threshold.
    """
{% if cookiecutter.data_type == "text" %}
    settings = PreprocessingConfig.model_validate(bundle.metadata["preprocessing"])
    inputs = build_features(frame, settings)
{% else %}
    inputs = build_features(frame)
{% endif %}
    check_features(bundle, inputs)
    scores = anomaly_scores(bundle.model.pipeline, inputs)
    alerts = scores > bundle.model.settings["alert_threshold"]
    return frame[brief.id_columns].assign(score=scores, alert=alerts)
